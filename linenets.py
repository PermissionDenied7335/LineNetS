#! /usr/bin/env python3
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


def make_divisible(v, divisor=8, min_value=None):
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


class ConvBNReLU(nn.Module):
    def __init__(
        self, inp, outp, kernel=3, stride=1, padding=1, groups=1, use_relu6=True
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            inp,
            outp,
            kernel_size=kernel,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(outp)
        self.relu = nn.ReLU6(inplace=True) if use_relu6 else nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        return self.relu(x)


class DSConvBNReLU(nn.Module):
    def __init__(
        self,
        inp,
        outp,
        kernel=3,
        stride=1,
        padding=1,
        use_relu6=False,
        linear_output=False,
    ):
        super().__init__()
        self.dw = nn.Conv2d(
            inp,
            inp,
            kernel_size=kernel,
            stride=stride,
            padding=padding,
            groups=inp,
            bias=False,
        )
        self.bnd = nn.BatchNorm2d(inp)
        self.relud = nn.ReLU6(inplace=True) if use_relu6 else nn.ReLU(inplace=True)
        self.pw = nn.Conv2d(inp, outp, kernel_size=1, stride=1, padding=0, bias=False)
        self.bnp = nn.BatchNorm2d(outp)
        self.relup = nn.Identity() if linear_output else self.relud

    def forward(self, x):
        x = self.dw(x)
        x = self.bnd(x)
        x = self.relud(x)
        x = self.pw(x)
        x = self.bnp(x)
        return self.relup(x)


# Inverted Residual块
class InvertedResidual(nn.Module):
    def __init__(self, inp, outp, stride, expand_ratio, use_relu6=True):
        super().__init__()
        self.stride = stride
        assert stride in [1, 2]
        hidden_dim = int(round(inp * expand_ratio))
        self.use_res_connect = self.stride == 1 and inp == outp

        layers = []
        if expand_ratio != 1:
            # 逐点卷积扩展通道
            layers.append(
                ConvBNReLU(
                    inp,
                    hidden_dim,
                    kernel=1,
                    stride=1,
                    padding=0,
                    groups=1,
                    use_relu6=use_relu6,
                )
            )

        # 深度可分离卷积
        layers.append(
            DSConvBNReLU(
                hidden_dim,
                outp,
                kernel=3,
                stride=stride,
                padding=1,
                use_relu6=use_relu6,
                linear_output=True,
            )
        )
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)


class MobileNetV2Backbone(nn.Module):
    """专门为灰度输入设计的轻量级MobileNetV2变体"""

    def __init__(self, width_mult=1, inp=1):
        """
        width_mult: 宽度因子，减少通道数
        inp: 输入通道数，设为1（灰度）
        """
        super().__init__()

        # 简化的MobileNetV2结构，针对灰度优化
        input_channel = make_divisible(32 * width_mult)

        # 构建网络
        features = []

        # 第一层，s=2，s_total=2
        features.append(
            ConvBNReLU(
                inp,
                input_channel,
                kernel=3,
                stride=2,
                padding=1,
                groups=1,
                use_relu6=True,
            )
        )

        # 简化的MobileNetV2块配置 [t, c, n, s]
        # t: 扩展倍数, c: 输出通道, n: 重复次数, s: 第一个块的步长
        inverted_residual_setting = [
            [1, 16, 1, 1],  # 阶段1
            [6, 24, 2, 2],  # 阶段2: s=2, s_total=4
            [6, 32, 3, 2],  # 阶段3: s=2, s_total=8
            [6, 64, 4, 2],  # 阶段4: s=2, s_total=16
            [6, 96, 3, 1],  # 阶段5: s_total=16
            # 之后的阶段全部跳过，不继续下采样
        ]

        # 调整通道数
        for setting in inverted_residual_setting:
            setting[1] = make_divisible(setting[1] * width_mult)

        # 构建网络
        for t, c, n, s in inverted_residual_setting:
            output_channel = c
            for i in range(n):
                stride = s if i == 0 else 1
                features.append(
                    InvertedResidual(
                        input_channel,
                        output_channel,
                        stride,
                        expand_ratio=t,
                        use_relu6=True,
                    )
                )
                input_channel = output_channel
        self.features = nn.Sequential(*features)

    def forward(self, x):
        # 记录关键层的输出
        outputs = {}
        # 第一层
        x = self.features[0](x)
        outputs["F3"] = x  # stride=2

        for i, layer in enumerate(self.features[1:], 1):
            x = layer(x)

            # 记录关键特征图
            if i == 3:  # stride=4
                outputs["F3"] = x
            elif i == 6:  # stride=8
                outputs["F4"] = x
            elif i == 13:  # stride=16
                outputs["F5"] = x

        return outputs


class FastSCNNBackbone(nn.Module):
    """灰度专用的Fast-SCNN变体"""

    def __init__(self, width_mult=1, inp=1):
        super().__init__()

        # 学习下采样，减少一次降采样的卷积
        lds_dw = make_divisible(32 * width_mult)
        lds_out = make_divisible(48 * width_mult)
        self.lds = nn.Sequential(
            ConvBNReLU(
                inp, lds_dw, kernel=3, stride=2, padding=1, groups=1, use_relu6=False
            ),  # s=2
            DSConvBNReLU(
                lds_dw,
                lds_out,
                kernel=3,
                stride=2,
                padding=1,
                use_relu6=False,
                linear_output=False,
            ),  # s=2 s_total=4
        )

        # 全局特征提取器
        self.gfe_stage1 = nn.Sequential(
            InvertedResidual(
                lds_out,
                make_divisible(64 * width_mult),
                stride=2,
                expand_ratio=6,
                use_relu6=False,
            ),  # s=2 s_total=8
            InvertedResidual(
                make_divisible(64 * width_mult),
                make_divisible(64 * width_mult),
                stride=1,
                expand_ratio=6,
                use_relu6=False,
            ),
            InvertedResidual(
                make_divisible(64 * width_mult),
                make_divisible(64 * width_mult),
                stride=1,
                expand_ratio=6,
                use_relu6=False,
            ),
        )
        self.gfe_stage2 = nn.Sequential(
            InvertedResidual(
                make_divisible(64 * width_mult),
                make_divisible(96 * width_mult),
                stride=2,
                expand_ratio=6,
                use_relu6=False,
            ),  # stride=2 下采样
            InvertedResidual(
                make_divisible(96 * width_mult),
                make_divisible(96 * width_mult),
                stride=1,
                expand_ratio=6,
                use_relu6=False,
            ),
            InvertedResidual(
                make_divisible(96 * width_mult),
                make_divisible(96 * width_mult),
                stride=1,
                expand_ratio=6,
                use_relu6=False,
            ),  # s=2 s_total=16
        )
        # 后续阶段跳过，不继续下采样

    def forward(self, x):
        lds_out = self.lds(x)  # stride=4
        gfe1_out = self.gfe_stage1(lds_out)  # stride=8
        gfe2_out = self.gfe_stage2(gfe1_out)  # stride=16
        return {
            "F3": lds_out,  # stride=4
            "F4": gfe1_out,  # stride=8
            "F5": gfe2_out,  # stride=16
        }


# ---------------------------
# Heads
# ---------------------------
class MaskHead(nn.Module):
    """Train-only mask head. Upsamples to desired resolution via simple conv+upsample."""

    def __init__(self, inp=96):
        super().__init__()
        self.conv = nn.Sequential(
            ConvBNReLU(
                inp, inp // 2, kernel=1, stride=1, padding=0, groups=1, use_relu6=True
            ),
            ConvBNReLU(
                inp // 2,
                inp // 2,
                kernel=5,
                stride=1,
                padding=2,
                groups=1,
                use_relu6=True,
            ),
            nn.Conv2d(inp // 2, 1, kernel_size=1, stride=1),
        )

    def forward(self, feat, out_size: Optional[Tuple[int, int]] = None):
        x = self.conv(feat)
        if out_size is not None:
            x = F.interpolate(x, size=out_size, mode="bilinear", align_corners=False)
        return {"logits": x, "mask": torch.sigmoid(x)}


class PolylineHead(nn.Module):
    def __init__(
        self, inp=96, Kpoints=9, feature_pool=256, use_attention=False, mid_ch=None
    ):
        super().__init__()
        self.k = Kpoints
        self.use_attention = use_attention
        self.grid_x = None
        self.grid_y = None
        if mid_ch is None:
            mid_ch = max(64, inp // 2)

        self.conv = nn.Sequential(
            ConvBNReLU(
                inp, mid_ch, kernel=1, stride=1, padding=0, groups=1, use_relu6=True
            ),
            ConvBNReLU(
                mid_ch, mid_ch, kernel=5, stride=1, padding=2, groups=1, use_relu6=True
            ),
        )

        self.conv_heatmap = nn.Conv2d(mid_ch, 1, kernel_size=1, bias=True)
        self.conv_k_heatmaps = nn.Conv2d(mid_ch, self.k, kernel_size=1, bias=True)
        self.pool_vis = nn.AdaptiveAvgPool2d((1))
        self.sigmoid = nn.Sigmoid()
        self.attn_conv = nn.Sequential(
            nn.Conv2d(inp, 1, kernel_size=3, padding=1, bias=False), nn.Sigmoid()
        )

    def spatial_softmax_2d(self, heatmap: torch.Tensor, eps: float = 1e-6):
        b, c, h, w = heatmap.shape
        flat = heatmap.view(b, c, -1)  # [B, C, H*W]
        max_per = flat.max(dim=2, keepdim=True)[0]
        exp = (flat - max_per).exp()
        norm = exp.sum(dim=2, keepdim=True).clamp_min(eps)
        prob = exp / norm
        prob = prob.view(b, c, h, w)

        device = heatmap.device
        dtype = heatmap.dtype
        xs = torch.linspace(0.0, 1.0, w, device=device, dtype=dtype)
        ys = torch.linspace(0.0, 1.0, h, device=device, dtype=dtype)
        if self.grid_x is None:
            self.grid_x = xs.unsqueeze(0).unsqueeze(0).unsqueeze(2).expand(b, c, h, w)
        if self.grid_y is None:
            self.grid_y = ys.unsqueeze(0).unsqueeze(0).unsqueeze(3).expand(b, c, h, w)

        exp_x = (prob * self.grid_x).view(b, c, -1).sum(dim=2)  # [B,C]
        exp_y = (prob * self.grid_y).view(b, c, -1).sum(dim=2)  # [B,C]
        coords = torch.stack([exp_x, exp_y], dim=2)  # [B, C, 2] (x, y)
        return coords

    def forward(self, feat):
        x = self.conv(feat)
        if self.use_attention:
            attn = self.attn_conv(feat)
            x *= attn

        logit = self.conv_heatmap(x)  # [B,1,H,W]
        heatmap = self.sigmoid(logit)

        k_logits = self.conv_k_heatmaps(x)  # [B,K,H,W]
        k_logits *= heatmap + 1.0
        k_heatmaps = self.sigmoid(k_logits)

        vis_logits = self.pool_vis(k_logits)
        vis_logits = vis_logits.view(k_logits.shape[0], self.k)  # [B, K]
        vis = self.sigmoid(vis_logits)

        coords = self.spatial_softmax_2d(k_logits)

        return {
            "logits": logit,
            "heatmap": heatmap,
            "k_logits": k_logits,
            "k_heatmaps": k_heatmaps,
            "vis_logits": vis_logits,
            "vis": vis,
            "coords": coords,
        }


class RouteClassifier(nn.Module):
    def __init__(self, inp=96, num_classes=4, multi_label=False, mid_ch=None):
        super().__init__()
        self.multi_label = bool(multi_label)
        if mid_ch is None:
            mid_ch = max(32, inp // 2)

        self.head = nn.Sequential(
            ConvBNReLU(
                inp, mid_ch, kernel=1, stride=1, padding=0, groups=1, use_relu6=True
            ),
            ConvBNReLU(
                mid_ch, mid_ch, kernel=3, stride=1, padding=1, groups=1, use_relu6=True
            ),
        )
        # final conv to produce logits for classes
        self.cls_conv = nn.Conv2d(mid_ch, num_classes, kernel_size=1, bias=True)

    def forward(self, feat):
        x = self.head(feat)
        x = self.cls_conv(x)  # [B, num_classes, H, W]
        x = F.adaptive_avg_pool2d(x, (1, 1)).view(x.shape[0], -1)  # [B, num_classes]
        if self.multi_label:
            probs = torch.sigmoid(x)
        else:
            probs = F.softmax(x, dim=1)
        return {"logits": x, "probs": probs}


# ---------------------------
# Fusion module: produce F_dec at s=4 with 96 channels (configurable)
# takes backbone outputs F3(s4), F4(s8), F5(s16)
# ---------------------------
class LightFPNFuse(nn.Module):
    def __init__(self, inps=(24, 64, 160), outp=96):
        super().__init__()
        self.lateral3 = nn.Conv2d(inps[0], outp, kernel_size=1, bias=False)
        self.lateral4 = nn.Conv2d(inps[1], outp, kernel_size=1, bias=False)
        self.lateral5 = nn.Conv2d(inps[2], outp, kernel_size=1, bias=False)
        self.dw3 = ConvBNReLU(
            outp, outp, kernel=3, stride=1, padding=1, groups=outp, use_relu6=True
        )
        self.dw4 = ConvBNReLU(
            outp, outp, kernel=3, stride=1, padding=1, groups=outp, use_relu6=True
        )
        self.dw5 = ConvBNReLU(
            outp, outp, kernel=3, stride=1, padding=1, groups=outp, use_relu6=True
        )
        self.out_conv = ConvBNReLU(
            outp, outp, kernel=3, stride=1, padding=1, groups=outp, use_relu6=True
        )

    def forward(self, feats):
        # feats: dict with keys F3 (s4), F4 (s8), F5 (s16)
        F3 = feats["F3"]
        F4 = feats["F4"]
        F5 = feats["F5"]
        L3 = self.lateral3(F3)  # s=4
        L4 = self.lateral4(F4)  # s=8
        L5 = self.lateral5(F5)  # s=16
        # upsample L5 -> s=8
        L5u = F.interpolate(
            L5, size=L4.shape[-2:], mode="bilinear", align_corners=False
        )
        F8 = self.dw4(L4 + L5u)
        # upsample F8 -> s=4
        F8u = F.interpolate(
            F8, size=L3.shape[-2:], mode="bilinear", align_corners=False
        )
        F4f = self.dw3(L3 + F8u)
        Fout = self.out_conv(F4f)
        return Fout  # shape [B, out_ch, H/4, W/4]


# ---------------------------
# Main unified model
# ---------------------------
class LineNetS(nn.Module):
    def __init__(
        self,
        backbone: str = "mobilenet_v2",
        width_mult: float = 1.0,
        fuse_out_ch: int = 96,
        poly_k: int = 9,
        route_classes: int = 4,
    ):
        super().__init__()
        self.backbone_name = backbone.lower()
        if self.backbone_name == "mobilenet_v2":
            self.backbone = MobileNetV2Backbone(width_mult=width_mult)
            in_chs = (
                make_divisible(24 * width_mult),
                make_divisible(32 * width_mult),
                make_divisible(96 * width_mult),
            )
        elif self.backbone_name == "fast_scnn":
            self.backbone = FastSCNNBackbone(width_mult=width_mult)
            in_chs = (
                make_divisible(48 * width_mult),
                make_divisible(64 * width_mult),
                make_divisible(96 * width_mult),
            )
        else:
            raise ValueError("backbone must be 'mobilenet_v2' or 'fast_scnn'")

        self.fuser = LightFPNFuse(inps=in_chs, outp=fuse_out_ch)
        # heads
        self.mask_head = MaskHead(inp=fuse_out_ch)
        self.poly_head = PolylineHead(
            inp=fuse_out_ch, Kpoints=poly_k, use_attention=False
        )
        self.rcls_head = RouteClassifier(
            inp=fuse_out_ch, num_classes=route_classes, multi_label=False
        )

    def forward(
        self, x, return_mask=True, upsample_mask_to: Optional[Tuple[int, int]] = None
    ):
        feats = self.backbone(x)  # expects dict F3,F4,F5
        fused = self.fuser(feats)  # [B, out_ch, H/4, W/4]
        out = {}

        # polyline
        poly_out = self.poly_head(fused)
        out["poly_logits"] = poly_out["logits"]
        out["poly_heatmap"] = poly_out["heatmap"]
        out["poly_k_logits"] = poly_out["k_logits"]
        out["poly_k_heatmaps"] = poly_out["k_heatmaps"]
        out["poly_vis_logits"] = poly_out["vis_logits"]
        out["poly_vis"] = poly_out["vis"]
        out["poly_points"] = poly_out["coords"]  # normalized coords (0..1)

        # route classifier
        route_out = self.rcls_head(fused)
        out["route_logits"] = route_out["logits"]
        out["route_prob"] = route_out["probs"]

        # mask (train-only)
        if return_mask:
            B, _, H, W = fused.shape
            if upsample_mask_to is None:
                # upsample to input size inferred from x
                up_size = (x.shape[2], x.shape[3])
            else:
                up_size = upsample_mask_to
            mask_out = self.mask_head(fused, out_size=up_size)
            out["mask_logits"] = mask_out["logits"]
            out["mask"] = mask_out["mask"]
        return out


# ---------------------------
# Export helper: produce an exportable model stub without mask head
# ---------------------------
class ExportWrapper(nn.Module):
    """
    Wraps LineNetS but only exposes polyline + topology outputs.
    This ensures exported ONNX doesn't contain mask head ops.
    """

    def __init__(self, model: LineNetS):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = self.model(x, return_mask=False)
        return (
            out["poly_logits"],
            out["poly_heatmap"],
            out["poly_k_logits"],
            out["poly_k_heatmaps"],
            out["poly_vis_logits"],
            out["poly_vis"],
            out["poly_points"],
            out["route_logits"],
            out["route_prob"],
        )


# ---------------------------
# Utility: ONNX export function
# ---------------------------
def export_onnx(
    model: LineNetS,
    onnx_path: str,
    input_shape=(1, 1, 480, 256),
    opset=12,
    verbose=False,
):
    """
    Exports the model to ONNX, trimming mask head automatically.
    - model: an instance of LineNetS
    - onnx_path: target file path
    - input_shape: typical input tensor shape
    """
    dummy = torch.randn(*input_shape)
    model.eval()
    wrapper = ExportWrapper(model)
    wrapper.eval()
    # Script/tracing: use opset >= 12 normally
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            dummy,
            onnx_path,
            opset_version=opset,
            input_names=["input"],
            output_names=[
                "poly_logits",
                "poly_heatmap",
                "poly_k_logits",
                "poly_k_heatmaps",
                "poly_vis_logits",
                "poly_vis",
                "poly_points",
                "route_logits",
                "route_prob",
            ],
            verbose=verbose,
        )
    print(f"Exported ONNX (no mask head) to: {onnx_path}")


# ---------------------------
# Quick smoke test when run as script
# ---------------------------
if __name__ == "__main__":
    # Example usage
    device = "cpu"
    # choose backbone here: 'mobilenet_v2' or 'fast_scnn'
    model = LineNetS(
        backbone="fast_scnn", width_mult=1, fuse_out_ch=96, poly_k=10, route_classes=8
    )
    model.eval()
    # example input: Bx1x384x256 (vertical orientation)
    inp = torch.randn(2, 1, 384, 256)
    print("Input shape:", inp.shape)
    out = model(inp, return_mask=True)
    print("Outputs keys:", list(out.keys()))
    print("poly_logits:", out["poly_logits"].shape)
    print("poly_heatmap:", out["poly_heatmap"].shape)
    print("poly_k_logits:", out["poly_k_logits"].shape)
    print("poly_k_heatmaps:", out["poly_k_heatmaps"].shape)
    print("poly_vis_logits:", out["poly_vis_logits"].shape)
    print("poly_vis:", out["poly_vis"].shape)
    print("poly_points:", out["poly_points"].shape)
    print("route_logits:", out["route_logits"].shape)
    print("route_prob:", out["route_prob"].shape)
    print("mask_logits:", out["mask_logits"].shape)
    print("mask:", out["mask"].shape)
    # export onnx (mask dropped)
    export_onnx(model, "linenets_export.onnx", input_shape=(1, 1, 384, 256), opset=12)
