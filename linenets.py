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
        self,
        inp=96,
        Kpoints=9,
        num_paths=2,
        feature_pool=256,
        use_attention=False,
        mid_ch=None,
    ):
        super().__init__()
        self.k = Kpoints  # K
        self.num_paths = num_paths  # N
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

        self.conv_heatmap = nn.Conv2d(
            mid_ch, 1, kernel_size=1, bias=True
        )  # for overall heatmap
        self.conv_paths_k_heatmaps = nn.Conv2d(
            mid_ch, self.num_paths * self.k, kernel_size=1, bias=True
        )  # for each key-points of each paths
        self.paths_vis = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(mid_ch, self.num_paths)
        )
        self.points_vis = nn.Sequential(
            nn.AdaptiveAvgPool2d((1)),
            nn.Flatten(),
            nn.Linear(mid_ch, num_paths * Kpoints),
        )
        self.sigmoid = nn.Sigmoid()
        self.attn_conv = nn.Sequential(
            nn.Conv2d(inp, 1, kernel_size=3, padding=1, bias=False), nn.Sigmoid()
        )

    def batch_spatial_softmax(self, heatmaps: torch.Tensor):
        """
        批量处理空间softmax
        输入: [B, C, H, W] 其中C = N*K
        输出: [B, C, 2] 每个通道的期望坐标
        """
        B, C, H, W = heatmaps.shape

        # 展平空间维度
        flat = heatmaps.view(B, C, -1)  # [B, C, H*W]

        # softmax over spatial dimension
        max_per = flat.max(dim=2, keepdim=True)[0]
        exp = (flat - max_per).exp()
        norm = exp.sum(dim=2, keepdim=True).clamp_min(1e-6)
        probs = exp / norm  # [B, C, H*W]
        probs = probs.view(B, C, H, W)  # reshape back

        # 创建坐标网格（一次性）
        device = heatmaps.device
        dtype = heatmaps.dtype

        # 生成归一化坐标网格
        ys, xs = torch.meshgrid(
            torch.linspace(0.0, 1.0, W, device=device, dtype=dtype),
            torch.linspace(0.0, 1.0, H, device=device, dtype=dtype),
            indexing="xy",  # 注意：这里使用'xy'索引，因为图像通常是x为宽度，y为高度
        )

        # 扩展维度以匹配批次和通道
        xs = xs.unsqueeze(0).unsqueeze(0).expand(B, C, H, W)  # [B, C, H, W]
        ys = ys.unsqueeze(0).unsqueeze(0).expand(B, C, H, W)  # [B, C, H, W]

        # 计算期望坐标
        exp_x = (probs * xs).view(B, C, -1).sum(dim=2)  # [B, C]
        exp_y = (probs * ys).view(B, C, -1).sum(dim=2)  # [B, C]

        # 组合坐标
        return torch.stack([exp_x, exp_y], dim=2)  # [B, C, 2]

    def forward(self, feat):
        x = self.conv(feat)
        if self.use_attention:
            attn = self.attn_conv(feat)
            x *= attn

        # out["heatmap"]: overall heatmap of polylines
        logit = self.conv_heatmap(x)  # [B,1,H,W]
        heatmap = self.sigmoid(logit)

        # out["paths_k_heatmaps"]: heatmaps for each key-points of each paths
        paths_k_logits = self.conv_paths_k_heatmaps(x)  # [B,N*K,H,W]
        paths_k_logits *= heatmap + 1.0
        paths_k_heatmaps = self.sigmoid(paths_k_logits)
        paths_k_heatmaps = paths_k_heatmaps.view(
            feat.shape[0], self.num_paths, self.k, feat.shape[2], feat.shape[3]
        )  # [B, N, K, H, W]

        # out["paths_vis"]: visibility of each paths
        paths_vis_logits = self.paths_vis(x)  # [B,N]
        paths_vis = self.sigmoid(paths_vis_logits)

        # out["points_vis"]: visibility of each key-points
        points_vis_logits = self.points_vis(x)  # [B,N*K]
        points_vis = self.sigmoid(points_vis_logits)
        points_vis = points_vis.view(feat.shape[0], self.num_paths, self.k)  # [B, N, K]

        # out["coords"]: coordinates of key-points from each paths
        coords = self.batch_spatial_softmax(paths_k_logits)  # [B,N*K,2]
        coords = coords.view(
            feat.shape[0], self.num_paths, self.k, coords.shape[-1]
        )  # [B,N,K,2]

        return {
            "logits": logit,
            "heatmap": heatmap,
            "paths_k_logits": paths_k_logits,
            "paths_k_heatmaps": paths_k_heatmaps,
            "paths_vis_logits": paths_vis_logits,
            "paths_vis": paths_vis,
            "points_vis_logits": points_vis_logits,
            "points_vis": points_vis,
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
        num_paths: int = 2,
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
            inp=fuse_out_ch,
            Kpoints=poly_k,
            num_paths=num_paths,
            use_attention=False,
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
        out["poly_paths_k_logits"] = poly_out["paths_k_logits"]
        out["poly_paths_k_heatmaps"] = poly_out["paths_k_heatmaps"]
        out["poly_paths_vis_logits"] = poly_out["paths_vis_logits"]
        out["poly_paths_vis"] = poly_out["paths_vis"]
        out["poly_points_vis_logits"] = poly_out["points_vis_logits"]
        out["poly_points_vis"] = poly_out["points_vis"]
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

    def __init__(self, model: LineNetS, export_keys: list):
        super().__init__()
        self.model = model
        self.export_keys = export_keys

    def forward(self, x):
        out = self.model(x, return_mask=False)
        return [out[key] for key in self.export_keys]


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
    out = model(dummy)
    required_keys = [key for key in list(out.keys()) if "mask" not in key]
    wrapper = ExportWrapper(model, required_keys)
    wrapper.eval()
    # Script/tracing: use opset >= 12 normally
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            dummy,
            onnx_path,
            opset_version=opset,
            input_names=["input"],
            output_names=required_keys,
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
        backbone="fast_scnn",
        width_mult=1,
        fuse_out_ch=96,
        poly_k=10,
        route_classes=8,
        num_paths=2,
    )
    model.eval()
    # example input: Bx1x384x384
    inp = torch.randn(2, 1, 384, 384)
    print("Input shape:", inp.shape)
    out = model(inp, return_mask=True)
    print("Outputs keys:", list(out.keys()))
    for key in list(out.keys()):
        print(f"{key}: {out[key].shape}")
    # export onnx (mask dropped)
    export_onnx(model, "linenets_export.onnx", input_shape=(1, 1, 384, 384), opset=12)
