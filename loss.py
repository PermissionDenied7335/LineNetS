import torch
from torch import nn


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, reduction="mean"):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        self.ce_loss = nn.CrossEntropyLoss(reduction="none")

    def forward(self, inputs, targets):
        ce = self.ce_loss(inputs, targets)
        pt = torch.exp(-ce)
        focal = (1 - pt) ** self.gamma * ce

        if self.reduction == "mean":
            return focal.mean()
        elif self.reduction == "sum":
            return focal.sum()
        else:
            return focal


class LineNetSLoss(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

        w = cfg["loss"]["weight"]
        self.w_coarse = w["coarse"]
        self.w_kmap = w["kmap"]
        self.w_pts = w["pts"]
        self.w_vis = w["vis"]
        self.w_route = w["route"]
        self.w_mask = w["mask"]

        self.point_loss_type = cfg["loss"].get("point_loss", "smoothl1")
        self.route_loss_type = cfg["loss"].get("route_loss", "ce")
        self.focal_gamma = cfg["loss"].get("focal_gamma", 2.0)

        # loss functions
        self.bce = nn.BCEWithLogitsLoss()
        self.sl1 = nn.SmoothL1Loss(reduction="none")
        self.l1 = nn.L1Loss(reduction="none")
        self.l2 = nn.MSELoss(reduction="none")
        self.ce = nn.CrossEntropyLoss()
        self.fc = FocalLoss(gamma=self.focal_gamma)

    def forward(self, out, gt):
        loss = {}

        # Global heatmap and point-wise heatmap(before sigmoid): BCEWithLogitsLoss
        loss["coarse"] = self.bce(out["poly_logits"], gt["mask"])
        loss["kmap"] = self.bce(out["poly_k_logits"], gt["k_maps"])

        # point coordinate: smoothl1, l1 or mse loss
        if self.point_loss_type == "smoothl1":
            pts = self.sl1(out["poly_points"], gt["poly_points"])
        elif self.point_loss_type == "l1":
            pts = self.l1(out["poly_points"], gt["poly_points"])
        else:  # mse
            pts = self.l2(out["poly_points"], gt["poly_points"])
        vis = gt["poly_vis"].unsqueeze(-1)
        loss["pts"] = (pts * vis).sum() / (vis.sum() + 1e-8)

        # point visiblity(before sigmoid): BCEWithLogitsLoss
        loss["vis"] = self.bce(out["poly_vis_logits"], gt["poly_vis"])

        # route classification logits: CrossEntropyLoss or FocalLoss
        if self.route_loss_type == "ce":
            loss["route"] = self.ce(out["route_logits"], gt["route"])
        else:
            loss["route"] = self.fc(out["route_logits"], gt["route"])

        # mask(before sigmoid): BCEWithLogitsLoss
        loss["mask"] = self.bce(out["mask_logits"], gt["mask"])

        # weighted total loss
        loss["total"] = (
            self.w_coarse * loss["coarse"]
            + self.w_kmap * loss["kmap"]
            + self.w_pts * loss["pts"]
            + self.w_vis * loss["vis"]
            + self.w_route * loss["route"]
            + self.w_mask * loss["mask"]
        )

        return loss


# Smoke test
if __name__ == "__main__":
    cfg = {
        "loss": {
            "weight": {
                "coarse": 1.0,
                "kmap": 1.0,
                "pts": 1.0,
                "vis": 1.0,
                "route": 1.0,
                "mask": 1.0,
            },
            "point_loss": "smoothl1",
            "route_loss": "ce",
            "focal_gamma": 2.0,
        }
    }

    loss_fn = LineNetSLoss(cfg)
    B, C, H, W = 2, 1, 64, 32  # B=2 for batch consistency
    K = 8  # keypoints
    num_route = 4  # classes
    out = {
        "poly_logits": torch.randn(B, 1, H, W, requires_grad=True),  # coarse logits
        "poly_k_logits": torch.randn(B, K, H, W, requires_grad=True),  # keypoint logits
        "poly_points": torch.rand(
            B, K, 2, requires_grad=True
        ),  # normalized coordinates
        "poly_vis_logits": torch.randn(B, K, requires_grad=True),  # visibility logits
        "route_logits": torch.randn(
            B, num_route, requires_grad=True
        ),  # classification logits
        "mask_logits": torch.randn(
            B, 1, H, W, requires_grad=True
        ),  # segmentation logits
    }
    gt = {
        "mask": torch.randint(0, 2, (B, 1, H, W)).float(),
        "k_maps": torch.randint(0, 2, (B, K, H, W)).float(),
        "poly_points": torch.rand(B, K, 2),
        "poly_vis": torch.randint(0, 2, (B, K)).float(),
        "route": torch.randint(0, num_route, (B,)),
    }
    loss = loss_fn(out, gt)
    print("\n=== Smoke Test Passed ===")
    for k, v in loss.items():
        print(f"{k}: {v.item():.4f}")
    loss["total"].backward()
    print("Backward Pass OK")
