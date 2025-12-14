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
        self.w_poly_heatmap = w["poly_heatmap"]
        self.w_poly_paths_k_heatmaps = w["poly_paths_k_heatmaps"]
        self.w_poly_paths_vis = w["poly_paths_vis"]
        self.w_poly_points_vis = w["poly_points_vis"]
        self.w_poly_points = w["poly_points"]
        self.w_route = w["route"]
        self.w_mask = w["mask"]

        self.point_loss_type = cfg["loss"].get("poly_points", "smoothl1")
        self.route_loss_type = cfg["loss"].get("route", "ce")
        self.focal_gamma = cfg["loss"].get("focal_gamma", 2.0)
        self.multi_label = cfg["loss"].get("multi_label", False)

        # loss functions
        self.bce = nn.BCEWithLogitsLoss()
        self.sl1 = nn.SmoothL1Loss(reduction="none")
        self.l1 = nn.L1Loss(reduction="none")
        self.l2 = nn.MSELoss(reduction="none")
        self.ce = nn.CrossEntropyLoss()
        self.fc = FocalLoss(gamma=self.focal_gamma)

    def forward(self, out, gt):
        loss = {}

        # Global heatmap (before sigmoid): BCEWithLogitsLoss
        loss["poly_heatmap"] = self.bce(out["poly_logits"], gt["poly_heatmap"])

        # Point-wise heatmap (before sigmoid): BCEWithLogitsLoss
        loss["poly_paths_k_heatmaps"] = self.bce(
            out["poly_paths_k_logits"], gt["poly_paths_k_heatmaps"]
        )

        # paths visibility (before sigmoid): BCEWithLogitsLoss
        loss["poly_paths_vis"] = self.bce(
            out["poly_paths_vis_logits"], gt["poly_paths_vis"]
        )

        # point visiblity (before sigmoid): BCEWithLogitsLoss
        loss["poly_points_vis"] = self.bce(
            out["poly_points_vis_logits"], gt["poly_points_vis"]
        )

        # point coordinate: smoothl1, l1 or mse loss
        if self.point_loss_type == "smoothl1":
            poly_points = self.sl1(out["poly_points"], gt["poly_points"])
        elif self.point_loss_type == "l1":
            poly_points = self.l1(out["poly_points"], gt["poly_points"])
        else:  # mse
            poly_points = self.l2(out["poly_points"], gt["poly_points"])
        poly_points_vis = gt["poly_points_vis"].unsqueeze(-1)
        loss["poly_points"] = (poly_points * poly_points_vis).sum() / (
            poly_points_vis.sum() + 1e-8
        )

        # route multi label logits: BCEWithLogitsLoss
        if self.multi_label:
            loss["route"] = self.bce(out["route_logits"], gt["route"])
        else:
            # route classification logits: CrossEntropyLoss or FocalLoss
            if self.route_loss_type == "ce":
                loss["route"] = self.ce(out["route_logits"], gt["route"])
            else:
                loss["route"] = self.fc(out["route_logits"], gt["route"])

        # mask(before sigmoid): BCEWithLogitsLoss
        loss["mask"] = self.bce(out["mask_logits"], gt["mask"])

        # weighted total loss
        loss["total"] = (
            self.w_poly_heatmap * loss["poly_heatmap"]
            + self.w_poly_paths_k_heatmaps * loss["poly_paths_k_heatmaps"]
            + self.w_poly_paths_vis * loss["poly_paths_vis"]
            + self.w_poly_points_vis * loss["poly_points_vis"]
            + self.w_poly_points * loss["poly_points"]
            + self.w_route * loss["route"]
            + self.w_mask * loss["mask"]
        )

        return loss


# Smoke test
if __name__ == "__main__":
    cfg = {
        "loss": {
            "weight": {
                "poly_heatmap": 1.0,
                "poly_paths_k_heatmaps": 1.0,
                "poly_paths_vis": 1.0,
                "poly_points_vis": 1.0,
                "poly_points": 1.0,
                "route": 1.0,
                "mask": 1.0,
            },
            "poly_points": "smoothl1",
            "route": "ce",
            "focal_gamma": 2.0,
            "multi_label": True,
        }
    }

    loss_fn = LineNetSLoss(cfg)
    B, C, H, W = 2, 1, 64, 32  # B=2 for batch consistency
    K = 8  # keypoints
    N = 2  # paths
    num_route = 4  # classes
    out = {
        "poly_logits": torch.randn(
            B, 1, H, W, requires_grad=True
        ),  # poly_heatmap logits
        "poly_paths_k_logits": torch.randn(
            B, N, K, H, W, requires_grad=True
        ),  # keypoint logits
        "poly_paths_vis_logits": torch.randn(
            B, N, requires_grad=True
        ),  # paths visibility logits
        "poly_points_vis_logits": torch.randn(
            B, N, K, requires_grad=True
        ),  # points visibility logits
        "poly_points": torch.rand(
            B, N, K, 2, requires_grad=True
        ),  # normalized coordinates
        "route_logits": torch.randn(
            B, num_route, requires_grad=True
        ),  # classification logits
        "mask_logits": torch.randn(
            B, 1, H, W, requires_grad=True
        ),  # segmentation logits
    }
    gt = {
        "poly_heatmap": torch.randint(0, 2, (B, 1, H, W)).float(),
        "poly_paths_k_heatmaps": torch.randint(0, 2, (B, N, K, H, W)).float(),
        "poly_paths_vis": torch.randint(0, 2, (B, N)).float(),
        "poly_points_vis": torch.randint(0, 2, (B, N, K)).float(),
        "poly_points": torch.rand(B, N, K, 2),
        "route": (
            torch.randint(0, 1, (B, num_route)).float()
            if cfg["loss"].get("multi_label", False)
            else torch.randint(0, num_route, (B,))
        ),
        "mask": torch.randint(0, 2, (B, 1, H, W)).float(),
    }
    loss = loss_fn(out, gt)
    print("\n=== Smoke Test Passed ===")
    for k, v in loss.items():
        print(f"{k}: {v.item():.4f}")
    loss["total"].backward()
    print("Backward Pass OK")
