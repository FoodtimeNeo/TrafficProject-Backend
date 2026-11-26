"""Normalized Wasserstein Distance (NWD) loss for small / distant road vehicle detection.

Reference:
  "A Normalized Gaussian Wasserstein Distance for Tiny Object Detection" (Wang et al., 2021)

Why NWD matters for fixed roadside cameras:
  Distant vehicles are often only 12-25 pixels wide. Standard CIoU drops precipitously
  when a 15px box shifts by 2px, causing unstable gradients and box jitter (which directly
  corrupts downstream speed & acceleration estimates). Modeling boxes as 2D Gaussians and
  blending NWD with CIoU yields smooth gradients for tiny vehicles while keeping sharp
  localization for large foreground vehicles.
"""

from __future__ import annotations

import torch


def bbox_nwd(pred_xyxy: torch.Tensor, target_xyxy: torch.Tensor, constant: float = 12.8, eps: float = 1e-7) -> torch.Tensor:
    """Compute pairwise Normalized Wasserstein Distance similarity in (0, 1] for aligned (N, 4) xyxy boxes.

    Args:
        pred_xyxy:   (N, 4) predicted boxes [x1, y1, x2, y2] in pixel or stride-normalized coords.
        target_xyxy: (N, 4) ground-truth boxes [x1, y1, x2, y2] in the same coordinate scale.
        constant:    Scale constant C (default 12.8 in pixel coords; scale down when in feature-stride coords).
    Returns:
        (N,) NWD similarity in (0, 1], where 1.0 means identical boxes.
    """
    p_cx = (pred_xyxy[:, 0] + pred_xyxy[:, 2]) * 0.5
    p_cy = (pred_xyxy[:, 1] + pred_xyxy[:, 3]) * 0.5
    p_w = (pred_xyxy[:, 2] - pred_xyxy[:, 0]).clamp(min=eps)
    p_h = (pred_xyxy[:, 3] - pred_xyxy[:, 1]).clamp(min=eps)

    t_cx = (target_xyxy[:, 0] + target_xyxy[:, 2]) * 0.5
    t_cy = (target_xyxy[:, 1] + target_xyxy[:, 3]) * 0.5
    t_w = (target_xyxy[:, 2] - target_xyxy[:, 0]).clamp(min=eps)
    t_h = (target_xyxy[:, 3] - target_xyxy[:, 1]).clamp(min=eps)

    center_l2 = (p_cx - t_cx).pow(2) + (p_cy - t_cy).pow(2)
    wh_l2 = ((p_w - t_w) * 0.5).pow(2) + ((p_h - t_h) * 0.5).pow(2)
    w2 = torch.sqrt(center_l2 + wh_l2 + eps)
    return torch.exp(-w2 / constant)


def patch_ultralytics_bbox_loss_with_nwd(nwd_weight: float = 0.5, constant: float = 2.0) -> None:
    """Blend NWD loss into Ultralytics BboxLoss (note: Ultralytics computes bbox loss in
    feature-stride space, so constant ~1.5-2.5 matches ~12.8px at stride=8).

    Call once before `model.train(...)`. Set `nwd_weight=0.0` to disable.
    """
    if nwd_weight <= 0.0:
        return
    from ultralytics.utils.loss import BboxLoss

    if getattr(BboxLoss, "_yolobase_nwd_patched", False):
        BboxLoss._yolobase_nwd_weight = float(nwd_weight)
        BboxLoss._yolobase_nwd_constant = float(constant)
        return

    orig_forward = BboxLoss.forward
    BboxLoss._yolobase_nwd_weight = float(nwd_weight)
    BboxLoss._yolobase_nwd_constant = float(constant)

    def forward_with_nwd(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask, *args, **kwargs):
        loss_iou, loss_dfl = orig_forward(
            self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask, *args, **kwargs
        )
        w = getattr(BboxLoss, "_yolobase_nwd_weight", 0.0)
        if w > 0.0 and fg_mask.any():
            weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
            nwd = bbox_nwd(
                pred_bboxes[fg_mask],
                target_bboxes[fg_mask],
                constant=getattr(BboxLoss, "_yolobase_nwd_constant", 2.0),
            ).unsqueeze(-1)
            loss_nwd = ((1.0 - nwd) * weight).sum() / target_scores_sum
            loss_iou = (1.0 - w) * loss_iou + w * loss_nwd
        return loss_iou, loss_dfl

    BboxLoss.forward = forward_with_nwd  # type: ignore[method-assign]
    BboxLoss._yolobase_nwd_patched = True
