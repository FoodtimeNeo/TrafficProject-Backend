"""Unified GPU inference engine interface and shared GPU pre/post-processing with ROI support."""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.ops import nms as tv_nms


@dataclass(slots=True)
class BatchInferenceResult:
    """Compact CSR-format batch detection output ready for C++ ByteTrack."""

    det_offsets: np.ndarray  # int32 (B+1,)
    flat_dets: np.ndarray    # float32 (N, 6) = [x1, y1, x2, y2, score, class_id]
    preprocess_ms: float
    forward_ms: float
    nms_ms: float

    @property
    def total_ms(self) -> float:
        return self.preprocess_ms + self.forward_ms + self.nms_ms


def resolve_roi_pixels(src_h: int, src_w: int, roi: Optional[list[float]]) -> tuple[int, int, int, int]:
    """Convert normalized [x1, y1, x2, y2] ROI to valid pixel bounds (rx1, ry1, rx2, ry2)."""
    if not roi or len(roi) != 4:
        return 0, 0, src_w, src_h
    rx1 = max(0, min(src_w - 32, int(round(roi[0] * src_w))))
    ry1 = max(0, min(src_h - 32, int(round(roi[1] * src_h))))
    rx2 = max(rx1 + 32, min(src_w, int(round(roi[2] * src_w))))
    ry2 = max(ry1 + 32, min(src_h, int(round(roi[3] * src_h))))
    return rx1, ry1, rx2, ry2


def compute_letterbox_params(src_h: int, src_w: int, imgsz: int, stride: int = 32) -> tuple[int, int, int, int, float, int, int]:
    """Compute Ultralytics-compatible letterbox dimensions (stride-aligned).

    Returns: (in_h, in_w, new_h, new_w, scale, pad_top, pad_left)
    """
    scale = min(imgsz / float(src_h), imgsz / float(src_w))
    new_w = int(round(src_w * scale))
    new_h = int(round(src_h * scale))
    in_w = ((new_w + stride - 1) // stride) * stride
    in_h = ((new_h + stride - 1) // stride) * stride
    pad_left = (in_w - new_w) // 2
    pad_top = (in_h - new_h) // 2
    return in_h, in_w, new_h, new_w, scale, pad_top, pad_left


def gpu_preprocess_batch(
    batch_u8_cpu: torch.Tensor,
    count: int,
    *,
    device: torch.device,
    half: bool,
    imgsz: int,
    stride: int = 32,
    roi: Optional[list[float]] = None,
) -> tuple[torch.Tensor, float, int, int, int, int]:
    """Transfer uint8 BGR batch (B, H, W, 3) to GPU, optionally slice ROI, and letterbox+normalize on GPU.

    Returns: (input_tensor, scale, pad_left, pad_top, roi_x1, roi_y1)
    """
    src = batch_u8_cpu[:count]
    src_h, src_w = int(src.shape[1]), int(src.shape[2])
    rx1, ry1, rx2, ry2 = resolve_roi_pixels(src_h, src_w, roi)
    crop_h, crop_w = ry2 - ry1, rx2 - rx1

    in_h, in_w, new_h, new_w, scale, pad_top, pad_left = compute_letterbox_params(
        crop_h, crop_w, imgsz, stride=stride
    )

    x = src.to(device, non_blocking=True)  # (B, H, W, 3) uint8
    if rx1 > 0 or ry1 > 0 or rx2 < src_w or ry2 < src_h:
        x = x[:, ry1:ry2, rx1:rx2, :]

    # BGR -> RGB, HWC -> CHW, normalize to [0, 1]
    x = x.permute(0, 3, 1, 2).flip(1)
    x = x.half() if half else x.float()
    x.mul_(1.0 / 255.0)

    if new_h != crop_h or new_w != crop_w:
        x = F.interpolate(x, size=(new_h, new_w), mode="bilinear", align_corners=False)

    pad_right = in_w - new_w - pad_left
    pad_bottom = in_h - new_h - pad_top
    if pad_left or pad_right or pad_top or pad_bottom:
        x = F.pad(x, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=114.0 / 255.0)

    return x.contiguous(), scale, pad_left, pad_top, rx1, ry1


def gpu_decode_yolo11_batch(
    pred: torch.Tensor,
    *,
    src_h: int,
    src_w: int,
    scale: float,
    pad_left: int,
    pad_top: int,
    conf_threshold: float,
    iou_threshold: float,
    max_det: int,
    class_filter: Optional[torch.Tensor] = None,
    roi_x1: int = 0,
    roi_y1: int = 0,
    end2end: Optional[bool] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode raw YOLO11/12 (B, 4+nc, A) OR end-to-end NMS-free YOLO26 (B, K, 6) output on GPU."""
    if isinstance(pred, (tuple, list)):
        pred = pred[0]

    B = int(pred.shape[0])

    # Auto-detect end-to-end NMS-free format (e.g. YOLO26: (B, max_det, 6) = [x1, y1, x2, y2, score, cls])
    is_e2e = bool(end2end) if end2end is not None else (pred.ndim == 3 and pred.shape[2] == 6 and pred.shape[1] != 6)

    if is_e2e:
        # Fast FP16/FP32 pre-filter before any .float() conversion; nonzero() preserves ascending b_idx order.
        keep_mask = pred[:, :, 4] >= conf_threshold
        if class_filter is not None and class_filter.numel() > 0:
            cls_ids_all = pred[:, :, 5].long()
            keep_mask = keep_mask & torch.isin(cls_ids_all, class_filter)

        nz = keep_mask.nonzero(as_tuple=False)
        if nz.numel() == 0:
            return np.zeros(B + 1, dtype=np.int32), np.empty((0, 6), dtype=np.float32)

        b_idx = nz[:, 0]
        k_idx = nz[:, 1]
        sel = pred[b_idx, k_idx].float()
        xyxy = sel[:, :4]
        sel_scores = sel[:, 4]
        sel_cls = sel[:, 5]
        already_sorted = True
    else:
        p = pred.float()
        boxes_xywh = p[:, :4, :].transpose(1, 2)        # (B, A, 4)
        cls_scores = p[:, 4:, :].transpose(1, 2)        # (B, A, nc)

        scores, cls_ids = cls_scores.max(dim=2)         # (B, A)
        keep_mask = scores >= conf_threshold
        if class_filter is not None and class_filter.numel() > 0:
            keep_mask = keep_mask & torch.isin(cls_ids, class_filter)

        nz = keep_mask.nonzero(as_tuple=False)
        if nz.numel() == 0:
            return np.zeros(B + 1, dtype=np.int32), np.empty((0, 6), dtype=np.float32)

        b_idx = nz[:, 0]
        a_idx = nz[:, 1]
        sel_xywh = boxes_xywh[b_idx, a_idx]
        sel_scores = scores[b_idx, a_idx]
        sel_cls = cls_ids[b_idx, a_idx]

        half_w = sel_xywh[:, 2] * 0.5
        half_h = sel_xywh[:, 3] * 0.5
        xyxy = torch.stack(
            (sel_xywh[:, 0] - half_w, sel_xywh[:, 1] - half_h,
             sel_xywh[:, 0] + half_w, sel_xywh[:, 1] + half_h),
            dim=1,
        )

        # Single batched class-aware GPU NMS
        max_wh = 7680.0
        offset = (b_idx * 100 + sel_cls).float() * max_wh
        keep = tv_nms(xyxy + offset[:, None], sel_scores, iou_threshold)

        b_idx = b_idx[keep]
        xyxy = xyxy[keep]
        sel_scores = sel_scores[keep]
        sel_cls = sel_cls[keep].float()
        already_sorted = False

    # Un-letterbox + remap ROI offset back into full original (src_w, src_h) coordinates
    inv_scale = 1.0 / scale
    xyxy[:, 0] = ((xyxy[:, 0] - pad_left) * inv_scale + roi_x1).clamp_(0.0, float(src_w))
    xyxy[:, 1] = ((xyxy[:, 1] - pad_top) * inv_scale + roi_y1).clamp_(0.0, float(src_h))
    xyxy[:, 2] = ((xyxy[:, 2] - pad_left) * inv_scale + roi_x1).clamp_(0.0, float(src_w))
    xyxy[:, 3] = ((xyxy[:, 3] - pad_top) * inv_scale + roi_y1).clamp_(0.0, float(src_h))

    if not already_sorted:
        order = torch.argsort(b_idx, stable=True)
        b_idx = b_idx[order]
        xyxy = xyxy[order]
        sel_scores = sel_scores[order]
        sel_cls = sel_cls[order]

    packed = torch.cat((xyxy, sel_scores.unsqueeze(1), sel_cls.unsqueeze(1)), dim=1)

    b_cpu = b_idx.cpu().numpy()
    packed_cpu = packed.cpu().numpy().astype(np.float32, copy=False)

    counts = np.bincount(b_cpu, minlength=B)
    if counts.max() <= max_det:
        offsets = np.zeros(B + 1, dtype=np.int32)
        np.cumsum(counts, out=offsets[1:])
        return offsets, np.ascontiguousarray(packed_cpu, dtype=np.float32)

    offsets = np.zeros(B + 1, dtype=np.int32)
    slices = []
    pos = 0
    for i in range(B):
        c = int(counts[i])
        take = min(c, max_det)
        if take > 0:
            slices.append(packed_cpu[pos : pos + take])
        pos += c
        offsets[i + 1] = offsets[i] + take
    flat = np.concatenate(slices, axis=0) if slices else np.empty((0, 6), dtype=np.float32)
    return offsets, np.ascontiguousarray(flat, dtype=np.float32)


class BaseInferenceEngine(abc.ABC):
    """Common interface for all YOLO inference backends."""

    backend_name: str = "base"

    def __init__(
        self,
        model_path: str,
        *,
        imgsz: int = 640,
        half: bool = True,
        precision: str = "fp16",
        use_cuda_graph: bool = True,
        roi: Optional[list[float]] = None,
        calib_dir: str = "",
        calib_images: int = 64,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        max_det: int = 100,
        max_batch: int = 30,
        frame_h: int = 480,
        frame_w: int = 640,
        class_filter: Optional[list[int]] = None,
    ):
        self.model_path = model_path
        self.imgsz = imgsz
        self.half = half and torch.cuda.is_available()
        self.precision = precision.lower() if torch.cuda.is_available() else "fp32"
        self.use_cuda_graph = use_cuda_graph and torch.cuda.is_available()
        self.roi = list(roi) if roi and len(roi) == 4 else [0.0, 0.0, 1.0, 1.0]
        self.calib_dir = calib_dir
        self.calib_images = max(8, int(calib_images))
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.max_det = max_det
        self.max_batch = max_batch
        self.frame_h = frame_h
        self.frame_w = frame_w
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.class_names: dict[int, str] = {}
        self.class_filter_list = list(class_filter or [])
        self._class_filter_tensor: Optional[torch.Tensor] = (
            torch.tensor(self.class_filter_list, device=self.device, dtype=torch.long)
            if self.class_filter_list
            else None
        )
        self.cuda_graph_active: bool = False

    @abc.abstractmethod
    def warmup(self, batch_size: int = 1) -> None:
        """Warm up GPU kernels / cuDNN autotuner / CUDA Graph."""

    @abc.abstractmethod
    def infer_batch(self, batch_u8_cpu: torch.Tensor, count: int) -> BatchInferenceResult:
        """Run inference on batch_u8_cpu[:count] of shape (count, H, W, 3) BGR uint8."""

    def close(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def info(self) -> dict:
        return {
            "backend": self.backend_name,
            "model_path": self.model_path,
            "imgsz": self.imgsz,
            "precision": self.precision,
            "cuda_graph_active": self.cuda_graph_active,
            "roi": self.roi,
            "device": str(self.device),
            "max_batch": self.max_batch,
        }
