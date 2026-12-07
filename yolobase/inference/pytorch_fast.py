"""High-throughput PyTorch GPU inference engine (bypasses Ultralytics CPU overhead)."""

from __future__ import annotations

import logging
import time

import torch
from ultralytics import YOLO

from yolobase.inference.base import (
    BaseInferenceEngine,
    BatchInferenceResult,
    gpu_decode_yolo11_batch,
    gpu_preprocess_batch,
)

logger = logging.getLogger(__name__)


class PyTorchFastEngine(BaseInferenceEngine):
    """Direct PyTorch FP16 GPU engine with GPU-side batched preprocessing and NMS.

    Eliminates Ultralytics' serial CPU LetterBox / np.stack / Results overhead while
    preserving exact numerical equivalence to Ultralytics FP16 weights.
    """

    backend_name = "pytorch_fast"

    def __init__(self, model_path: str, **kwargs):
        super().__init__(model_path, **kwargs)
        self.precision = "fp16" if self.half else "fp32"
        if torch.cuda.is_available():
            # Keep cudnn.benchmark disabled: multi-stream batching produces variable
            # partial batch sizes, and per-shape cuDNN autotuning stalls inference for >10s.
            torch.backends.cudnn.benchmark = False
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        wrapper = YOLO(model_path)
        self.class_names = {int(k): str(v) for k, v in wrapper.names.items()}
        self._nn_model = wrapper.model.to(self.device).eval()
        # Fuse Conv2d + BatchNorm2d layers for faster inference (standard YOLO fuse)
        if hasattr(self._nn_model, "fuse"):
            try:
                self._nn_model.fuse(verbose=False)
            except Exception:
                pass
        if self.half:
            self._nn_model.half()
        self._stride = int(max(getattr(self._nn_model, "stride", torch.tensor([32])).max().item(), 32))
        detect_head = self._nn_model.model[-1] if hasattr(self._nn_model, "model") else None
        self._end2end = bool(getattr(detect_head, "end2end", False))
        logger.info(
            "PyTorchFastEngine loaded %s on %s (half=%s, imgsz=%d, stride=%d, end2end=%s)",
            model_path, self.device, self.half, self.imgsz, self._stride, self._end2end,
        )

    def warmup(self, batch_size: int = 1) -> None:
        bs = max(1, min(batch_size, self.max_batch))
        dummy = torch.zeros((bs, self.frame_h, self.frame_w, 3), dtype=torch.uint8)
        for _ in range(3):
            self.infer_batch(dummy, bs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    @torch.inference_mode()
    def infer_batch(self, batch_u8_cpu: torch.Tensor, count: int) -> BatchInferenceResult:
        if count <= 0:
            import numpy as np
            return BatchInferenceResult(
                det_offsets=np.zeros(1, dtype=np.int32),
                flat_dets=np.empty((0, 6), dtype=np.float32),
                preprocess_ms=0.0,
                forward_ms=0.0,
                nms_ms=0.0,
            )

        t0 = time.perf_counter()
        x, scale, pad_left, pad_top, rx1, ry1 = gpu_preprocess_batch(
            batch_u8_cpu,
            count,
            device=self.device,
            half=self.half,
            imgsz=self.imgsz,
            stride=self._stride,
            roi=self.roi,
        )
        t1 = time.perf_counter()

        pred = self._nn_model(x)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t2 = time.perf_counter()

        offsets, flat_dets = gpu_decode_yolo11_batch(
            pred,
            src_h=int(batch_u8_cpu.shape[1]),
            src_w=int(batch_u8_cpu.shape[2]),
            scale=scale,
            pad_left=pad_left,
            pad_top=pad_top,
            conf_threshold=self.conf_threshold,
            iou_threshold=self.iou_threshold,
            max_det=self.max_det,
            class_filter=self._class_filter_tensor,
            roi_x1=rx1,
            roi_y1=ry1,
            end2end=self._end2end,
        )
        t3 = time.perf_counter()

        return BatchInferenceResult(
            det_offsets=offsets,
            flat_dets=flat_dets,
            preprocess_ms=(t1 - t0) * 1000.0,
            forward_ms=(t2 - t1) * 1000.0,
            nms_ms=(t3 - t2) * 1000.0,
        )
