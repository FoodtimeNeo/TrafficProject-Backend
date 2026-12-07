"""Reference Ultralytics baseline engine for accuracy & speed A/B benchmarking."""

from __future__ import annotations

import logging
import time

import numpy as np
import torch
from ultralytics import YOLO

from yolobase.inference.base import BaseInferenceEngine, BatchInferenceResult

logger = logging.getLogger(__name__)
logging.getLogger("ultralytics").setLevel(logging.ERROR)


class UltralyticsEngine(BaseInferenceEngine):
    """Standard Ultralytics YOLO() wrapper kept as accuracy ground-truth baseline."""

    backend_name = "ultralytics"

    def __init__(self, model_path: str, **kwargs):
        super().__init__(model_path, **kwargs)
        self.precision = "fp16" if self.half else "fp32"
        self._model = YOLO(model_path)
        self._model.to(0 if self.device.type == "cuda" else "cpu")
        self.class_names = {int(k): str(v) for k, v in self._model.names.items()}
        self._device_arg = 0 if self.device.type == "cuda" else "cpu"
        logger.info("UltralyticsEngine loaded %s on %s (half=%s, imgsz=%d)", model_path, self.device, self.half, self.imgsz)

    def warmup(self, batch_size: int = 1) -> None:
        bs = max(1, min(batch_size, self.max_batch))
        dummy = torch.zeros((bs, self.frame_h, self.frame_w, 3), dtype=torch.uint8)
        for _ in range(2):
            self.infer_batch(dummy, bs)

    def infer_batch(self, batch_u8_cpu: torch.Tensor, count: int) -> BatchInferenceResult:
        if count <= 0:
            return BatchInferenceResult(
                det_offsets=np.zeros(1, dtype=np.int32),
                flat_dets=np.empty((0, 6), dtype=np.float32),
                preprocess_ms=0.0,
                forward_ms=0.0,
                nms_ms=0.0,
            )

        arr = batch_u8_cpu[:count].numpy()
        frames = [arr[i] for i in range(count)]
        kwargs = dict(
            device=self._device_arg,
            imgsz=self.imgsz,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            max_det=self.max_det,
            verbose=False,
        )
        if self.class_filter_list:
            kwargs["classes"] = self.class_filter_list
        if self.half:
            kwargs["half"] = True

        t0 = time.perf_counter()
        results = list(self._model(frames, **kwargs))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        total_ms = (time.perf_counter() - t0) * 1000.0

        sp = results[0].speed if results else {"preprocess": 0.0, "inference": 0.0, "postprocess": 0.0}
        pre_ms = float(sp.get("preprocess", 0.0)) * count
        inf_ms = float(sp.get("inference", 0.0)) * count
        post_ms = max(0.0, total_ms - pre_ms - inf_ms)

        offsets = np.zeros(count + 1, dtype=np.int32)
        chunks = []
        for i, r in enumerate(results):
            if r.boxes is not None and len(r.boxes) > 0:
                data = r.boxes.data.cpu().numpy().astype(np.float32, copy=False)
                chunks.append(data)
                offsets[i + 1] = offsets[i] + len(data)
            else:
                offsets[i + 1] = offsets[i]

        flat = np.concatenate(chunks, axis=0) if chunks else np.empty((0, 6), dtype=np.float32)
        return BatchInferenceResult(
            det_offsets=offsets,
            flat_dets=np.ascontiguousarray(flat, dtype=np.float32),
            preprocess_ms=pre_ms,
            forward_ms=inf_ms,
            nms_ms=post_ms,
        )
