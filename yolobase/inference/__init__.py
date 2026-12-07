"""Inference engine factory supporting PyTorchFast, TensorRT, and Ultralytics."""

from __future__ import annotations

from yolobase.inference.base import BaseInferenceEngine, BatchInferenceResult
from yolobase.inference.pytorch_fast import PyTorchFastEngine
from yolobase.inference.tensorrt_engine import MODELOPT_AVAILABLE, TRT_AVAILABLE, TRT_VERSION, TensorRTEngine
from yolobase.inference.ultralytics_engine import UltralyticsEngine


def create_inference_engine(backend: str, model_path: str, *, cache_dir: str = "models/cache",
                            fused_preprocess: bool = True, **kwargs) -> BaseInferenceEngine:
    key = backend.strip().lower()
    if key == "pytorch_fast":
        return PyTorchFastEngine(model_path, **kwargs)
    if key == "tensorrt":
        return TensorRTEngine(model_path, cache_dir=cache_dir, fused_preprocess=fused_preprocess, **kwargs)
    if key == "ultralytics":
        return UltralyticsEngine(model_path, **kwargs)
    raise ValueError(f"Unknown inference backend: {backend!r}. Expected 'pytorch_fast', 'tensorrt', or 'ultralytics'.")


__all__ = [
    "BaseInferenceEngine",
    "BatchInferenceResult",
    "PyTorchFastEngine",
    "TensorRTEngine",
    "UltralyticsEngine",
    "TRT_AVAILABLE",
    "TRT_VERSION",
    "MODELOPT_AVAILABLE",
    "create_inference_engine",
]
