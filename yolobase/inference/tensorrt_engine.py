"""Native TensorRT FP16 GPU inference engine with automatic .pt -> .onnx -> .engine caching.

Uses PyTorch CUDA tensors directly via data_ptr() on the active CUDA stream
(zero pycuda dependency, zero extra GPU memory copies, full TensorRT 10/11 support).
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from ultralytics import YOLO

from yolobase.inference.base import (
    BaseInferenceEngine,
    BatchInferenceResult,
    compute_letterbox_params,
    gpu_decode_yolo11_batch,
    gpu_preprocess_batch,
)

logger = logging.getLogger(__name__)

try:
    import tensorrt as trt  # type: ignore

    TRT_AVAILABLE = True
    TRT_VERSION = getattr(trt, "__version__", "unknown")
except Exception:
    trt = None
    TRT_AVAILABLE = False
    TRT_VERSION = "unavailable"


def _gpu_arch_tag() -> str:
    if not torch.cuda.is_available():
        return "cpu"
    major, minor = torch.cuda.get_device_capability(0)
    return f"sm{major}{minor}"


class TensorRTEngine(BaseInferenceEngine):
    """TensorRT FP16 engine with GPU-side batch preprocess + execute_async_v3 + GPU NMS."""

    backend_name = "tensorrt"

    def __init__(self, model_path: str, *, cache_dir: str = "models/cache", **kwargs):
        super().__init__(model_path, **kwargs)
        if not TRT_AVAILABLE:
            raise RuntimeError("TensorRT is not installed in this Python environment.")
        if not torch.cuda.is_available():
            raise RuntimeError("TensorRTEngine requires a CUDA GPU.")

        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Load metadata (class names + stride) from .pt
        pt_model = YOLO(model_path)
        self.class_names = {int(k): str(v) for k, v in pt_model.names.items()}
        self._stride = int(max(getattr(pt_model.model, "stride", torch.tensor([32])).max().item(), 32))

        self._in_h, self._in_w, _, _, _, _, _ = compute_letterbox_params(
            self.frame_h, self.frame_w, self.imgsz, stride=self._stride
        )

        stem = Path(model_path).stem
        prec = "fp16" if self.half else "fp32"
        self._use_strongly_typed_fp16 = (
            self.half
            and not hasattr(trt.BuilderFlag, "FP16")
            and hasattr(trt.NetworkDefinitionCreationFlag, "STRONGLY_TYPED")
        )
        tag = f"{stem}_{self._in_h}x{self._in_w}_b{self.max_batch}_{prec}_{_gpu_arch_tag()}_trt{TRT_VERSION}"
        onnx_prec = "fp16" if self._use_strongly_typed_fp16 else "fp32"
        self.onnx_path = self.cache_dir / f"{stem}_{self._in_h}x{self._in_w}_{onnx_prec}_dyn.onnx"
        self.engine_path = self.cache_dir / f"{tag}.engine"

        if not self.engine_path.exists():
            self._build_engine(pt_model)
        del pt_model
        torch.cuda.empty_cache()

        # Dedicated non-default CUDA stream (eliminates TRT default-stream sync overhead)
        self._cuda_stream = torch.cuda.Stream(device=self.device)

        self._trt_logger = trt.Logger(trt.Logger.WARNING)
        self._runtime = trt.Runtime(self._trt_logger)
        with open(self.engine_path, "rb") as f:
            self._engine = self._runtime.deserialize_cuda_engine(f.read())
        if self._engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {self.engine_path}")

        self._context = self._engine.create_execution_context()
        self._input_name: str = ""
        self._input_dtype = torch.float32
        self._output_names: list[str] = []
        self._output_dtypes: dict[str, torch.dtype] = {}

        for i in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(i)
            mode = self._engine.get_tensor_mode(name)
            dt = self._engine.get_tensor_dtype(name)
            torch_dt = self._trt_to_torch_dtype(dt)
            if mode == trt.TensorIOMode.INPUT:
                self._input_name = name
                self._input_dtype = torch_dt
            else:
                self._output_names.append(name)
                self._output_dtypes[name] = torch_dt

        self._primary_output = "output0" if "output0" in self._output_names else self._output_names[0]

        # Pre-allocate reusable output buffers for max_batch across all output tensors
        self._context.set_input_shape(self._input_name, (self.max_batch, 3, self._in_h, self._in_w))
        self._out_bufs: dict[str, torch.Tensor] = {}
        for name in self._output_names:
            max_out_shape = tuple(self._context.get_tensor_shape(name))
            self._out_bufs[name] = torch.empty(max_out_shape, device=self.device, dtype=self._output_dtypes[name])

        logger.info(
            "TensorRTEngine ready: %s (TRT %s, input=%s %s, primary_output=%s %s, total_outputs=%d)",
            self.engine_path.name, TRT_VERSION, self._input_name, self._input_dtype,
            self._primary_output, tuple(self._out_bufs[self._primary_output].shape), len(self._output_names),
        )

    @staticmethod
    def _trt_to_torch_dtype(dt) -> torch.dtype:
        if dt == trt.float16:
            return torch.float16
        if dt == trt.float32:
            return torch.float32
        if dt == trt.int32:
            return torch.int32
        return torch.float32

    def _build_engine(self, pt_model: YOLO) -> None:
        """Export dynamic-batch ONNX and compile TensorRT engine with optimization profile."""
        if not self.onnx_path.exists():
            logger.info(
                "Exporting ONNX (%dx%d %s dynamic batch) -> %s",
                self._in_h, self._in_w, "FP16" if self._use_strongly_typed_fp16 else "FP32", self.onnx_path,
            )
            if self._use_strongly_typed_fp16:
                nn_m = pt_model.model.to(self.device).eval()
                if hasattr(nn_m, "fuse"):
                    try:
                        nn_m.fuse(verbose=False)
                    except Exception:
                        pass
                nn_m = nn_m.half()
                dummy = torch.zeros((1, 3, self._in_h, self._in_w), device=self.device, dtype=torch.float16)
            else:
                nn_m = pt_model.model.to("cpu").float().eval()
                if hasattr(nn_m, "fuse"):
                    try:
                        nn_m.fuse(verbose=False)
                    except Exception:
                        pass
                dummy = torch.zeros((1, 3, self._in_h, self._in_w), dtype=torch.float32)

            # Pre-run once and enable export mode on Detect head so anchors/strides are baked as
            # static constants (avoids dynamic FP16 Range ops unsupported by TensorRT 11).
            for mod in nn_m.modules():
                if hasattr(mod, "export") and hasattr(mod, "dynamic"):
                    mod.dynamic = False
                    mod.export = True
            with torch.inference_mode():
                _ = nn_m(dummy)

            class _PredOnly(torch.nn.Module):
                def __init__(self, m):
                    super().__init__()
                    self.m = m
                def forward(self, x):
                    y = self.m(x)
                    return y[0] if isinstance(y, (tuple, list)) else y

            torch.onnx.export(
                _PredOnly(nn_m),
                dummy,
                str(self.onnx_path),
                opset_version=17,
                input_names=["images"],
                output_names=["output0"],
                dynamic_axes={"images": {0: "batch"}, "output0": {0: "batch"}},
                do_constant_folding=True,
            )
            del nn_m, dummy
            torch.cuda.empty_cache()

        logger.info(
            "Building TensorRT %s engine (1..%d batch, %dx%d) -> %s (one-time build, ~20-60s)...",
            "FP16" if self.half else "FP32", self.max_batch, self._in_h, self._in_w, self.engine_path,
        )
        trt_logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(trt_logger)
        flags = 0
        if self._use_strongly_typed_fp16:
            flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        elif hasattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH"):
            flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        network = builder.create_network(flags)
        parser = trt.OnnxParser(network, trt_logger)

        with open(self.onnx_path, "rb") as f:
            if not parser.parse(f.read()):
                errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
                raise RuntimeError(f"ONNX parse failed:\n{errors}")

        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)  # 2 GB workspace
        if self.half and not self._use_strongly_typed_fp16 and hasattr(trt.BuilderFlag, "FP16"):
            config.set_flag(trt.BuilderFlag.FP16)

        inp = network.get_input(0)
        profile = builder.create_optimization_profile()
        opt_b = self.max_batch
        profile.set_shape(
            inp.name,
            (1, 3, self._in_h, self._in_w),
            (opt_b, 3, self._in_h, self._in_w),
            (self.max_batch, 3, self._in_h, self._in_w),
        )
        config.add_optimization_profile(profile)

        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise RuntimeError("TensorRT build_serialized_network returned None")
        with open(self.engine_path, "wb") as f:
            f.write(serialized)
        logger.info("TensorRT engine cached at %s", self.engine_path)

    def warmup(self, batch_size: int = 1) -> None:
        bs = max(1, min(batch_size, self.max_batch))
        dummy = torch.zeros((bs, self.frame_h, self.frame_w, 3), dtype=torch.uint8)
        for _ in range(3):
            self.infer_batch(dummy, bs)
        torch.cuda.synchronize()

    @torch.inference_mode()
    def infer_batch(self, batch_u8_cpu: torch.Tensor, count: int) -> BatchInferenceResult:
        if count <= 0:
            return BatchInferenceResult(
                det_offsets=np.zeros(1, dtype=np.int32),
                flat_dets=np.empty((0, 6), dtype=np.float32),
                preprocess_ms=0.0,
                forward_ms=0.0,
                nms_ms=0.0,
            )

        t0 = time.perf_counter()
        use_fp16_in = self._input_dtype == torch.float16
        with torch.cuda.stream(self._cuda_stream):
            x, scale, pad_left, pad_top = gpu_preprocess_batch(
                batch_u8_cpu,
                count,
                device=self.device,
                half=use_fp16_in,
                imgsz=self.imgsz,
                stride=self._stride,
            )
            t1 = time.perf_counter()

            self._context.set_input_shape(self._input_name, tuple(x.shape))
            self._context.set_tensor_address(self._input_name, int(x.data_ptr()))
            primary_view = None
            for name in self._output_names:
                out_shape = tuple(self._context.get_tensor_shape(name))
                view = self._out_bufs[name][: out_shape[0]]
                self._context.set_tensor_address(name, int(view.data_ptr()))
                if name == self._primary_output:
                    primary_view = view
            ok = self._context.execute_async_v3(int(self._cuda_stream.cuda_stream))
            if not ok:
                raise RuntimeError("TensorRT execute_async_v3 failed")
            self._cuda_stream.synchronize()
            t2 = time.perf_counter()

            offsets, flat_dets = gpu_decode_yolo11_batch(
                primary_view,
                src_h=int(batch_u8_cpu.shape[1]),
                src_w=int(batch_u8_cpu.shape[2]),
                scale=scale,
                pad_left=pad_left,
                pad_top=pad_top,
                conf_threshold=self.conf_threshold,
                iou_threshold=self.iou_threshold,
                max_det=self.max_det,
                class_filter=self._class_filter_tensor,
            )
            self._cuda_stream.synchronize()
        t3 = time.perf_counter()

        return BatchInferenceResult(
            det_offsets=offsets,
            flat_dets=flat_dets,
            preprocess_ms=(t1 - t0) * 1000.0,
            forward_ms=(t2 - t1) * 1000.0,
            nms_ms=(t3 - t2) * 1000.0,
        )
