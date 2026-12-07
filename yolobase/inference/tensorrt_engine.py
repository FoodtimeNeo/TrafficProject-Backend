"""Native TensorRT 10/11 GPU inference engine with FP16/INT8 (ModelOpt), CUDA Graph, and GPU ROI.

Key features:
  - Strongly-typed FP16 & INT8 (via NVIDIA ModelOpt Q/DQ) for TensorRT 11+
  - Legacy BuilderFlag FP16/INT8 support for TensorRT 8/10
  - Static full-batch CUDA Graph capture & replay (eliminates per-kernel CPU launch overhead)
  - Dedicated non-default CUDA stream + GPU-side ROI cropping & batched NMS
  - Zero-copy execution directly on PyTorch CUDA tensor addresses (no pycuda needed)
"""

from __future__ import annotations

import hashlib
import logging
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from yolobase.inference.base import (
    BaseInferenceEngine,
    BatchInferenceResult,
    compute_letterbox_params,
    gpu_decode_yolo11_batch,
    gpu_preprocess_batch,
    resolve_roi_pixels,
)

logger = logging.getLogger(__name__)

try:
    import tensorrt as trt  # type: ignore

    TRT_AVAILABLE = True
    TRT_VERSION = getattr(trt, "__version__", "unknown")
    TRT_MAJOR = int(str(TRT_VERSION).split(".", 1)[0])
except Exception:
    trt = None
    TRT_AVAILABLE = False
    TRT_VERSION = "unavailable"
    TRT_MAJOR = 0

try:
    import modelopt.onnx.quantization as _modelopt_q  # type: ignore  # noqa: F401

    MODELOPT_AVAILABLE = True
except Exception:
    MODELOPT_AVAILABLE = False


def _gpu_arch_tag() -> str:
    if not torch.cuda.is_available():
        return "cpu"
    major, minor = torch.cuda.get_device_capability(0)
    return f"sm{major}{minor}"


def _prepare_calibration_array(
    in_h: int,
    in_w: int,
    frame_h: int,
    frame_w: int,
    imgsz: int,
    stride: int,
    roi: list[float],
    calib_dir: str,
    max_images: int,
) -> np.ndarray:
    """Collect representative float32 NCHW [0,1] calibration images for ModelOpt INT8 PTQ."""
    rx1, ry1, rx2, ry2 = resolve_roi_pixels(frame_h, frame_w, roi)
    crop_h, crop_w = ry2 - ry1, rx2 - rx1
    _, _, new_h, new_w, _, pad_top, pad_left = compute_letterbox_params(crop_h, crop_w, imgsz, stride=stride)
    pad_right = in_w - new_w - pad_left
    pad_bottom = in_h - new_h - pad_top

    def preprocess_np(bgr: np.ndarray) -> np.ndarray:
        if bgr.shape[0] != frame_h or bgr.shape[1] != frame_w:
            bgr = cv2.resize(bgr, (frame_w, frame_h), interpolation=cv2.INTER_AREA)
        crop = bgr[ry1:ry2, rx1:rx2]
        if crop.shape[0] != new_h or crop.shape[1] != new_w:
            crop = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        if pad_top or pad_bottom or pad_left or pad_right:
            crop = cv2.copyMakeBorder(
                crop, pad_top, pad_bottom, pad_left, pad_right,
                cv2.BORDER_CONSTANT, value=(114, 114, 114),
            )
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        return np.transpose(rgb.astype(np.float32) * (1.0 / 255.0), (2, 0, 1))

    samples: list[np.ndarray] = []
    if calib_dir and Path(calib_dir).is_dir():
        exts = {".jpg", ".jpeg", ".png", ".bmp"}
        paths = [p for p in sorted(Path(calib_dir).iterdir()) if p.suffix.lower() in exts][:max_images]
        for p in paths:
            img = cv2.imread(str(p))
            if img is not None:
                samples.append(preprocess_np(img))

    if len(samples) < max_images:
        from yolobase.ingest.synthetic_traffic import SyntheticTrafficPool

        need = max_images - len(samples)
        pool = SyntheticTrafficPool(num_streams=4, width=frame_w, height=frame_h, vehicles_per_stream=6)
        buf = np.empty((frame_h, frame_w, 3), dtype=np.uint8)
        for i in range(need):
            pool._render_frame(i % 4, 0.12, buf)
            samples.append(preprocess_np(buf))

    return np.ascontiguousarray(np.stack(samples, axis=0), dtype=np.float32)


class TensorRTEngine(BaseInferenceEngine):
    """TensorRT 10/11 FP16/INT8 engine with CUDA Graph replay, dedicated stream, and GPU ROI."""

    backend_name = "tensorrt"

    def __init__(self, model_path: str, *, cache_dir: str = "models/cache", fused_preprocess=True, **kwargs):
        super().__init__(model_path, **kwargs)
        if not TRT_AVAILABLE:
            raise RuntimeError("TensorRT is not installed in this Python environment.")
        if not torch.cuda.is_available():
            raise RuntimeError("TensorRTEngine requires a CUDA GPU.")

        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Normalize precision
        prec = self.precision if self.precision in ("fp16", "int8", "fp32") else ("fp16" if self.half else "fp32")
        if prec == "int8" and TRT_MAJOR >= 11 and not MODELOPT_AVAILABLE:
            logger.warning("nvidia-modelopt not available for TRT 11 INT8; falling back to FP16")
            prec = "fp16"
        self.precision = prec
        self.half = prec in ("fp16", "int8")

        pt_model = YOLO(model_path)
        self.class_names = {int(k): str(v) for k, v in pt_model.names.items()}
        self._stride = int(max(getattr(pt_model.model, "stride", torch.tensor([32])).max().item(), 32))
        detect_head = pt_model.model.model[-1] if hasattr(pt_model.model, "model") else None
        self._end2end = bool(getattr(detect_head, "end2end", False))

        rx1, ry1, rx2, ry2 = resolve_roi_pixels(self.frame_h, self.frame_w, self.roi)
        self._in_h, self._in_w, _, _, _, _, _ = compute_letterbox_params(
            ry2 - ry1, rx2 - rx1, self.imgsz, stride=self._stride
        )

        self._use_strongly_typed_fp16 = (
            self.precision == "fp16"
            and not hasattr(trt.BuilderFlag, "FP16")
            and hasattr(trt.NetworkDefinitionCreationFlag, "STRONGLY_TYPED")
        )
        self._use_strongly_typed_int8 = (
            self.precision == "int8"
            and TRT_MAJOR >= 11
            and hasattr(trt.NetworkDefinitionCreationFlag, "STRONGLY_TYPED")
        )

        mp = Path(model_path).resolve()
        st = mp.stat() if mp.exists() else None
        sig_src = f"{mp}:{st.st_size if st else 0}:{int(st.st_mtime) if st else 0}"
        short_hash = hashlib.md5(sig_src.encode("utf-8")).hexdigest()[:8]
        stem = f"{mp.stem}_{short_hash}"
        tag = f"{stem}_{self._in_h}x{self._in_w}_b{self.max_batch}_{self.precision}_{_gpu_arch_tag()}_trt{TRT_VERSION}"
        onnx_prec = "fp16" if self._use_strongly_typed_fp16 else "fp32"
        self.onnx_path = self.cache_dir / f"{stem}_{self._in_h}x{self._in_w}_{onnx_prec}_dyn.onnx"
        self.int8_onnx_path = self.cache_dir / f"{stem}_{self._in_h}x{self._in_w}_b{self.max_batch}_int8_qdq.onnx"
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

        # Pre-allocate static full-batch input & output buffers (required for CUDA Graph capture)
        self._context.set_input_shape(self._input_name, (self.max_batch, 3, self._in_h, self._in_w))
        self._static_in_buf = torch.empty(
            (self.max_batch, 3, self._in_h, self._in_w), device=self.device, dtype=self._input_dtype
        )
        self._out_bufs: dict[str, torch.Tensor] = {}
        self._preprocess = gpu_preprocess_batch
        if fused_preprocess and self._input_dtype in (torch.float32, torch.float16) and self.roi == [0., 0., 1., 1.]:
            from yolobase.inference.fused_letterbox import make_fused_preprocessor

            self._preprocess = make_fused_preprocessor(self._static_in_buf)
        self.fused_preprocess_active = self._preprocess is not gpu_preprocess_batch
        for name in self._output_names:
            max_out_shape = tuple(self._context.get_tensor_shape(name))
            self._out_bufs[name] = torch.empty(max_out_shape, device=self.device, dtype=self._output_dtypes[name])

        # Optional CUDA Graph for static full-batch execution (count == max_batch)
        self._cuda_graph: Optional[torch.cuda.CUDAGraph] = None
        self.cuda_graph_active = False

        logger.info(
            "TensorRTEngine ready: %s (TRT %s, prec=%s, in=%s %s, primary_out=%s %s)",
            self.engine_path.name, TRT_VERSION, self.precision, self._input_name, self._input_dtype,
            self._primary_output, tuple(self._out_bufs[self._primary_output].shape),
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

    def _export_onnx(self, pt_model: YOLO) -> Path:
        if self.onnx_path.exists():
            return self.onnx_path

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

        # Pre-run once and enable export mode on Detect head so anchors/strides are baked as static constants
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

        wrapped = _PredOnly(nn_m).eval()
        export_kwargs: dict = dict(
            opset_version=17,
            input_names=["images"],
            output_names=["output0"],
            dynamic_axes={"images": {0: "batch"}, "output0": {0: "batch"}},
            do_constant_folding=True,
        )
        # PyTorch 2.6+ defaults to dynamo exporter (opset 18), which breaks opset-17 Split validation in ModelOpt
        if "dynamo" in torch.onnx.export.__code__.co_varnames:
            export_kwargs["dynamo"] = False
        torch.onnx.export(wrapped, dummy, str(self.onnx_path), **export_kwargs)
        del nn_m, dummy
        torch.cuda.empty_cache()
        return self.onnx_path

    def _build_engine(self, pt_model: YOLO) -> None:
        """Export ONNX, optionally apply ModelOpt INT8 Q/DQ quantization, and compile TensorRT engine."""
        onnx_to_parse = self._export_onnx(pt_model)

        if self._use_strongly_typed_int8:
            if not self.int8_onnx_path.exists():
                from modelopt.onnx.quantization import quantize as modelopt_quantize

                calib_np = _prepare_calibration_array(
                    self._in_h, self._in_w, self.frame_h, self.frame_w,
                    self.imgsz, self._stride, self.roi, self.calib_dir, self.calib_images,
                )
                logger.info(
                    "ModelOpt INT8 calibrating %s with %d images -> %s ...",
                    onnx_to_parse.name, calib_np.shape[0], self.int8_onnx_path.name,
                )
                modelopt_quantize(
                    str(onnx_to_parse),
                    quantize_mode="int8",
                    calibration_data={"images": calib_np},
                    calibration_method="max",
                    calibration_eps=["cpu"],
                    calibration_shapes=f"images:1x3x{self._in_h}x{self._in_w}",
                    output_path=str(self.int8_onnx_path),
                    high_precision_dtype="fp16",
                )
            onnx_to_parse = self.int8_onnx_path

        logger.info(
            "Building TensorRT %s engine (1..%d batch, %dx%d) -> %s ...",
            self.precision.upper(), self.max_batch, self._in_h, self._in_w, self.engine_path.name,
        )
        trt_logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(trt_logger)
        flags = 0
        if self._use_strongly_typed_fp16 or self._use_strongly_typed_int8:
            flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        elif hasattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH"):
            flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)

        network = builder.create_network(flags)
        parser = trt.OnnxParser(network, trt_logger)
        with open(onnx_to_parse, "rb") as f:
            if not parser.parse(f.read()):
                errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
                raise RuntimeError(f"ONNX parse failed:\n{errors}")

        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
        if TRT_MAJOR < 11:
            if self.precision == "fp16" and hasattr(trt.BuilderFlag, "FP16"):
                config.set_flag(trt.BuilderFlag.FP16)
            elif self.precision == "int8" and hasattr(trt.BuilderFlag, "INT8"):
                config.set_flag(trt.BuilderFlag.INT8)
                if hasattr(trt.BuilderFlag, "FP16"):
                    config.set_flag(trt.BuilderFlag.FP16)

        inp = network.get_input(0)
        profile = builder.create_optimization_profile()
        profile.set_shape(
            inp.name,
            (1, 3, self._in_h, self._in_w),
            (self.max_batch, 3, self._in_h, self._in_w),
            (self.max_batch, 3, self._in_h, self._in_w),
        )
        config.add_optimization_profile(profile)

        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise RuntimeError("TensorRT build_serialized_network returned None")
        with open(self.engine_path, "wb") as f:
            f.write(serialized)
        logger.info("TensorRT engine cached at %s", self.engine_path)

    def _capture_cuda_graph(self) -> None:
        """Capture full-batch TensorRT execution into a reusable CUDA Graph."""
        if not self.use_cuda_graph or self._cuda_graph is not None:
            return
        try:
            self._context.set_input_shape(self._input_name, tuple(self._static_in_buf.shape))
            self._context.set_tensor_address(self._input_name, int(self._static_in_buf.data_ptr()))
            for name in self._output_names:
                self._context.set_tensor_address(name, int(self._out_bufs[name].data_ptr()))

            # Warmup on dedicated stream before capture
            with torch.cuda.stream(self._cuda_stream):
                for _ in range(3):
                    ok = self._context.execute_async_v3(int(self._cuda_stream.cuda_stream))
                    if not ok:
                        raise RuntimeError("Warmup execute_async_v3 failed")
            self._cuda_stream.synchronize()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self._cuda_stream):
                ok = self._context.execute_async_v3(int(self._cuda_stream.cuda_stream))
                if not ok:
                    raise RuntimeError("Capture execute_async_v3 failed")
            self._cuda_stream.synchronize()
            self._cuda_graph = graph
            self.cuda_graph_active = True
            logger.info("CUDA Graph captured for static batch=%d (%s)", self.max_batch, self.engine_path.name)
        except Exception as exc:
            logger.warning("CUDA Graph capture skipped (falling back to enqueueV3): %s", exc)
            self._cuda_graph = None
            self.cuda_graph_active = False

    def warmup(self, batch_size: int = 1) -> None:
        bs = max(1, min(batch_size, self.max_batch))
        dummy = torch.zeros((bs, self.frame_h, self.frame_w, 3), dtype=torch.uint8)
        for _ in range(2):
            self.infer_batch(dummy, bs)
        if self.use_cuda_graph:
            self._capture_cuda_graph()
            if self._cuda_graph is not None and bs == self.max_batch:
                self.infer_batch(dummy, bs)
        self._cuda_stream.synchronize()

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
        if batch_u8_cpu.is_cuda:
            # GPU frame packing and optional stride selection run on the caller's stream.
            self._cuda_stream.wait_stream(torch.cuda.current_stream(batch_u8_cpu.device))
        with torch.cuda.stream(self._cuda_stream):
            x, scale, pad_left, pad_top, rx1, ry1 = self._preprocess(
                batch_u8_cpu,
                count,
                device=self.device,
                half=use_fp16_in,
                imgsz=self.imgsz,
                stride=self._stride,
                roi=self.roi,
            )
            t1 = time.perf_counter()

            if count == self.max_batch and self._cuda_graph is not None:
                # Zero-overhead CUDA Graph replay on static full-batch buffers
                if self._static_in_buf.data_ptr() != x.data_ptr():
                    self._static_in_buf.copy_(x)
                self._cuda_graph.replay()
                primary_view = self._out_bufs[self._primary_output]
            else:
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
                roi_x1=rx1,
                roi_y1=ry1,
                end2end=self._end2end,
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
