"""Core zero-deadlock multi-stream YOLO pipeline orchestrator.

Supports:
  - TensorRT FP16 / INT8 (ModelOpt Q/DQ) + CUDA Graph + GPU ROI cropping
  - PyTorchFast GPU preprocessing & Ultralytics accuracy reference
  - Staggered Detect-Every-K-Frames + C++20 Kalman predict_only() interleaving for 60-100+ streams
  - Pre-allocated Pinned Memory batch tensors + single GIL-released C++20 ByteTrack/Kinematics pass
  - On-demand JPEG preview encoding only for actively viewed streams
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import numpy as np
import torch

from yolobase.calibration import (
    CameraCalibration,
    load_calibrations_from_file,
    project_fitted_3d_cuboid,
    resolve_camera_calibration,
)
from yolobase.config import AppConfig
from yolobase.hybrid_cv import HybridMotionVerifier, LowFreqTransformerAuditor
from yolobase.inference import (
    MODELOPT_AVAILABLE,
    TRT_AVAILABLE,
    TRT_VERSION,
    BaseInferenceEngine,
    BatchInferenceResult,
    create_inference_engine,
)
from yolobase.ingest import BaseFrameSource, OpenCVStreamSource, SyntheticTrafficPool
from yolobase.ingest.cuda_frames import CudaFrameHub
from yolobase.native import NATIVE_COMPILER, create_frame_hub, create_stream_engine
from yolobase.native.parallel import track_batch
from yolobase.plugins import BasePlugin, StreamFrameResult, TrackedObject, TrafficAnalyticsPlugin
from yolobase.risk import RiskAssessmentPlugin

logger = logging.getLogger(__name__)


def _resolve_hybrid_class_ids(class_names: dict[int, str], hcfg: Any) -> tuple[bool, int, int, int]:
    """Align HybridMotionVerifier vehicle class IDs with the active model's label map.

    Prevents a COCO 80-class model (car=2, bus=5, truck=7) from being reclassified
    using the 5-class road taxonomy defaults (car=1, bus=2, truck=3).
    """
    enabled = bool(hcfg.enable_3d_size_prior)
    car_id = int(hcfg.car_class_id)
    bus_id = int(hcfg.bus_class_id)
    truck_id = int(hcfg.truck_class_id)
    if not class_names:
        return enabled, car_id, bus_id, truck_id

    norm_by_id = {int(k): str(v).strip().lower() for k, v in class_names.items()}
    if (
        norm_by_id.get(car_id) == "car"
        and norm_by_id.get(bus_id) == "bus"
        and norm_by_id.get(truck_id) == "truck"
    ):
        return enabled, car_id, bus_id, truck_id

    id_by_name: dict[str, int] = {}
    for cid, name in norm_by_id.items():
        id_by_name.setdefault(name, cid)
    if "car" in id_by_name and "bus" in id_by_name and "truck" in id_by_name:
        logger.info(
            "Aligned hybrid_cv 3D size prior class IDs to model taxonomy: car=%d, bus=%d, truck=%d",
            id_by_name["car"], id_by_name["bus"], id_by_name["truck"],
        )
        return enabled, id_by_name["car"], id_by_name["bus"], id_by_name["truck"]

    if enabled:
        logger.warning(
            "Disabling hybrid_cv 3D size prior: model taxonomy lacks matching car/bus/truck labels (%s)",
            list(norm_by_id.values())[:10],
        )
    return False, car_id, bus_id, truck_id


@dataclass(slots=True)
class DetectedBatch:
    slots: np.ndarray
    frame_ids: np.ndarray
    timestamps: np.ndarray
    offsets: np.ndarray
    detections: np.ndarray
    predict_flags: Optional[np.ndarray]
    inference: BatchInferenceResult
    gpu_count: int
    started: float
    packed: float


@dataclass
class PipelineMetrics:
    running: bool = False
    backend: str = ""
    model_name: str = ""
    imgsz: int = 640
    precision: str = "fp16"
    cuda_graph_active: bool = False
    detect_stride: int = 1
    adaptive_stride: bool = False
    roi: list[float] = field(default_factory=lambda: [0.0, 0.0, 1.0, 1.0])
    use_native: bool = True
    native_compiler: str = NATIVE_COMPILER
    trt_available: bool = TRT_AVAILABLE
    trt_version: str = TRT_VERSION
    modelopt_available: bool = MODELOPT_AVAILABLE
    num_streams: int = 0
    batch_size: int = 30
    total_fps: float = 0.0
    per_stream_fps: float = 0.0
    gpu_detect_fps: float = 0.0
    batches_per_sec: float = 0.0
    avg_batch_fill: float = 0.0
    pack_ms: float = 0.0
    preprocess_ms: float = 0.0
    forward_ms: float = 0.0
    nms_ms: float = 0.0
    track_kinematics_ms: float = 0.0
    plugin_ms: float = 0.0
    cycle_ms: float = 0.0
    frame_age_p95_ms: float = 0.0
    fused_preprocess_active: bool = False
    hybrid_cv_active: bool = False
    hybrid_soft_rescued: int = 0
    hybrid_blob_rescued: int = 0
    hybrid_horizon_filtered: int = 0
    hybrid_size_reclassified: int = 0
    ingest_decoder: str = "opencv"
    total_frames_processed: int = 0
    total_detections: int = 0
    gpu_name: str = ""
    gpu_vram_alloc_mb: float = 0.0
    gpu_vram_reserved_mb: float = 0.0


class YoloPipeline:
    """Reusable, runtime-reconfigurable multi-stream YOLO processing engine."""

    def __init__(self, config: AppConfig, plugins: Optional[list[BasePlugin]] = None):
        self.config = config
        self.plugins: list[BasePlugin] = (
            plugins if plugins is not None else [TrafficAnalyticsPlugin(), RiskAssessmentPlugin()]
        )
        self._traffic_plugin: Optional[TrafficAnalyticsPlugin] = next(
            (p for p in self.plugins if isinstance(p, TrafficAnalyticsPlugin)), None
        )
        self._risk_plugin: Optional[RiskAssessmentPlugin] = next(
            (p for p in self.plugins if isinstance(p, RiskAssessmentPlugin)), None
        )

        self._lifecycle_lock = threading.RLock()
        self._running = False
        self._stop_event = threading.Event()
        self._frame_signal = threading.Event()
        self._infer_thread: Optional[threading.Thread] = None

        self._hub: Any = None
        self._hub_is_native: bool = False
        self._stream_engine: Any = None
        self._engine_is_native: bool = False
        self._gpu_engine: Optional[BaseInferenceEngine] = None
        self._pack_frames: Optional[torch.Tensor] = None
        self._detect_frames: Optional[torch.Tensor] = None

        self._sim_pool: Optional[SyntheticTrafficPool] = None
        self._custom_sources: list[BaseFrameSource] = []
        self._decoder_name = config.ingest.decoder
        self._stream_ids: list[str] = []
        self._stream_id_to_slot: dict[str, int] = {}
        self._slot_tick: list[int] = []
        self._slot_phase: list[int] = []
        self._stream_cals: list[Optional[CameraCalibration]] = []
        self._track_headings: list[dict[int, tuple[float, float, float, float, float]]] = []
        self._hybrid_verifier: Optional[HybridMotionVerifier] = None
        self._transformer_auditor: Optional[LowFreqTransformerAuditor] = None

        self._metrics_lock = threading.Lock()
        self._stream_frame_counts: list[int] = []
        self._stream_detected_frames: list[int] = []
        self._stream_total_ids: list[int] = []
        self._frame_age_ms = deque(maxlen=2048)
        self._stream_fps: list[float] = []
        self._stream_win_counts: list[int] = []
        self._stream_det_counts: list[int] = []
        self._stream_track_counts: list[int] = []
        self._stream_avg_speeds: list[float] = []
        self._stream_flow: list[float] = []
        self._fps_win_start = time.perf_counter()

        self._hist_pack = deque(maxlen=30)
        self._hist_pre = deque(maxlen=30)
        self._hist_fwd = deque(maxlen=30)
        self._hist_nms = deque(maxlen=30)
        self._hist_trk = deque(maxlen=30)
        self._hist_plg = deque(maxlen=30)
        self._hist_cycle = deque(maxlen=30)
        self._hist_bs = deque(maxlen=30)
        self._win_total_frames = 0
        self._win_gpu_frames = 0
        self._win_batches = 0
        self._lifetime_frames = 0
        self._lifetime_dets = 0
        self._cached_total_fps = 0.0
        self._cached_gpu_fps = 0.0
        self._cached_batches_sec = 0.0
        self._fps_history: deque[dict[str, float]] = deque(maxlen=60)

        self._preview_cache_lock = threading.Lock()
        self._preview_cache: dict[tuple[int, bool, str], tuple[int, float, bytes, int, float]] = {}

        self._gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    @property
    def traffic_plugin(self) -> Optional[TrafficAnalyticsPlugin]:
        return self._traffic_plugin

    @property
    def risk_plugin(self) -> Optional[RiskAssessmentPlugin]:
        return self._risk_plugin

    @property
    def stream_ids(self) -> list[str]:
        return list(self._stream_ids)

    def start(self) -> None:
        with self._lifecycle_lock:
            if self._running:
                return
            self._stop_event.clear()
            self._frame_signal.clear()

            cfg = self.config
            n_streams = max(1, cfg.ingest.num_streams)
            w, h = cfg.ingest.width, cfg.ingest.height
            detect_stride = max(1, int(cfg.inference.detect_stride))
            # Pack up to all streams per cycle; GPU batch size scales by 1/detect_stride when strided
            pack_cap = max(1, min(cfg.inference.batch_size, n_streams))
            gpu_max_batch = max(1, (pack_cap + detect_stride - 1) // detect_stride) if detect_stride > 1 else pack_cap

            decoders = {s.decoder or cfg.ingest.decoder for s in cfg.ingest.streams[:n_streams]} or {cfg.ingest.decoder}
            device_frames = "nvdec" in decoders
            self._decoder_name = "mixed" if len(decoders) > 1 else next(iter(decoders))
            if device_frames:
                if cfg.ingest.mode != "rtsp" or not cfg.ingest.streams or cfg.inference.backend.strip().lower() != "tensorrt":
                    raise ValueError("ingest.decoder=nvdec requires RTSP streams and the TensorRT backend")
                if not torch.cuda.is_available():
                    raise RuntimeError("NVDEC ingest requires CUDA")
            self._init_sources(n_streams, w, h, cfg.ingest.fps)
            if device_frames:
                self._hub, self._hub_is_native = CudaFrameHub(n_streams, h, w), False
            else:
                self._hub, self._hub_is_native = create_frame_hub(n_streams, h, w, 3, use_native=cfg.native.enabled)
            self._stream_engine, self._engine_is_native = create_stream_engine(
                use_native=cfg.native.enabled,
                max_streams=n_streams,
                frame_w=w,
                frame_h=h,
                high_thresh=cfg.tracking.track_high_thresh,
                low_thresh=cfg.tracking.track_low_thresh,
                new_thresh=cfg.tracking.new_track_thresh,
                track_buffer=cfg.tracking.track_buffer,
                match_thresh=cfg.tracking.match_thresh,
                pixel_to_meter=cfg.analytics.pixel_to_meter,
                cold_start_kmh=cfg.analytics.cold_start_kmh,
                static_thresh_kmh=cfg.analytics.static_speed_threshold_kmh,
                static_timeout_s=cfg.analytics.static_timeout_seconds,
                zone_margin=cfg.analytics.zone_margin,
                anchor_y_ratio=cfg.analytics.anchor_y_ratio,
            )
            self._apply_stream_calibrations(w, h)

            allocation = {"device": "cuda:0"} if device_frames else {"pin_memory": torch.cuda.is_available()}
            idle_stride = (
                max(detect_stride, int(cfg.inference.idle_detect_stride))
                if cfg.inference.adaptive_stride
                else detect_stride
            )
            use_adaptive = (
                bool(cfg.inference.adaptive_stride)
                and (idle_stride > detect_stride)
                and hasattr(self._hub, "get_motion_scores")
            )
            use_selected_pack = (detect_stride > 1 or use_adaptive) and hasattr(self._hub, "pack_batch_selected")
            if use_selected_pack:
                # Zero-copy strided path: allocate ONLY the compact GPU-detect pinned staging buffer!
                self._detect_frames = torch.empty((gpu_max_batch, h, w, 3), dtype=torch.uint8, **allocation)
                self._pack_frames = self._detect_frames
            else:
                self._pack_frames = torch.empty((pack_cap, h, w, 3), dtype=torch.uint8, **allocation)
                self._detect_frames = (
                    self._pack_frames
                    if (detect_stride == 1 and not use_adaptive)
                    else torch.empty((pack_cap, h, w, 3), dtype=torch.uint8, **allocation)
                )

            model_path = str(cfg.resolve_path(cfg.inference.model_path))
            cache_dir = str(cfg.resolve_path(cfg.inference.engine_cache_dir))
            calib_dir = str(cfg.resolve_path(cfg.inference.calib_dir)) if cfg.inference.calib_dir else ""
            # When Hybrid CV verification is enabled, decode down to soft_conf_threshold in the
            # same single GPU pass so Traditional CV + BEV geometry can rescue weak candidates at 0 GPU cost!
            hcfg = cfg.hybrid_cv
            engine_conf = (
                min(float(cfg.inference.conf_threshold), float(hcfg.soft_conf_threshold))
                if hcfg.enabled
                else float(cfg.inference.conf_threshold)
            )
            requested_backend = cfg.inference.backend.strip().lower()
            effective_backend = requested_backend
            if requested_backend == "tensorrt" and not TRT_AVAILABLE:
                logger.warning(
                    "TensorRT is not installed in this Python environment; falling back to 'pytorch_fast'."
                )
                effective_backend = "pytorch_fast"

            try:
                self._gpu_engine = create_inference_engine(
                    effective_backend,
                    model_path,
                    cache_dir=cache_dir,
                    imgsz=cfg.inference.imgsz,
                    half=cfg.inference.half,
                    precision=cfg.inference.precision,
                    use_cuda_graph=cfg.inference.use_cuda_graph,
                    roi=cfg.inference.roi,
                    calib_dir=calib_dir,
                    calib_images=cfg.inference.calib_images,
                    conf_threshold=engine_conf,
                    iou_threshold=cfg.inference.iou_threshold,
                    max_det=cfg.inference.max_det,
                    max_batch=gpu_max_batch if (detect_stride == 1 or use_selected_pack) else pack_cap,
                    frame_h=h,
                    frame_w=w,
                    class_filter=cfg.inference.class_filter,
                    fused_preprocess=cfg.inference.fused_preprocess,
                )
            except FileNotFoundError as exc:
                if not Path(model_path).is_file():
                    raise FileNotFoundError(
                        f"Missing YOLO model weights (.pt): {model_path}. "
                        "Place the weights file at that path or update inference.model_path in your config."
                    ) from exc
                raise
            self._gpu_engine.warmup(batch_size=gpu_max_batch)

            self._hybrid_verifier = None
            self._transformer_auditor = None
            if hcfg.enabled:
                use_size_prior, car_cid, bus_cid, truck_cid = _resolve_hybrid_class_ids(
                    self._gpu_engine.class_names, hcfg
                )
                self._hybrid_verifier = HybridMotionVerifier(
                    num_streams=n_streams,
                    frame_w=w,
                    frame_h=h,
                    conf_threshold=float(cfg.inference.conf_threshold),
                    soft_conf_threshold=float(hcfg.soft_conf_threshold),
                    bg_alpha=float(hcfg.bg_alpha),
                    fg_diff_thresh=float(hcfg.fg_diff_thresh),
                    enable_blob_rescue=bool(hcfg.enable_blob_rescue),
                    enable_3d_size_prior=use_size_prior,
                    max_car_phys_height_m=float(hcfg.max_car_phys_height_m),
                    max_car_phys_area_m2=float(hcfg.max_car_phys_area_m2),
                    anchor_y_ratio=float(cfg.analytics.anchor_y_ratio),
                    car_class_id=car_cid,
                    bus_class_id=bus_cid,
                    truck_class_id=truck_cid,
                )
                if hcfg.transformer_audit_enabled and hcfg.transformer_model_path:
                    t_path = str(cfg.resolve_path(hcfg.transformer_model_path))
                    self._transformer_auditor = LowFreqTransformerAuditor(
                        num_streams=n_streams,
                        model_path=t_path,
                        device=str(hcfg.transformer_device),
                        interval_s=float(hcfg.transformer_interval_s),
                        conf_threshold=float(hcfg.transformer_conf_threshold),
                        imgsz=cfg.inference.imgsz,
                    )

            with self._preview_cache_lock:
                self._preview_cache.clear()

            # Stagger per-slot detection phase so every cycle evenly splits GPU work across 1/detect_stride
            # (and across 1/idle_stride when Reducto adaptive motion-gated stride relaxes quiet streams)
            phase_mod = max(detect_stride, idle_stride if use_adaptive else detect_stride)
            self._slot_tick = [0] * n_streams
            self._slot_phase = [i % phase_mod for i in range(n_streams)]
            self._track_headings = [{} for _ in range(n_streams)]

            with self._metrics_lock:
                self._stream_frame_counts = [0] * n_streams
                self._stream_detected_frames = [0] * n_streams
                self._stream_total_ids = [0] * n_streams
                self._frame_age_ms.clear()
                self._stream_fps = [0.0] * n_streams
                self._stream_win_counts = [0] * n_streams
                self._stream_det_counts = [0] * n_streams
                self._stream_track_counts = [0] * n_streams
                self._stream_avg_speeds = [0.0] * n_streams
                self._stream_flow = [0.0] * n_streams
                self._fps_win_start = time.perf_counter()
                self._win_total_frames = 0
                self._win_gpu_frames = 0
                self._win_batches = 0
                self._lifetime_frames = 0
                self._lifetime_dets = 0
                self._cached_total_fps = 0.0
                self._cached_gpu_fps = 0.0
                self._cached_batches_sec = 0.0
                self._fps_history.clear()
                for dq in (self._hist_pack, self._hist_pre, self._hist_fwd, self._hist_nms,
                           self._hist_trk, self._hist_plg, self._hist_cycle, self._hist_bs):
                    dq.clear()

            for plugin in self.plugins:
                plugin.on_start(self._stream_ids)

            self._running = True
            self._infer_thread = threading.Thread(
                target=self._inference_loop, name="yolobase-infer", daemon=True
            )
            self._infer_thread.start()

            if self._sim_pool is not None:
                self._sim_pool.start(self._on_frame)
            for src in self._custom_sources:
                src.start(self._on_frame)
            if self._transformer_auditor is not None and self._hub is not None:
                def _audit_frame(slot_idx: int) -> Optional[np.ndarray]:
                    if self._hub is None or not self._running:
                        return None
                    fr, fid, _ = self._hub.read_latest(slot_idx)
                    return fr if (fr is not None and fid >= 0) else None
                prio_fn = self._hybrid_verifier.pop_priority_audit_slot if self._hybrid_verifier else None
                self._transformer_auditor.start(_audit_frame, prio_fn)

            logger.info(
                "YoloPipeline started: streams=%d, pack=%d, stride=%d, backend=%s(%s), cuda_graph=%s, roi=%s",
                n_streams, pack_cap, detect_stride, self._gpu_engine.backend_name, self._gpu_engine.precision,
                self._gpu_engine.cuda_graph_active, cfg.inference.roi,
            )

    def stop(self) -> None:
        with self._lifecycle_lock:
            if not self._running:
                return
            self._running = False
            self._stop_event.set()
            self._frame_signal.set()

            if self._sim_pool is not None:
                self._sim_pool.stop()
                self._sim_pool = None
            for src in self._custom_sources:
                src.request_stop()
            for src in self._custom_sources:
                src.stop()
            self._custom_sources.clear()

            if self._transformer_auditor is not None:
                self._transformer_auditor.stop()
                self._transformer_auditor = None
            self._hybrid_verifier = None

            if self._infer_thread is not None:
                self._infer_thread.join()
                self._infer_thread = None

            for plugin in self.plugins:
                try:
                    plugin.on_stop()
                except Exception:
                    logger.exception("Plugin %s on_stop failed", plugin.name)

            if self._gpu_engine is not None:
                self._gpu_engine.close()
                self._gpu_engine = None
            self._pack_frames = None
            self._detect_frames = None
            if isinstance(self._hub, CudaFrameHub):
                self._hub = None
            logger.info("YoloPipeline stopped")

    def reconfigure(self, updates: dict[str, Any]) -> dict[str, Any]:
        """Hot-reconfigure backend, precision, CUDA Graph, ROI, detect_stride, model, or streams."""
        with self._lifecycle_lock:
            was_running = self._running
            if was_running:
                self.stop()

            inf = self.config.inference
            ing = self.config.ingest
            nat = self.config.native

            if "backend" in updates and updates["backend"]:
                inf.backend = str(updates["backend"])
            if "precision" in updates and updates["precision"]:
                inf.precision = str(updates["precision"]).lower()
                inf.half = inf.precision in ("fp16", "int8")
            if "use_cuda_graph" in updates and updates["use_cuda_graph"] is not None:
                inf.use_cuda_graph = bool(updates["use_cuda_graph"])
            if "detect_stride" in updates and updates["detect_stride"] is not None:
                inf.detect_stride = max(1, min(5, int(updates["detect_stride"])))
            if "adaptive_stride" in updates and updates["adaptive_stride"] is not None:
                inf.adaptive_stride = bool(updates["adaptive_stride"])
            if "idle_detect_stride" in updates and updates["idle_detect_stride"] is not None:
                inf.idle_detect_stride = max(1, min(8, int(updates["idle_detect_stride"])))
            if "idle_motion_thresh" in updates and updates["idle_motion_thresh"] is not None:
                inf.idle_motion_thresh = max(0.0, float(updates["idle_motion_thresh"]))
            if "roi" in updates and isinstance(updates["roi"], list) and len(updates["roi"]) == 4:
                inf.roi = [float(v) for v in updates["roi"]]
            if "model_path" in updates and updates["model_path"]:
                inf.model_path = str(updates["model_path"])
            if "imgsz" in updates and updates["imgsz"]:
                inf.imgsz = int(updates["imgsz"])
            if "batch_size" in updates and updates["batch_size"]:
                inf.batch_size = int(updates["batch_size"])
            if "batch_collect_ms" in updates and updates["batch_collect_ms"] is not None:
                inf.batch_collect_ms = float(updates["batch_collect_ms"])
            if "conf_threshold" in updates and updates["conf_threshold"] is not None:
                inf.conf_threshold = float(updates["conf_threshold"])
            if "num_streams" in updates and updates["num_streams"]:
                ing.num_streams = max(1, min(90, int(updates["num_streams"])))
            if "source_fps" in updates and updates["source_fps"]:
                ing.fps = max(1, min(60, int(updates["source_fps"])))
            if "use_native" in updates and updates["use_native"] is not None:
                nat.enabled = bool(updates["use_native"])
            if "calibration_file" in updates and updates["calibration_file"] is not None:
                self.config.analytics.calibration_file = str(updates["calibration_file"])
            if "anchor_y_ratio" in updates and updates["anchor_y_ratio"] is not None:
                self.config.analytics.anchor_y_ratio = float(updates["anchor_y_ratio"])

            if inf.batch_size > ing.num_streams:
                inf.batch_size = ing.num_streams

            if was_running:
                self.start()
            return self.get_metrics().__dict__

    def _apply_stream_calibrations(self, w: int, h: int) -> None:
        """Load per-stream BEV homographies & vanishing points into the stream kinematics engine."""
        if self._stream_engine is None:
            return
        cfg = self.config
        file_cals: dict[str, Any] = {}
        cal_path_raw = (cfg.analytics.calibration_file or "").strip()
        if cal_path_raw:
            cal_path = cfg.resolve_path(cal_path_raw)
            if cal_path.exists():
                try:
                    file_cals = load_calibrations_from_file(cal_path, w, h)
                except Exception:
                    logger.exception("Failed to load calibration_file=%s", cal_path)
            else:
                logger.warning("Configured calibration_file does not exist: %s", cal_path)

        spec_by_id = {s.id: s for s in cfg.ingest.streams}
        self._stream_cals = [None] * len(self._stream_ids)
        applied_bev = 0
        applied_vp = 0
        for slot, sid in enumerate(self._stream_ids):
            cal = file_cals.get(sid)
            spec = spec_by_id.get(sid)
            if spec is not None:
                override = resolve_camera_calibration(
                    sid,
                    {
                        "bev_matrix": spec.bev_matrix,
                        "vp_y": spec.vp_y,
                        "camera_3d": spec.camera_3d,
                        "image_points": spec.image_points,
                        "ground_points": spec.ground_points,
                    },
                    w,
                    h,
                )
                if override is not None:
                    cal = override
            if cal is None:
                continue
            self._stream_cals[slot] = cal
            if cal.bev_matrix is not None:
                self._stream_engine.set_bev_matrix(slot, cal.bev_matrix.reshape(-1))
                applied_bev += 1
            if cal.vp_y is not None:
                self._stream_engine.set_vp_y(slot, float(cal.vp_y))
                applied_vp += 1
        if applied_bev or applied_vp:
            logger.info(
                "Applied camera calibrations: bev=%d/%d, vp=%d/%d (file=%s)",
                applied_bev, len(self._stream_ids), applied_vp, len(self._stream_ids), cal_path_raw or "inline",
            )

    def _init_sources(self, n_streams: int, w: int, h: int, fps: int) -> None:
        self._sim_pool = None
        self._custom_sources = []
        self._stream_ids = []
        self._stream_id_to_slot = {}

        mode = self.config.ingest.mode
        if mode in ("rtsp", "video_file") and self.config.ingest.streams:
            is_file = mode == "video_file"
            for idx, spec in enumerate(self.config.ingest.streams[:n_streams]):
                source_type = OpenCVStreamSource
                options = {"is_file": is_file, "decoder_threads": self.config.ingest.decoder_threads}
                if (spec.decoder or self.config.ingest.decoder) == "nvdec":
                    from yolobase.ingest.nvdec_source import NvdecStreamSource

                    source_type, options = NvdecStreamSource, {}
                src = source_type(
                    slot_idx=idx,
                    stream_id=spec.id,
                    name=spec.name or spec.id,
                    url=spec.url,
                    width=w,
                    height=h,
                    target_fps=fps,
                    **options,
                )
                self._custom_sources.append(src)
                self._stream_ids.append(spec.id)
                self._stream_id_to_slot[spec.id] = idx
        else:
            render_workers = min(8, max(2, n_streams // 8))
            self._sim_pool = SyntheticTrafficPool(
                num_streams=n_streams,
                width=w,
                height=h,
                target_fps=fps,
                vehicles_per_stream=5,
                render_workers=render_workers,
            )
            for src in self._sim_pool.sources:
                self._stream_ids.append(src.stream_id)
                self._stream_id_to_slot[src.stream_id] = src.slot_idx

    def _on_frame(self, slot_idx: int, frame: np.ndarray | torch.Tensor, frame_id: int, timestamp_s: float) -> None:
        hub = self._hub
        if hub is None or not self._running:
            return
        hub.push_frame(slot_idx, frame, frame_id, timestamp_s)
        self._frame_signal.set()

    def _inference_loop(self) -> None:
        workers = min(self.config.native.post_workers, len(self._stream_ids)) if self._engine_is_native else 1
        with ExitStack() as resources:
            tracking = None
            if workers > 1:
                tracking = resources.enter_context(ThreadPoolExecutor(workers, thread_name_prefix="tracker"))
            post = None
            if self.config.inference.overlap_postprocess:
                post = resources.enter_context(ThreadPoolExecutor(1, thread_name_prefix="postprocess"))
            pending = None
            for batch in self._detected_batches():
                if pending is not None:
                    pending.result()
                if post is None:
                    self._complete_batch(batch, tracking, workers)
                else:
                    pending = post.submit(self._complete_batch, batch, tracking, workers)
            if pending is not None:
                pending.result()

    def _detected_batches(self):
        cfg = self.config
        n_streams = len(self._stream_ids)
        pack_cap = max(1, min(cfg.inference.batch_size, n_streams))
        collect_s = max(0.0, cfg.inference.batch_collect_ms / 1000.0)
        detect_stride = max(1, int(cfg.inference.detect_stride))
        idle_stride = (
            max(detect_stride, int(cfg.inference.idle_detect_stride))
            if cfg.inference.adaptive_stride
            else detect_stride
        )
        idle_thresh = float(cfg.inference.idle_motion_thresh)
        use_adaptive = (
            bool(cfg.inference.adaptive_stride)
            and (idle_stride > detect_stride)
            and hasattr(self._hub, "get_motion_scores")
        )
        use_selected_pack = (detect_stride > 1 or use_adaptive) and hasattr(self._hub, "pack_batch_selected")
        pack_view = self._pack_frames if self._pack_frames.is_cuda else self._pack_frames.numpy()
        detect_view = self._detect_frames if self._detect_frames.is_cuda else self._detect_frames.numpy()
        copy_mask = np.ones(n_streams, dtype=np.uint8)

        while self._running:
            if self._hub.ready_count() == 0:
                self._frame_signal.wait(timeout=0.005)
                self._frame_signal.clear()
                if not self._running:
                    break
                if self._hub.ready_count() == 0:
                    continue

            if collect_s > 0.0 and self._hub.ready_count() < pack_cap:
                deadline = time.perf_counter() + collect_s
                while self._running and self._hub.ready_count() < pack_cap:
                    rem = deadline - time.perf_counter()
                    if rem <= 0.0:
                        break
                    self._stop_event.wait(min(rem, 0.001))

            if not self._running:
                break

            t_cycle0 = time.perf_counter()

            # Stage 1 & 2: Pack latest frames and run GPU inference
            if detect_stride == 1 and not use_adaptive:
                count, slots, fids, timestamps = self._hub.pack_batch(pack_view, pack_cap)
                if count == 0:
                    continue
                t_pack1 = time.perf_counter()
                predict_flags = None
                gpu_count = count
                try:
                    inf_res = self._gpu_engine.infer_batch(self._pack_frames, count)
                except Exception:
                    logger.exception("GPU batch inference failed")
                    continue
                full_offsets = inf_res.det_offsets
                full_dets = inf_res.flat_dets
            elif use_selected_pack:
                # Zero-copy strided packing + Reducto microsecond motion-gated adaptive stride:
                # quiet/static cameras relax to idle_stride, active traffic stays at full detect_stride.
                motion_scores = self._hub.get_motion_scores() if use_adaptive else None
                for slot in range(n_streams):
                    tick = self._slot_tick[slot]
                    eff_stride = detect_stride
                    if (
                        motion_scores is not None
                        and float(motion_scores[slot]) < idle_thresh
                        and self._stream_avg_speeds[slot] < 4.0
                    ):
                        eff_stride = idle_stride
                    phase = self._slot_phase[slot] if slot < len(self._slot_phase) else 0
                    copy_mask[slot] = 1 if (tick < 2 or ((tick + phase) % eff_stride) == 0) else 0
                count, gpu_count, slots, fids, timestamps, copied_flags = self._hub.pack_batch_selected(
                    detect_view, pack_cap, copy_mask
                )
                if count == 0:
                    continue
                for b in range(count):
                    slot = int(slots[b])
                    self._slot_tick[slot] += 1
                t_pack1 = time.perf_counter()
                predict_flags = (1 - copied_flags).astype(np.uint8, copy=False)

                if gpu_count > 0:
                    try:
                        inf_res = self._gpu_engine.infer_batch(self._detect_frames, gpu_count)
                    except Exception:
                        logger.exception("GPU strided batch inference failed")
                        continue
                    full_offsets = np.zeros(count + 1, dtype=np.int32)
                    det_cursor = 0
                    det_pos = 0
                    for b in range(count):
                        if copied_flags[b]:
                            n_d = int(inf_res.det_offsets[det_cursor + 1] - inf_res.det_offsets[det_cursor])
                            det_pos += n_d
                            det_cursor += 1
                        full_offsets[b + 1] = det_pos
                    full_dets = inf_res.flat_dets
                else:
                    inf_res = BatchInferenceResult(
                        det_offsets=np.zeros(1, dtype=np.int32),
                        flat_dets=np.empty((0, 6), dtype=np.float32),
                        preprocess_ms=0.0,
                        forward_ms=0.0,
                        nms_ms=0.0,
                    )
                    full_offsets = np.zeros(count + 1, dtype=np.int32)
                    full_dets = inf_res.flat_dets
            else:
                count, slots, fids, timestamps = self._hub.pack_batch(pack_view, pack_cap)
                if count == 0:
                    continue
                t_pack1 = time.perf_counter()
                motion_scores = self._hub.get_motion_scores() if use_adaptive else None
                predict_flags = np.zeros(count, dtype=np.uint8)
                det_batch_indices: list[int] = []
                for b in range(count):
                    slot = int(slots[b])
                    tick = self._slot_tick[slot]
                    self._slot_tick[slot] = tick + 1
                    eff_stride = detect_stride
                    if (
                        motion_scores is not None
                        and float(motion_scores[slot]) < idle_thresh
                        and self._stream_avg_speeds[slot] < 4.0
                    ):
                        eff_stride = idle_stride
                    phase = self._slot_phase[slot] if slot < len(self._slot_phase) else 0
                    if tick >= 2 and ((tick + phase) % eff_stride) != 0:
                        predict_flags[b] = 1
                    else:
                        det_batch_indices.append(b)

                gpu_count = len(det_batch_indices)
                if gpu_count > 0:
                    for out_i, src_b in enumerate(det_batch_indices):
                        detect_view[out_i] = pack_view[src_b]
                    try:
                        inf_res = self._gpu_engine.infer_batch(self._detect_frames, gpu_count)
                    except Exception:
                        logger.exception("GPU strided batch inference failed")
                        continue
                    full_offsets = np.zeros(count + 1, dtype=np.int32)
                    det_cursor = 0
                    det_pos = 0
                    det_idx_set = set(det_batch_indices)
                    for b in range(count):
                        if b in det_idx_set:
                            n_d = int(inf_res.det_offsets[det_cursor + 1] - inf_res.det_offsets[det_cursor])
                            det_pos += n_d
                            det_cursor += 1
                        full_offsets[b + 1] = det_pos
                    full_dets = inf_res.flat_dets
                else:
                    inf_res = BatchInferenceResult(
                        det_offsets=np.zeros(1, dtype=np.int32),
                        flat_dets=np.empty((0, 6), dtype=np.float32),
                        preprocess_ms=0.0,
                        forward_ms=0.0,
                        nms_ms=0.0,
                    )
                    full_offsets = np.zeros(count + 1, dtype=np.int32)
                    full_dets = inf_res.flat_dets

            yield DetectedBatch(slots, fids, timestamps, full_offsets, full_dets,
                                predict_flags, inf_res, gpu_count, t_cycle0, t_pack1)

    def _complete_batch(self, batch, pool, workers):
        slots, fids, timestamps = batch.slots, batch.frame_ids, batch.timestamps
        full_offsets, full_dets = batch.offsets, batch.detections
        predict_flags, inf_res = batch.predict_flags, batch.inference
        count, gpu_count = len(slots), batch.gpu_count
        t_cycle0, t_pack1 = batch.started, batch.packed
        class_names = self._gpu_engine.class_names
        t_trk0 = time.perf_counter()

        # Optional Traditional CV + BEV Geometry Hybrid Verifier & Slow-Tier Transformer Merger
        # Runs overlapped with the next GPU batch when overlap_postprocess=True (~0.5-1.0 ms CPU).
        verifier = self._hybrid_verifier
        if verifier is not None and self._hub is not None and not isinstance(self._hub, CudaFrameHub):
            new_offsets = np.zeros(count + 1, dtype=np.int32)
            chunks: list[np.ndarray] = []
            pos = 0
            auditor = self._transformer_auditor
            for b in range(count):
                slot = int(slots[b])
                s_d, e_d = int(full_offsets[b]), int(full_offsets[b + 1])
                if predict_flags is not None and predict_flags[b] != 0:
                    new_offsets[b + 1] = pos
                    continue
                slice_dets = full_dets[s_d:e_d]
                fr, fid_r, _ = self._hub.read_latest(slot)
                frame_bgr = fr if (fr is not None and fid_r >= 0) else None
                cal = self._stream_cals[slot] if slot < len(self._stream_cals) else None
                extra_dets = auditor.consume_slot_dets(slot) if auditor is not None else None
                verified = verifier.verify_and_rescue(slot, frame_bgr, slice_dets, cal=cal, extra_audit_dets=extra_dets)
                if len(verified) > 0:
                    chunks.append(verified)
                    pos += len(verified)
                new_offsets[b + 1] = pos
            full_offsets = new_offsets
            full_dets = np.vstack(chunks).astype(np.float32, copy=False) if chunks else np.empty((0, 6), dtype=np.float32)

        out_offsets, items_f32, items_i32, summaries = track_batch(
            self._stream_engine, pool, workers, slots, timestamps, full_offsets, full_dets, predict_flags
        )
        t_trk1 = time.perf_counter()

        # Stage 4: Notify plugins
        t_plg0 = time.perf_counter()
        wall_ms = int(time.time() * 1000)
        batch_results: list[StreamFrameResult] = []
        batch_det_total = int(len(full_dets))

        anchor_y_ratio = float(self.config.analytics.anchor_y_ratio)
        for b in range(count):
            slot = int(slots[b])
            cid = self._stream_ids[slot]
            s_i, e_i = int(out_offsets[b]), int(out_offsets[b + 1])
            cal = self._stream_cals[slot] if slot < len(self._stream_cals) else None
            H_mat = cal.bev_matrix if (cal is not None and cal.cam_pos is not None) else None
            h_map = self._track_headings[slot] if slot < len(self._track_headings) else None
            ts_b = float(timestamps[b])
            objs: list[TrackedObject] = []
            for k in range(s_i, e_i):
                f_row = items_f32[k]
                i_row = items_i32[k]
                tid = int(i_row[0])
                cls_id = int(i_row[1])
                cname = class_names.get(cls_id, str(cls_id))
                bbox = [float(f_row[0]), float(f_row[1]), float(f_row[2]), float(f_row[3])]
                cuboid_2d = None
                world_x: Optional[float] = None
                world_z: Optional[float] = None
                if H_mat is not None and h_map is not None:
                    # Skip heading update while bbox is clipped by frame border (prevents edge-slide yaw bias)
                    edge_m = max(4.0, 0.012 * min(float(cal.frame_w), float(cal.frame_h)))
                    is_clipped = (
                        bbox[0] <= edge_m
                        or bbox[1] <= edge_m
                        or bbox[2] >= (float(cal.frame_w) - edge_m)
                        or bbox[3] >= (float(cal.frame_h) - edge_m)
                    )
                    u_a = 0.5 * (bbox[0] + bbox[2])
                    v_a = bbox[1] + anchor_y_ratio * (bbox[3] - bbox[1])
                    gw = float(H_mat[2, 0] * u_a + H_mat[2, 1] * v_a + H_mat[2, 2])
                    if abs(gw) > 1e-6:
                        gx = float(H_mat[0, 0] * u_a + H_mat[0, 1] * v_a + H_mat[0, 2]) / gw
                        gz = float(H_mat[1, 0] * u_a + H_mat[1, 1] * v_a + H_mat[1, 2]) / gw
                        vp_ok = (cal.vp_y is None) or (v_a > float(cal.vp_y) + 4.0)
                        if vp_ok and math.isfinite(gx) and math.isfinite(gz):
                            dist_ok = True
                            if cal.cam_pos is not None:
                                dist_ok = math.hypot(gx - float(cal.cam_pos[0]), gz - float(cal.cam_pos[2])) <= 115.0
                            if dist_ok and -520.0 <= gx <= 520.0 and -380.0 <= gz <= 380.0:
                                world_x = gx
                                world_z = gz
                        prev = h_map.get(tid)
                        if prev is None:
                            if not is_clipped:
                                h_map[tid] = (gx, gz, 0.0, 0.0, ts_b)
                            hx, hz = 0.0, 0.0
                        else:
                            rgx, rgz, hx, hz, _ = prev
                            if is_clipped:
                                h_map[tid] = (rgx, rgz, hx, hz, ts_b)
                            else:
                                dx, dz = gx - rgx, gz - rgz
                                dist = math.hypot(dx, dz)
                                # Require >=1.2m initial run before locking heading (avoids 2px jitter yaw error!)
                                min_step = 1.20 if (hx == 0.0 and hz == 0.0) else 0.65
                                if min_step <= dist <= 18.0:
                                    nhx, nhz = dx / dist, dz / dist
                                    if hx != 0.0 or hz != 0.0:
                                        # Smooth EMA heading update along trajectory
                                        ex = 0.75 * hx + 0.25 * nhx
                                        ez = 0.75 * hz + 0.25 * nhz
                                        en = math.hypot(ex, ez)
                                        if en > 1e-4:
                                            hx, hz = ex / en, ez / en
                                        else:
                                            hx, hz = nhx, nhz
                                    else:
                                        hx, hz = nhx, nhz
                                    h_map[tid] = (gx, gz, hx, hz, ts_b)
                                else:
                                    # Stopped or small jitter: keep persisted travel heading!
                                    h_map[tid] = (rgx, rgz, hx, hz, ts_b)
                        if (not is_clipped) and (hx != 0.0 or hz != 0.0):
                            cuboid_2d = project_fitted_3d_cuboid(cal, bbox, gx, gz, hx, hz, cname)
                objs.append(
                    TrackedObject(
                        track_id=tid,
                        class_id=cls_id,
                        class_name=cname,
                        bbox=bbox,
                        confidence=float(f_row[4]),
                        speed_kmh=float(f_row[5]),
                        velocity_mps=float(f_row[6]),
                        acceleration_mps2=float(f_row[7]),
                        section_id=int(i_row[2]),
                        preceding_id=int(i_row[3]),
                        space_headway_m=float(f_row[8]),
                        cuboid_2d=cuboid_2d,
                        world_x=world_x,
                        world_z=world_z,
                    )
                )
            if h_map is not None and len(h_map) > 128:
                stale_ids = [t_k for t_k, val in h_map.items() if ts_b - val[4] > 6.0]
                for t_k in stale_ids:
                    del h_map[t_k]
            summ = summaries[b]
            batch_results.append(
                StreamFrameResult(
                    slot_idx=slot,
                    stream_id=cid,
                    frame_id=int(fids[b]),
                    timestamp_s=float(timestamps[b]),
                    timestamp_ms=wall_ms,
                    objects=objs,
                    vehicle_count=int(summ[0]),
                    entry_count=int(summ[1]),
                    exit_count=int(summ[2]),
                    flow_per_min=float(summ[3]),
                    avg_speed_kmh=float(summ[4]),
                    max_speed_kmh=float(summ[5]),
                    frame_width=int(self.config.ingest.width),
                    frame_height=int(self.config.ingest.height),
                )
            )

        for plugin in self.plugins:
            try:
                plugin.on_batch_results(batch_results)
            except Exception:
                logger.exception("Plugin %s failed on batch", plugin.name)
        t_end = time.perf_counter()

        # Stage 5: Update rolling metrics
        pack_ms = (t_pack1 - t_cycle0) * 1000.0
        trk_ms = (t_trk1 - t_trk0) * 1000.0
        plg_ms = (t_end - t_plg0) * 1000.0
        cycle_ms = (t_end - t_cycle0) * 1000.0

        with self._metrics_lock:
            self._frame_age_ms.extend((t_end - timestamps) * 1000.0)
            self._hist_pack.append(pack_ms)
            self._hist_pre.append(inf_res.preprocess_ms)
            self._hist_fwd.append(inf_res.forward_ms)
            self._hist_nms.append(inf_res.nms_ms)
            self._hist_trk.append(trk_ms)
            self._hist_plg.append(plg_ms)
            self._hist_cycle.append(cycle_ms)
            self._hist_bs.append(count)

            self._win_total_frames += count
            self._win_gpu_frames += gpu_count
            self._win_batches += 1
            self._lifetime_frames += count
            self._lifetime_dets += batch_det_total

            for b in range(count):
                slot = int(slots[b])
                self._stream_total_ids[slot] = self._stream_engine.total_ids_issued(slot)
                self._stream_frame_counts[slot] += 1
                self._stream_win_counts[slot] += 1
                if predict_flags is None or predict_flags[b] == 0:
                    self._stream_detected_frames[slot] += 1
                    self._stream_det_counts[slot] = int(full_offsets[b + 1] - full_offsets[b])
                self._stream_track_counts[slot] = int(out_offsets[b + 1] - out_offsets[b])
                self._stream_avg_speeds[slot] = float(summaries[b][4])
                self._stream_flow[slot] = float(summaries[b][3])

            elapsed = t_end - self._fps_win_start
            if elapsed >= 1.0:
                self._cached_total_fps = self._win_total_frames / elapsed
                self._cached_gpu_fps = self._win_gpu_frames / elapsed
                self._cached_batches_sec = self._win_batches / elapsed
                for idx in range(len(self._stream_win_counts)):
                    self._stream_fps[idx] = self._stream_win_counts[idx] / elapsed
                    self._stream_win_counts[idx] = 0
                self._win_total_frames = 0
                self._win_gpu_frames = 0
                self._win_batches = 0
                self._fps_win_start = t_end
                n_st = max(1, len(self._stream_ids))
                self._fps_history.append({
                    "t": round(time.time(), 1),
                    "total_fps": round(self._cached_total_fps, 1),
                    "per_stream_fps": round(self._cached_total_fps / n_st, 2),
                    "cycle_ms": round(float(np.mean(self._hist_cycle)), 2),
                })

    @staticmethod
    def draw_boxes_overlay(
        frame: np.ndarray,
        snapshot: Optional[dict[str, Any]],
        *,
        style: str = "3d",
    ) -> np.ndarray:
        """Render tight vehicle-fitting overlays (3D cuboid / HUD corners / rect) + class & speed."""
        vis = frame.copy()
        if not snapshot:
            return vis
        boxes = snapshot.get("boxes")
        if not boxes:
            return vis

        # Class-consistent high-contrast BGR palette (cleaner & more legible than random per-ID rainbow)
        class_palette = {
            "car": (166, 226, 52),        # #34e2a6 emerald-cyan
            "van": (248, 189, 56),        # #38bdf8 sky blue
            "bus": (247, 85, 168),        # #a855f7 vivid violet
            "truck": (11, 158, 245),      # #f59e0b warm amber
            "person": (133, 113, 251),    # #fb7185 coral rose
            "motorbike": (21, 204, 250),  # #facc15 yellow
            "motorcycle": (21, 204, 250),
            "bike": (191, 212, 45),       # #2dd4bf teal
            "bicycle": (191, 212, 45),
            "tricycle": (153, 72, 236),   # #ec4899 magenta
            "twowheeler": (21, 204, 250), # #facc15 yellow
        }
        fallback_palette = (
            (166, 226, 52),
            (248, 189, 56),
            (11, 158, 245),
            (247, 85, 168),
            (153, 72, 236),
            (133, 113, 251),
            (191, 212, 45),
            (21, 204, 250),
        )
        h, w = vis.shape[:2]
        src_w = int(snapshot.get("frame_width") or 0) or w
        src_h = int(snapshot.get("frame_height") or 0) or h
        sx = w / max(1, src_w)
        sy = h / max(1, src_h)
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = max(0.38, min(0.56, w / 2300.0 + 0.14))
        line_thick = 2 if w >= 900 else 1
        mode = (style or "3d").lower()

        # Pass 1: Collect translucent ground footprints / soft fills on a single overlay buffer (1 fast blend!)
        fill_layer = vis.copy()
        has_fill = False
        scaled_items: list[tuple[dict[str, Any], tuple[int, int, int], tuple[int, int, int, int], Optional[np.ndarray]]] = []

        for b in boxes:
            coords = b.get("bbox")
            if not coords or len(coords) < 4:
                continue
            x1 = max(0, min(w - 1, int(round(coords[0] * sx))))
            y1 = max(0, min(h - 1, int(round(coords[1] * sy))))
            x2 = max(0, min(w - 1, int(round(coords[2] * sx))))
            y2 = max(0, min(h - 1, int(round(coords[3] * sy))))
            tid = int(b.get("track_id", 0))
            cname = str(b.get("class_name", b.get("class_id", "")))
            color = class_palette.get(cname.lower(), fallback_palette[abs(tid) % len(fallback_palette)])

            cuboid_pts = None
            raw_cub = b.get("cuboid_2d")
            if mode == "3d" and raw_cub and len(raw_cub) == 8:
                pts = np.array(
                    [[int(round(pt[0] * sx)), int(round(pt[1] * sy))] for pt in raw_cub],
                    dtype=np.int32,
                )
                cuboid_pts = pts
                # Translucent tire-contact ground footprint + subtle front-bumper face highlight
                cv2.fillConvexPoly(fill_layer, pts[:4], color, cv2.LINE_AA)
                front_face = np.array([pts[0], pts[1], pts[5], pts[4]], dtype=np.int32)
                bright = tuple(min(255, int(c * 1.15 + 30)) for c in color)
                cv2.fillConvexPoly(fill_layer, front_face, bright, cv2.LINE_AA)
                has_fill = True
            elif mode in ("3d", "corners"):
                strip_h = max(4, min(14, (y2 - y1) // 5))
                cv2.rectangle(fill_layer, (x1, max(y1, y2 - strip_h)), (x2, y2), color, -1)
                has_fill = True

            scaled_items.append((b, color, (x1, y1, x2, y2), cuboid_pts))

        if has_fill:
            alpha = 0.22 if mode == "3d" else 0.08
            cv2.addWeighted(fill_layer, alpha, vis, 1.0 - alpha, 0.0, vis)

        # Pass 2: Crisp anti-aliased wireframes / corner brackets + compact pills
        for b, color, (x1, y1, x2, y2), pts in scaled_items:
            tid = int(b.get("track_id", 0))
            cname = str(b.get("class_name", b.get("class_id", "")))
            spd = float(b.get("speed", 0.0))

            if pts is not None:
                # 3D perspective fitted wireframe: ground quad, 4 pillars, roof quad, bold front edge
                cv2.polylines(vis, [pts[:4]], True, color, line_thick, cv2.LINE_AA)
                cv2.polylines(vis, [pts[4:]], True, color, line_thick, cv2.LINE_AA)
                for i in range(4):
                    cv2.line(vis, tuple(pts[i]), tuple(pts[i + 4]), color, line_thick, cv2.LINE_AA)
                front_col = tuple(min(255, int(c * 1.2 + 45)) for c in color)
                cv2.line(vis, tuple(pts[0]), tuple(pts[1]), front_col, line_thick + 1, cv2.LINE_AA)
                anchor_x = max(0, min(w - 1, int(np.min(pts[:, 0]))))
                anchor_y = max(0, min(h - 1, int(np.min(pts[:, 1]))))
            elif mode == "rect":
                cv2.rectangle(vis, (x1, y1), (x2, y2), color, line_thick)
                anchor_x, anchor_y = x1, y1
            else:
                # Sleek tight HUD corner brackets + ground contact anchor bar
                bw, bh = max(1, x2 - x1), max(1, y2 - y1)
                clen = max(5, min(16, int(min(bw, bh) * 0.24)))
                t_b = line_thick + 1 if w >= 900 else 2
                # Top-left, top-right, bottom-left, bottom-right brackets
                cv2.line(vis, (x1, y1), (x1 + clen, y1), color, t_b, cv2.LINE_AA)
                cv2.line(vis, (x1, y1), (x1, y1 + clen), color, t_b, cv2.LINE_AA)
                cv2.line(vis, (x2, y1), (x2 - clen, y1), color, t_b, cv2.LINE_AA)
                cv2.line(vis, (x2, y1), (x2, y1 + clen), color, t_b, cv2.LINE_AA)
                cv2.line(vis, (x1, y2), (x1 + clen, y2), color, t_b, cv2.LINE_AA)
                cv2.line(vis, (x1, y2), (x1, y2 - clen), color, t_b, cv2.LINE_AA)
                cv2.line(vis, (x2, y2), (x2 - clen, y2), color, t_b, cv2.LINE_AA)
                cv2.line(vis, (x2, y2), (x2, y2 - clen), color, t_b, cv2.LINE_AA)
                # Subtle ground contact line across bottom edge
                cv2.line(vis, (x1 + clen, y2), (x2 - clen, y2), color, 1, cv2.LINE_AA)
                anchor_x, anchor_y = x1, y1

            label = f"#{tid} {cname} {spd:.0f}km/h"
            (tw, th), baseline = cv2.getTextSize(label, font, font_scale, 1)
            pad = 3
            pill_h = th + baseline + pad * 2
            top_y = anchor_y - pill_h - 1 if anchor_y >= pill_h + 1 else min(h - pill_h, anchor_y)
            right_x = min(w - 1, anchor_x + tw + pad * 2)
            cv2.rectangle(vis, (anchor_x, max(0, top_y)), (right_x, max(0, top_y) + pill_h), (24, 16, 11), -1)
            cv2.putText(
                vis,
                label,
                (anchor_x + pad, max(0, top_y) + th + pad),
                font,
                font_scale,
                color,
                1,
                cv2.LINE_AA,
            )
        return vis

    def get_preview_jpeg_with_meta(
        self, stream_id: str, *, overlay: bool = False, style: str = "3d"
    ) -> Optional[tuple[bytes, int, float]]:
        """Return (jpeg_bytes, frame_id, frame_timestamp_ms) for the latest preview frame."""
        slot = self._stream_id_to_slot.get(stream_id)
        hub = self._hub
        if slot is None or hub is None:
            return None

        frame, fid, ts_s = hub.read_latest(slot)
        if frame is None or fid < 0:
            return None

        frame_id = int(fid)
        frame_ts_ms = round(float(ts_s) * 1000.0, 3)
        snapshot = self._traffic_plugin.get_stream_boxes(stream_id) if (overlay and self._traffic_plugin) else None
        norm_style = (style or "3d").lower()
        cache_key = (slot, bool(overlay), norm_style if overlay else "")
        cache_fid = frame_id if not overlay else (frame_id * 1000003 + int(snapshot.get("frame_id", -1) if snapshot else -1))

        now = time.perf_counter()
        min_interval = 1.0 / max(1, self.config.preview.max_fps)
        with self._preview_cache_lock:
            cached = self._preview_cache.get(cache_key)
            if cached is not None and (cached[0] == cache_fid or now - cached[1] < min_interval):
                return cached[2], cached[3], cached[4]

        encode_frame = self.draw_boxes_overlay(frame, snapshot, style=norm_style) if overlay else frame
        ok, buf = cv2.imencode(
            ".jpg", encode_frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(self.config.preview.jpeg_quality)]
        )
        if not ok:
            return None
        jpg = buf.tobytes()
        with self._preview_cache_lock:
            self._preview_cache[cache_key] = (cache_fid, now, jpg, frame_id, frame_ts_ms)
        return jpg, frame_id, frame_ts_ms

    def get_preview_jpeg(self, stream_id: str, *, overlay: bool = False, style: str = "3d") -> Optional[bytes]:
        res = self.get_preview_jpeg_with_meta(stream_id, overlay=overlay, style=style)
        return res[0] if res is not None else None

    def get_raw_frame(self, stream_id: str) -> tuple[Optional[np.ndarray], int, float]:
        """Return the latest raw BGR frame for pure-image consumers such as VLM analysis."""
        slot = self._stream_id_to_slot.get(stream_id)
        hub = self._hub
        if slot is None or hub is None:
            return None, -1, 0.0
        frame, fid, ts_s = hub.read_latest(slot)
        if frame is None or int(fid) < 0:
            return None, -1, 0.0
        return frame, int(fid), float(ts_s)

    def get_metrics(self) -> PipelineMetrics:
        with self._metrics_lock:
            avg = lambda dq: round(float(np.mean(dq)), 2) if dq else 0.0
            n_st = len(self._stream_ids)
            total_fps = round(self._cached_total_fps, 1)
            per_fps = round(self._cached_total_fps / n_st, 2) if n_st > 0 else 0.0
            vram_alloc = torch.cuda.memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
            vram_res = torch.cuda.memory_reserved() / (1024 ** 2) if torch.cuda.is_available() else 0.0
            return PipelineMetrics(
                running=self._running,
                backend=self._gpu_engine.backend_name if self._gpu_engine else self.config.inference.backend,
                model_name=self.config.inference.model_path,
                imgsz=self.config.inference.imgsz,
                precision=self._gpu_engine.precision if self._gpu_engine else self.config.inference.precision,
                cuda_graph_active=self._gpu_engine.cuda_graph_active if self._gpu_engine else False,
                detect_stride=self.config.inference.detect_stride,
                adaptive_stride=bool(self.config.inference.adaptive_stride),
                roi=list(self.config.inference.roi),
                use_native=self._engine_is_native,
                native_compiler=NATIVE_COMPILER,
                trt_available=TRT_AVAILABLE,
                trt_version=TRT_VERSION,
                modelopt_available=MODELOPT_AVAILABLE,
                num_streams=n_st,
                batch_size=self.config.inference.batch_size,
                total_fps=total_fps,
                per_stream_fps=per_fps,
                gpu_detect_fps=round(self._cached_gpu_fps, 1),
                batches_per_sec=round(self._cached_batches_sec, 1),
                avg_batch_fill=avg(self._hist_bs),
                pack_ms=avg(self._hist_pack),
                preprocess_ms=avg(self._hist_pre),
                forward_ms=avg(self._hist_fwd),
                nms_ms=avg(self._hist_nms),
                track_kinematics_ms=avg(self._hist_trk),
                plugin_ms=avg(self._hist_plg),
                cycle_ms=avg(self._hist_cycle),
                frame_age_p95_ms=round(float(np.percentile(self._frame_age_ms, 95)), 2) if self._frame_age_ms else 0.0,
                ingest_decoder=self._decoder_name,
                fused_preprocess_active=getattr(self._gpu_engine, "fused_preprocess_active", False),
                hybrid_cv_active=self._hybrid_verifier is not None,
                hybrid_soft_rescued=self._hybrid_verifier.stats.soft_rescued if self._hybrid_verifier else 0,
                hybrid_blob_rescued=self._hybrid_verifier.stats.blob_rescued if self._hybrid_verifier else 0,
                hybrid_horizon_filtered=self._hybrid_verifier.stats.horizon_filtered if self._hybrid_verifier else 0,
                hybrid_size_reclassified=self._hybrid_verifier.stats.size_reclassified if self._hybrid_verifier else 0,
                total_frames_processed=self._lifetime_frames,
                total_detections=self._lifetime_dets,
                gpu_name=self._gpu_name,
                gpu_vram_alloc_mb=round(vram_alloc, 1),
                gpu_vram_reserved_mb=round(vram_res, 1),
            )

    def get_streams_summary(self) -> list[dict[str, Any]]:
        sources = tuple(self._sim_pool.sources if self._sim_pool is not None else self._custom_sources)
        with self._metrics_lock:
            out = []
            for idx, cid in enumerate(self._stream_ids):
                source = sources[idx] if idx < len(sources) else None
                st = source.get_status() if source else None
                ids_issued = self._stream_total_ids[idx] if idx < len(self._stream_total_ids) else 0
                out.append({
                    "slot": idx,
                    "stream_id": cid,
                    "name": st.name if st else cid,
                    "state": st.state if st else "unknown",
                    "decoder": getattr(source, "decoder", None),
                    "source_fps": st.source_fps if st else 0.0,
                    "frames_published": st.frames_produced if st else 0,
                    "frames_rate_limited": st.frames_rate_limited if st else 0,
                    "frames_read": st.frames_read if st else 0,
                    "frames_processed": self._stream_frame_counts[idx] if idx < len(self._stream_frame_counts) else 0,
                    "frames_detected": self._stream_detected_frames[idx] if idx < len(self._stream_detected_frames) else 0,
                    "reconnects": st.reconnect_count if st else 0,
                    "infer_fps": round(self._stream_fps[idx], 1) if idx < len(self._stream_fps) else 0.0,
                    "detections": self._stream_det_counts[idx] if idx < len(self._stream_det_counts) else 0,
                    "tracks": self._stream_track_counts[idx] if idx < len(self._stream_track_counts) else 0,
                    "total_ids": ids_issued,
                    "avg_speed_kmh": round(self._stream_avg_speeds[idx], 1) if idx < len(self._stream_avg_speeds) else 0.0,
                    "flow_per_min": round(self._stream_flow[idx], 1) if idx < len(self._stream_flow) else 0.0,
                })
            return out

    def get_fps_history(self) -> list[dict[str, float]]:
        with self._metrics_lock:
            return list(self._fps_history)
