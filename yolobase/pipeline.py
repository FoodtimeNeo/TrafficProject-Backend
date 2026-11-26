"""Core zero-deadlock multi-stream YOLO pipeline orchestrator.

Key architectural guarantees (fixing every bottleneck found in SummerProject2026):
  1. Strict separation of Ingest -> NativeFrameHub -> GPU Inference -> C++ ByteTrack/Kinematics -> Plugins.
  2. ZERO coupling between batch collection and downstream post-processing (no inflight stall!).
  3. Pre-allocated Pinned Memory batch tensor filled directly by C++ NativeFrameHub (zero allocation).
  4. Single GIL-released C++ batch call handles ByteTrack + Kinematics for all 30 streams (< 1.5ms/batch),
     eliminating 60-thread Python GIL thrashing.
  5. On-demand JPEG preview encoding only for streams actively viewed in the browser.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Optional

import cv2
import numpy as np
import torch

from yolobase.config import AppConfig
from yolobase.inference import BaseInferenceEngine, TRT_AVAILABLE, TRT_VERSION, create_inference_engine
from yolobase.ingest import BaseFrameSource, OpenCVStreamSource, SyntheticTrafficPool
from yolobase.native import NATIVE_AVAILABLE, NATIVE_COMPILER, create_frame_hub, create_stream_engine
from yolobase.plugins import BasePlugin, StreamFrameResult, TrackedObject, TrafficAnalyticsPlugin

logger = logging.getLogger(__name__)


@dataclass
class PipelineMetrics:
    running: bool = False
    backend: str = ""
    model_name: str = ""
    imgsz: int = 640
    use_native: bool = True
    native_compiler: str = NATIVE_COMPILER
    trt_available: bool = TRT_AVAILABLE
    trt_version: str = TRT_VERSION
    num_streams: int = 0
    batch_size: int = 30
    total_fps: float = 0.0
    per_stream_fps: float = 0.0
    batches_per_sec: float = 0.0
    avg_batch_fill: float = 0.0
    pack_ms: float = 0.0
    preprocess_ms: float = 0.0
    forward_ms: float = 0.0
    nms_ms: float = 0.0
    track_kinematics_ms: float = 0.0
    plugin_ms: float = 0.0
    cycle_ms: float = 0.0
    total_frames_processed: int = 0
    total_detections: int = 0
    gpu_name: str = ""
    gpu_vram_alloc_mb: float = 0.0
    gpu_vram_reserved_mb: float = 0.0


class YoloPipeline:
    """Reusable, runtime-reconfigurable multi-stream YOLO processing engine."""

    def __init__(self, config: AppConfig, plugins: Optional[list[BasePlugin]] = None):
        self.config = config
        self.plugins: list[BasePlugin] = plugins if plugins is not None else [TrafficAnalyticsPlugin()]
        self._traffic_plugin: Optional[TrafficAnalyticsPlugin] = next(
            (p for p in self.plugins if isinstance(p, TrafficAnalyticsPlugin)), None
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
        self._pinned_batch: Optional[torch.Tensor] = None

        self._sim_pool: Optional[SyntheticTrafficPool] = None
        self._custom_sources: list[BaseFrameSource] = []
        self._stream_ids: list[str] = []
        self._stream_id_to_slot: dict[str, int] = {}

        # Per-stream rolling FPS and telemetry
        self._metrics_lock = threading.Lock()
        self._stream_frame_counts: list[int] = []
        self._stream_fps: list[float] = []
        self._stream_win_counts: list[int] = []
        self._stream_det_counts: list[int] = []
        self._stream_track_counts: list[int] = []
        self._stream_avg_speeds: list[float] = []
        self._stream_flow: list[float] = []
        self._fps_win_start = time.perf_counter()

        # Rolling stage timings (last 30 batches)
        self._hist_pack = deque(maxlen=30)
        self._hist_pre = deque(maxlen=30)
        self._hist_fwd = deque(maxlen=30)
        self._hist_nms = deque(maxlen=30)
        self._hist_trk = deque(maxlen=30)
        self._hist_plg = deque(maxlen=30)
        self._hist_cycle = deque(maxlen=30)
        self._hist_bs = deque(maxlen=30)
        self._win_total_frames = 0
        self._win_batches = 0
        self._lifetime_frames = 0
        self._lifetime_dets = 0
        self._cached_total_fps = 0.0
        self._cached_batches_sec = 0.0
        self._fps_history: deque[dict[str, float]] = deque(maxlen=60)

        # Latest encoded preview cache per slot (on-demand!)
        self._preview_cache_lock = threading.Lock()
        self._preview_cache: dict[int, tuple[int, float, bytes]] = {}

        self._gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    @property
    def traffic_plugin(self) -> Optional[TrafficAnalyticsPlugin]:
        return self._traffic_plugin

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
            bs = max(1, min(cfg.inference.batch_size, n_streams))

            # 1. Native (MSVC C++20) or Python fallback FrameHub & StreamEngine
            self._hub, self._hub_is_native = create_frame_hub(
                n_streams, h, w, 3, use_native=cfg.native.enabled
            )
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
            )

            # 2. Pre-allocated Pinned Memory batch tensor (zero per-batch allocation!)
            use_pin = torch.cuda.is_available()
            self._pinned_batch = torch.empty((bs, h, w, 3), dtype=torch.uint8, pin_memory=use_pin)

            # 3. GPU Inference Engine
            model_path = str(cfg.resolve_path(cfg.inference.model_path))
            cache_dir = str(cfg.resolve_path(cfg.inference.engine_cache_dir))
            self._gpu_engine = create_inference_engine(
                cfg.inference.backend,
                model_path,
                cache_dir=cache_dir,
                imgsz=cfg.inference.imgsz,
                half=cfg.inference.half,
                conf_threshold=cfg.inference.conf_threshold,
                iou_threshold=cfg.inference.iou_threshold,
                max_det=cfg.inference.max_det,
                max_batch=bs,
                frame_h=h,
                frame_w=w,
                class_filter=cfg.inference.class_filter,
            )
            self._gpu_engine.warmup(batch_size=bs)

            # 4. Initialize ingest sources
            self._init_sources(n_streams, w, h, cfg.ingest.fps)

            # Reset counters
            with self._metrics_lock:
                self._stream_frame_counts = [0] * n_streams
                self._stream_fps = [0.0] * n_streams
                self._stream_win_counts = [0] * n_streams
                self._stream_det_counts = [0] * n_streams
                self._stream_track_counts = [0] * n_streams
                self._stream_avg_speeds = [0.0] * n_streams
                self._stream_flow = [0.0] * n_streams
                self._fps_win_start = time.perf_counter()
                self._win_total_frames = 0
                self._win_batches = 0
                self._lifetime_frames = 0
                self._lifetime_dets = 0
                self._cached_total_fps = 0.0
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

            # Start sources last so inference loop is already listening
            if self._sim_pool is not None:
                self._sim_pool.start(self._on_frame)
            for src in self._custom_sources:
                src.start(self._on_frame)

            logger.info(
                "YoloPipeline started: streams=%d, batch=%d, backend=%s, model=%s, imgsz=%d, native=%s(%s)",
                n_streams, bs, cfg.inference.backend, model_path, cfg.inference.imgsz,
                self._engine_is_native, NATIVE_COMPILER,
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
                src.stop()
            self._custom_sources.clear()

            if self._infer_thread is not None:
                self._infer_thread.join(timeout=8.0)
                self._infer_thread = None

            for plugin in self.plugins:
                try:
                    plugin.on_stop()
                except Exception:
                    logger.exception("Plugin %s on_stop failed", plugin.name)

            if self._gpu_engine is not None:
                self._gpu_engine.close()
                self._gpu_engine = None
            self._pinned_batch = None
            logger.info("YoloPipeline stopped")

    def reconfigure(self, updates: dict[str, Any]) -> dict[str, Any]:
        """Hot-reconfigure inference backend, model, imgsz, stream count, or native toggle."""
        with self._lifecycle_lock:
            was_running = self._running
            if was_running:
                self.stop()

            inf = self.config.inference
            ing = self.config.ingest
            nat = self.config.native

            if "backend" in updates and updates["backend"]:
                inf.backend = str(updates["backend"])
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
                ing.num_streams = max(1, min(60, int(updates["num_streams"])))
            if "source_fps" in updates and updates["source_fps"]:
                ing.fps = max(1, min(60, int(updates["source_fps"])))
            if "use_native" in updates and updates["use_native"] is not None:
                nat.enabled = bool(updates["use_native"])

            # Keep batch_size sane relative to num_streams
            if inf.batch_size > ing.num_streams:
                inf.batch_size = ing.num_streams

            if was_running:
                self.start()
            return self.get_metrics().__dict__

    def _init_sources(self, n_streams: int, w: int, h: int, fps: int) -> None:
        self._sim_pool = None
        self._custom_sources = []
        self._stream_ids = []
        self._stream_id_to_slot = {}

        mode = self.config.ingest.mode
        if mode in ("rtsp", "video_file") and self.config.ingest.streams:
            is_file = mode == "video_file"
            for idx, spec in enumerate(self.config.ingest.streams[:n_streams]):
                src = OpenCVStreamSource(
                    slot_idx=idx,
                    stream_id=spec.id,
                    name=spec.name or spec.id,
                    url=spec.url,
                    width=w,
                    height=h,
                    target_fps=fps,
                    is_file=is_file,
                )
                self._custom_sources.append(src)
                self._stream_ids.append(spec.id)
                self._stream_id_to_slot[spec.id] = idx
        else:
            self._sim_pool = SyntheticTrafficPool(
                num_streams=n_streams,
                width=w,
                height=h,
                target_fps=fps,
                vehicles_per_stream=5,
                render_workers=min(4, n_streams),
            )
            for src in self._sim_pool.sources:
                self._stream_ids.append(src.stream_id)
                self._stream_id_to_slot[src.stream_id] = src.slot_idx

    def _on_frame(self, slot_idx: int, frame: np.ndarray, frame_id: int, timestamp_s: float) -> None:
        hub = self._hub
        if hub is None or not self._running:
            return
        hub.push_frame(slot_idx, frame, frame_id, timestamp_s)
        self._frame_signal.set()

    def _inference_loop(self) -> None:
        cfg = self.config
        max_batch = int(self._pinned_batch.shape[0])
        collect_s = max(0.0, cfg.inference.batch_collect_ms / 1000.0)
        batch_np = self._pinned_batch.numpy()
        class_names = self._gpu_engine.class_names

        while self._running:
            # Wait briefly until at least 1 stream has a new frame
            if self._hub.ready_count() == 0:
                self._frame_signal.wait(timeout=0.005)
                self._frame_signal.clear()
                if not self._running:
                    break
                if self._hub.ready_count() == 0:
                    continue

            # Short bounded collect window (never waits on downstream post-processing!)
            if collect_s > 0.0 and self._hub.ready_count() < max_batch:
                deadline = time.perf_counter() + collect_s
                while self._running and self._hub.ready_count() < max_batch:
                    rem = deadline - time.perf_counter()
                    if rem <= 0.0:
                        break
                    self._stop_event.wait(min(rem, 0.001))

            if not self._running:
                break

            t_cycle0 = time.perf_counter()

            # Stage 1: C++ pack_batch directly into Pinned Memory (releases GIL!)
            count, slots, fids, timestamps = self._hub.pack_batch(batch_np, max_batch, True)
            if count == 0:
                continue
            t_pack1 = time.perf_counter()

            # Stage 2: GPU Inference (H2D + GPU LetterBox + Forward + GPU NMS)
            try:
                inf_res = self._gpu_engine.infer_batch(self._pinned_batch, count)
            except Exception:
                logger.exception("GPU batch inference failed")
                continue

            # Stage 3: C++20 ByteTrack + Kinematics for the whole batch in ONE GIL release!
            t_trk0 = time.perf_counter()
            out_offsets, items_f32, items_i32, summaries = self._stream_engine.process_batch(
                slots, timestamps, inf_res.det_offsets, inf_res.flat_dets
            )
            t_trk1 = time.perf_counter()

            # Stage 4: Build standardized StreamFrameResult & notify plugins
            t_plg0 = time.perf_counter()
            wall_ms = int(time.time() * 1000)
            batch_results: list[StreamFrameResult] = []
            batch_det_total = int(len(inf_res.flat_dets))

            for b in range(count):
                slot = int(slots[b])
                cid = self._stream_ids[slot]
                s_i, e_i = int(out_offsets[b]), int(out_offsets[b + 1])
                objs: list[TrackedObject] = []
                for k in range(s_i, e_i):
                    f_row = items_f32[k]
                    i_row = items_i32[k]
                    cls_id = int(i_row[1])
                    objs.append(
                        TrackedObject(
                            track_id=int(i_row[0]),
                            class_id=cls_id,
                            class_name=class_names.get(cls_id, str(cls_id)),
                            bbox=[float(f_row[0]), float(f_row[1]), float(f_row[2]), float(f_row[3])],
                            confidence=float(f_row[4]),
                            speed_kmh=float(f_row[5]),
                            velocity_mps=float(f_row[6]),
                            acceleration_mps2=float(f_row[7]),
                            section_id=int(i_row[2]),
                            preceding_id=int(i_row[3]),
                            space_headway_m=float(f_row[8]),
                        )
                    )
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
                self._hist_pack.append(pack_ms)
                self._hist_pre.append(inf_res.preprocess_ms)
                self._hist_fwd.append(inf_res.forward_ms)
                self._hist_nms.append(inf_res.nms_ms)
                self._hist_trk.append(trk_ms)
                self._hist_plg.append(plg_ms)
                self._hist_cycle.append(cycle_ms)
                self._hist_bs.append(count)

                self._win_total_frames += count
                self._win_batches += 1
                self._lifetime_frames += count
                self._lifetime_dets += batch_det_total

                for b in range(count):
                    slot = int(slots[b])
                    self._stream_frame_counts[slot] += 1
                    self._stream_win_counts[slot] += 1
                    self._stream_det_counts[slot] = int(inf_res.det_offsets[b + 1] - inf_res.det_offsets[b])
                    self._stream_track_counts[slot] = int(out_offsets[b + 1] - out_offsets[b])
                    self._stream_avg_speeds[slot] = float(summaries[b][4])
                    self._stream_flow[slot] = float(summaries[b][3])

                elapsed = t_end - self._fps_win_start
                if elapsed >= 1.0:
                    self._cached_total_fps = self._win_total_frames / elapsed
                    self._cached_batches_sec = self._win_batches / elapsed
                    for idx in range(len(self._stream_win_counts)):
                        self._stream_fps[idx] = self._stream_win_counts[idx] / elapsed
                        self._stream_win_counts[idx] = 0
                    self._win_total_frames = 0
                    self._win_batches = 0
                    self._fps_win_start = t_end
                    n_st = max(1, len(self._stream_ids))
                    self._fps_history.append({
                        "t": round(time.time(), 1),
                        "total_fps": round(self._cached_total_fps, 1),
                        "per_stream_fps": round(self._cached_total_fps / n_st, 2),
                        "cycle_ms": round(float(np.mean(self._hist_cycle)), 2),
                    })

    def get_preview_jpeg(self, stream_id: str) -> Optional[bytes]:
        """On-demand JPEG encoding for a single viewed camera (zero cost when unviewed)."""
        slot = self._stream_id_to_slot.get(stream_id)
        if slot is None or self._hub is None:
            return None

        frame, fid, _ts = self._hub.read_latest(slot)
        if frame is None or fid < 0:
            return None

        now = time.perf_counter()
        min_interval = 1.0 / max(1, self.config.preview.max_fps)
        with self._preview_cache_lock:
            cached = self._preview_cache.get(slot)
            if cached is not None and (cached[0] == fid or now - cached[1] < min_interval):
                return cached[2]

        ok, buf = cv2.imencode(
            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(self.config.preview.jpeg_quality)]
        )
        if not ok:
            return None
        jpg = buf.tobytes()
        with self._preview_cache_lock:
            self._preview_cache[slot] = (int(fid), now, jpg)
        return jpg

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
                backend=self.config.inference.backend,
                model_name=self.config.inference.model_path,
                imgsz=self.config.inference.imgsz,
                use_native=self._engine_is_native,
                native_compiler=NATIVE_COMPILER,
                trt_available=TRT_AVAILABLE,
                trt_version=TRT_VERSION,
                num_streams=n_st,
                batch_size=self.config.inference.batch_size,
                total_fps=total_fps,
                per_stream_fps=per_fps,
                batches_per_sec=round(self._cached_batches_sec, 1),
                avg_batch_fill=avg(self._hist_bs),
                pack_ms=avg(self._hist_pack),
                preprocess_ms=avg(self._hist_pre),
                forward_ms=avg(self._hist_fwd),
                nms_ms=avg(self._hist_nms),
                track_kinematics_ms=avg(self._hist_trk),
                plugin_ms=avg(self._hist_plg),
                cycle_ms=avg(self._hist_cycle),
                total_frames_processed=self._lifetime_frames,
                total_detections=self._lifetime_dets,
                gpu_name=self._gpu_name,
                gpu_vram_alloc_mb=round(vram_alloc, 1),
                gpu_vram_reserved_mb=round(vram_res, 1),
            )

    def get_streams_summary(self) -> list[dict[str, Any]]:
        sources = self._sim_pool.sources if self._sim_pool is not None else self._custom_sources
        with self._metrics_lock:
            out = []
            for idx, cid in enumerate(self._stream_ids):
                st = sources[idx].get_status() if idx < len(sources) else None
                ids_issued = self._stream_engine.total_ids_issued(idx) if self._stream_engine is not None else 0
                out.append({
                    "slot": idx,
                    "stream_id": cid,
                    "name": st.name if st else cid,
                    "state": st.state if st else "unknown",
                    "source_fps": st.source_fps if st else 0.0,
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
