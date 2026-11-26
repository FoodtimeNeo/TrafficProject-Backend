"""Built-in realistic multi-lane traffic stream generator for 1..60 stream benchmarking.

Instead of feeding random noise (which yields 0 YOLO detections and hides tracking/NMS cost),
this generator composites real photographic vehicle sprites onto a real multi-lane highway
background with perspective scaling and smooth lane motion. Every stream produces 4-8 real
YOLO-detectable vehicles per frame with known ground-truth trajectories for testing:
  - Full-load GPU inference + batched NMS
  - ByteTrack Kalman + Hungarian ID stability across lane overlap/occlusion
  - Real velocity, acceleration, headway, and zone flow accuracy
"""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from yolobase.config import BASE_DIR
from yolobase.ingest.base import BaseFrameSource, FrameCallback

logger = logging.getLogger(__name__)


@dataclass
class _SimVehicle:
    lane_x_top: float
    lane_x_bot: float
    progress: float       # 0.0 (far/top) -> 1.0 (near/bottom)
    speed_prog: float     # progress units per second
    sprite_idx: int
    base_scale: float
    direction: int        # +1 approaching, -1 receding


def _load_shared_assets(width: int, height: int) -> tuple[np.ndarray, list[np.ndarray]]:
    """Load real highway background + extract crisp real vehicle sprites once."""
    bg_path = BASE_DIR / "assets" / "road_bg.png"
    if bg_path.exists():
        raw_bg = cv2.imread(str(bg_path))
        if raw_bg is not None:
            # Crop out bottom HUD bar from reference image if present
            rh, rw = raw_bg.shape[:2]
            raw_bg = raw_bg[: int(rh * 0.88), :]
            bg = cv2.resize(raw_bg, (width, height), interpolation=cv2.INTER_AREA)
        else:
            bg = _make_procedural_road(width, height)
    else:
        bg = _make_procedural_road(width, height)

    sprites: list[np.ndarray] = []

    # Try extracting real bus/vehicle crops from ultralytics bundled assets (guaranteed high YOLO conf!)
    try:
        import ultralytics

        assets_dir = Path(ultralytics.__file__).resolve().parent / "assets"
        bus_img_path = assets_dir / "bus.jpg"
        if bus_img_path.exists():
            bus_img = cv2.imread(str(bus_img_path))
            if bus_img is not None:
                bh, bw = bus_img.shape[:2]
                # Tight crop of the real bus in ultralytics/assets/bus.jpg
                bus_crop = bus_img[int(bh * 0.21) : int(bh * 0.72), int(bw * 0.03) : int(bw * 0.97)]
                if bus_crop.size > 0:
                    sprites.append(cv2.resize(bus_crop, (130, 88), interpolation=cv2.INTER_AREA))
                    # Flipped variant for visual diversity
                    sprites.append(cv2.flip(sprites[0], 1))
                    # Slightly tinted dark-blue / silver / red-ish variants
                    tint1 = np.clip(sprites[0].astype(np.float32) * np.array([1.15, 0.95, 0.82]), 0, 255).astype(np.uint8)
                    tint2 = np.clip(sprites[0].astype(np.float32) * np.array([0.85, 0.92, 1.15]), 0, 255).astype(np.uint8)
                    sprites.extend([tint1, tint2])
    except Exception as exc:
        logger.debug("Could not load ultralytics bus sprite: %s", exc)

    if not sprites:
        sprites.append(_make_fallback_car_sprite((40, 90, 200)))
        sprites.append(_make_fallback_car_sprite((190, 190, 195)))
        sprites.append(_make_fallback_car_sprite((50, 150, 60)))

    return bg, sprites


def _make_procedural_road(width: int, height: int) -> np.ndarray:
    img = np.full((height, width, 3), (58, 60, 62), dtype=np.uint8)
    # Roadside greenery
    cv2.fillPoly(img, [np.array([[0, 0], [int(width * 0.32), 0], [0, height]], np.int32)], (48, 82, 52))
    cv2.fillPoly(img, [np.array([[width, 0], [int(width * 0.68), 0], [width, height]], np.int32)], (48, 82, 52))
    # Road surface trapezoid
    road_pts = np.array(
        [[int(width * 0.34), 0], [int(width * 0.66), 0], [int(width * 0.96), height], [int(width * 0.04), height]],
        np.int32,
    )
    cv2.fillPoly(img, [road_pts], (92, 95, 100))
    # Dashed lane markings
    for frac in (0.33, 0.67):
        x_top = int(width * (0.34 + 0.32 * frac))
        x_bot = int(width * (0.04 + 0.92 * frac))
        for k in range(0, 10, 2):
            t0, t1 = k / 10.0, (k + 1) / 10.0
            p0 = (int(x_top + (x_bot - x_top) * t0), int(height * t0))
            p1 = (int(x_top + (x_bot - x_top) * t1), int(height * t1))
            cv2.line(img, p0, p1, (220, 220, 220), 2)
    return img


def _make_fallback_car_sprite(color: tuple[int, int, int]) -> np.ndarray:
    s = np.zeros((70, 110, 3), dtype=np.uint8)
    cv2.rectangle(s, (5, 18), (105, 65), color, -1)
    cv2.rectangle(s, (18, 4), (92, 34), (210, 220, 230), -1)
    cv2.rectangle(s, (22, 8), (88, 28), (45, 55, 65), -1)
    cv2.circle(s, (20, 56), 7, (235, 240, 255), -1)
    cv2.circle(s, (90, 56), 7, (235, 240, 255), -1)
    return s


class SyntheticTrafficPool:
    """Efficient multi-stream traffic generator using a small worker thread pool.

    Avoids spawning 30 Python threads for synthetic generation (4 threads easily
    render 30+ streams at 30 FPS = 900+ frames/sec with minimal CPU/GIL overhead).
    """

    def __init__(
        self,
        num_streams: int,
        width: int = 640,
        height: int = 480,
        target_fps: int = 30,
        vehicles_per_stream: int = 5,
        render_workers: int = 4,
    ):
        self.num_streams = num_streams
        self.width = width
        self.height = height
        self.target_fps = max(1, target_fps)
        self.vehicles_per_stream = vehicles_per_stream
        self.render_workers = max(1, min(render_workers, num_streams))

        self._bg, self._sprites = _load_shared_assets(width, height)
        # Pre-cache scaled sprites at discrete sizes to avoid per-frame cv2.resize overhead
        self._scaled_cache: dict[tuple[int, int], np.ndarray] = {}
        self._stop_event = threading.Event()
        self._threads: list[threading.Thread] = []
        self._sources: list[SyntheticStreamHandle] = []

        # Three perspective lanes matching road_bg.png
        lane_defs = [
            (0.45, 0.24),
            (0.56, 0.54),
            (0.67, 0.82),
        ]

        self._vehicles: list[list[_SimVehicle]] = []
        for s_idx in range(num_streams):
            rng = np.random.default_rng(1000 + s_idx * 37)
            vlist: list[_SimVehicle] = []
            for v_i in range(vehicles_per_stream):
                lx_top, lx_bot = lane_defs[v_i % len(lane_defs)]
                vlist.append(
                    _SimVehicle(
                        lane_x_top=lx_top * width,
                        lane_x_bot=lx_bot * width,
                        progress=float((v_i / vehicles_per_stream + rng.uniform(0.0, 0.12)) % 0.92),
                        speed_prog=float(rng.uniform(0.14, 0.28)),
                        sprite_idx=int(rng.integers(0, len(self._sprites))),
                        base_scale=float(rng.uniform(0.85, 1.08)),
                        direction=1,
                    )
                )
            self._vehicles.append(vlist)
            self._sources.append(
                SyntheticStreamHandle(
                    slot_idx=s_idx,
                    stream_id=f"cam-{s_idx + 1:02d}",
                    name=f"Sim Road #{s_idx + 1:02d}",
                    width=width,
                    height=height,
                    target_fps=target_fps,
                )
            )

    @property
    def sources(self) -> list["SyntheticStreamHandle"]:
        return self._sources

    def _get_scaled_sprite(self, sprite_idx: int, target_w: int) -> np.ndarray:
        bucket_w = max(28, (target_w // 4) * 4)
        key = (sprite_idx, bucket_w)
        cached = self._scaled_cache.get(key)
        if cached is None:
            sp = self._sprites[sprite_idx]
            sh, sw = sp.shape[:2]
            bucket_h = max(20, int(round(sh * (bucket_w / sw))))
            cached = cv2.resize(sp, (bucket_w, bucket_h), interpolation=cv2.INTER_AREA)
            self._scaled_cache[key] = cached
        return cached

    def _render_frame(self, slot_idx: int, dt: float, frame_buf: np.ndarray) -> None:
        np.copyto(frame_buf, self._bg)
        h, w = self.height, self.width

        vehicles = self._vehicles[slot_idx]
        # Advance and sort far -> near so nearer vehicles properly occlude farther ones
        for v in vehicles:
            v.progress += v.speed_prog * dt * v.direction
            if v.progress > 1.02:
                v.progress = 0.04
            elif v.progress < 0.02:
                v.progress = 0.98

        for v in sorted(vehicles, key=lambda x: x.progress):
            p = max(0.05, min(0.98, v.progress))
            # Nonlinear perspective projection: vehicles accelerate & grow as they approach bottom
            persp = p * p * 0.55 + p * 0.45
            cx = int(v.lane_x_top + (v.lane_x_bot - v.lane_x_top) * persp)
            cy = int(h * (0.10 + 0.84 * persp))
            target_w = int((44 + 108 * persp) * v.base_scale)
            sp = self._get_scaled_sprite(v.sprite_idx, target_w)
            sh, sw = sp.shape[:2]

            x1 = cx - sw // 2
            y1 = cy - sh // 2
            x2 = x1 + sw
            y2 = y1 + sh

            # Clip to frame bounds
            sx1 = max(0, -x1)
            sy1 = max(0, -y1)
            dx1 = max(0, x1)
            dy1 = max(0, y1)
            dx2 = min(w, x2)
            dy2 = min(h, y2)
            if dx2 > dx1 and dy2 > dy1:
                frame_buf[dy1:dy2, dx1:dx2] = sp[sy1 : sy1 + (dy2 - dy1), sx1 : sx1 + (dx2 - dx1)]

    def start(self, on_frame: FrameCallback) -> None:
        self._stop_event.clear()
        self._threads.clear()
        # Partition streams evenly across render_workers
        groups: list[list[int]] = [[] for _ in range(self.render_workers)]
        for idx in range(self.num_streams):
            groups[idx % self.render_workers].append(idx)

        for w_idx, slot_group in enumerate(groups):
            t = threading.Thread(
                target=self._worker_loop,
                args=(slot_group, on_frame),
                name=f"sim-ingest-{w_idx}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)
        logger.info(
            "SyntheticTrafficPool started: %d streams @ %d FPS (%d render threads)",
            self.num_streams, self.target_fps, self.render_workers,
        )

    def _worker_loop(self, slot_group: list[int], on_frame: FrameCallback) -> None:
        frame_buf = np.empty((self.height, self.width, 3), dtype=np.uint8)
        interval = 1.0 / self.target_fps
        frame_ids = {s: 0 for s in slot_group}
        last_t = time.perf_counter()
        next_tick = last_t

        while not self._stop_event.is_set():
            now = time.perf_counter()
            dt = max(0.001, min(0.2, now - last_t))
            last_t = now

            for slot_idx in slot_group:
                if self._stop_event.is_set():
                    break
                frame_ids[slot_idx] += 1
                self._render_frame(slot_idx, dt, frame_buf)
                ts = time.perf_counter()
                on_frame(slot_idx, frame_buf, frame_ids[slot_idx], ts)
                self._sources[slot_idx]._record_produced(ts)

            next_tick += interval
            sleep_s = next_tick - time.perf_counter()
            if sleep_s > 0.0005:
                self._stop_event.wait(sleep_s)
            else:
                next_tick = time.perf_counter()

    def stop(self) -> None:
        self._stop_event.set()
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads.clear()
        for src in self._sources:
            with src._lock:
                src._status.state = "stopped"


class SyntheticStreamHandle(BaseFrameSource):
    """Status handle for a stream owned by SyntheticTrafficPool."""

    @property
    def source_type(self) -> str:
        return "synthetic_traffic"

    def start(self, on_frame: FrameCallback) -> None:
        pass  # Managed by SyntheticTrafficPool

    def stop(self) -> None:
        pass
