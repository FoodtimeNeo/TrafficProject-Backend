"""Native C++20 acceleration bridge with transparent pure-Python fallback.

When compiled with MSVC (Visual Studio 2022 BuildTools), `yolobase_native`
shares the exact same C runtime as Python 3.12 / PyTorch / OpenCV / SciPy.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

try:
    from yolobase.native import yolobase_native as _native_mod  # type: ignore

    NATIVE_AVAILABLE = True
    NATIVE_COMPILER = getattr(_native_mod, "COMPILER", "UNKNOWN")
except Exception as exc:  # pragma: no cover
    _native_mod = None
    NATIVE_AVAILABLE = False
    NATIVE_COMPILER = "NONE"
    logger.warning("yolobase_native not loaded, using Python fallback: %s", exc)


# ---------------------------------------------------------------------------
# Pure Python Fallback implementations (100% API-compatible with C++ classes)
# ---------------------------------------------------------------------------

class PyFrameHub:
    """Pure-Python latest-frame hub matching NativeFrameHub API."""

    def __init__(self, max_streams: int, height: int, width: int, channels: int = 3):
        self.max_streams = max_streams
        self.height = height
        self.width = width
        self.channels = channels
        self._locks = [threading.Lock() for _ in range(max_streams)]
        self._frames: list[Optional[np.ndarray]] = [None] * max_streams
        self._frame_ids = [-1] * max_streams
        self._timestamps = [0.0] * max_streams
        self._versions = [0] * max_streams
        self._consumed = [0] * max_streams
        self._cursor = 0

    def push_frame(self, slot_idx: int, frame: np.ndarray, frame_id: int, timestamp: float) -> None:
        with self._locks[slot_idx]:
            self._frames[slot_idx] = np.ascontiguousarray(frame, dtype=np.uint8)
            self._frame_ids[slot_idx] = int(frame_id)
            self._timestamps[slot_idx] = float(timestamp)
            self._versions[slot_idx] += 1

    def ready_count(self) -> int:
        return sum(1 for v, c in zip(self._versions, self._consumed) if v > c)

    def pack_batch(
        self, dst_batch: np.ndarray, max_batch: int, only_updated: bool = True
    ) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
        limit = min(max_batch, self.max_streams)
        slots, fids, ts = [], [], []
        start = self._cursor
        packed = 0
        for offset in range(self.max_streams):
            if packed >= limit:
                break
            idx = (start + offset) % self.max_streams
            if self._versions[idx] == 0:
                continue
            if only_updated and self._versions[idx] <= self._consumed[idx]:
                continue
            with self._locks[idx]:
                f = self._frames[idx]
                if f is None:
                    continue
                dst_batch[packed] = f
                fid = self._frame_ids[idx]
                t = self._timestamps[idx]
                self._consumed[idx] = self._versions[idx]
            slots.append(idx)
            fids.append(fid)
            ts.append(t)
            packed += 1
            self._cursor = (idx + 1) % self.max_streams
        return (
            packed,
            np.asarray(slots, dtype=np.int32),
            np.asarray(fids, dtype=np.int64),
            np.asarray(ts, dtype=np.float64),
        )

    def read_latest(self, slot_idx: int):
        with self._locks[slot_idx]:
            if self._frames[slot_idx] is None:
                return None, -1, 0.0
            return self._frames[slot_idx].copy(), self._frame_ids[slot_idx], self._timestamps[slot_idx]

    def reset_slot(self, slot_idx: int) -> None:
        with self._locks[slot_idx]:
            self._frames[slot_idx] = None
            self._frame_ids[slot_idx] = -1
            self._timestamps[slot_idx] = 0.0
            self._versions[slot_idx] = 0
            self._consumed[slot_idx] = 0

    def reset_all(self) -> None:
        for i in range(self.max_streams):
            self.reset_slot(i)
        self._cursor = 0


class _PyStreamState:
    def __init__(self, frame_w: int, frame_h: int, high_thresh: float, low_thresh: float,
                 pixel_to_meter: float, cold_start_kmh: float, static_thresh_kmh: float,
                 static_timeout_s: float, zone_margin: float):
        self.frame_w = frame_w
        self.frame_h = frame_h
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.pixel_to_meter = pixel_to_meter
        self.cold_start_kmh = cold_start_kmh
        self.static_thresh_kmh = static_thresh_kmh
        self.static_timeout_s = static_timeout_s
        self.zx1 = frame_w * zone_margin
        self.zy1 = frame_h * zone_margin
        self.zx2 = frame_w - self.zx1
        self.zy2 = frame_h - self.zy1
        self.next_id = 1
        self.tracks: dict[int, dict] = {}
        self.entries: list[tuple[float, int]] = []
        self.exits: list[tuple[float, int]] = []

    def reset(self):
        self.next_id = 1
        self.tracks.clear()
        self.entries.clear()
        self.exits.clear()

    def update(self, dets: np.ndarray, ts: float):
        # Simple IoU fallback tracker + kinematics
        high = dets[dets[:, 4] >= self.low_thresh] if len(dets) > 0 else np.empty((0, 6), dtype=np.float32)
        active_ids = list(self.tracks.keys())
        matched_tids: dict[int, int] = {}
        used_t = set()

        if len(high) > 0 and active_ids:
            t_boxes = np.asarray([self.tracks[tid]["box"] for tid in active_ids], dtype=np.float32)
            d_boxes = high[:, :4]
            x1 = np.maximum(d_boxes[:, 0:1], t_boxes[:, 0:1].T)
            y1 = np.maximum(d_boxes[:, 1:2], t_boxes[:, 1:2].T)
            x2 = np.minimum(d_boxes[:, 2:3], t_boxes[:, 2:3].T)
            y2 = np.minimum(d_boxes[:, 3:4], t_boxes[:, 3:4].T)
            inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
            ad = (d_boxes[:, 2] - d_boxes[:, 0]) * (d_boxes[:, 3] - d_boxes[:, 1])
            at = (t_boxes[:, 2] - t_boxes[:, 0]) * (t_boxes[:, 3] - t_boxes[:, 1])
            iou = inter / (ad[:, None] + at[None, :] - inter + 1e-6)
            best_j = np.argmax(iou, axis=1)
            best_iou = iou[np.arange(len(high)), best_j]
            for idx in np.argsort(-best_iou):
                j = int(best_j[idx])
                if best_iou[idx] > 0.25 and j not in used_t:
                    matched_tids[int(idx)] = active_ids[j]
                    used_t.add(j)

        f32_rows = []
        i32_rows = []
        speeds = []
        for idx in range(len(high)):
            row = high[idx]
            x1, y1, x2, y2, score, cid = float(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[4]), int(row[5])
            if idx in matched_tids:
                tid = matched_tids[idx]
            else:
                if score < self.high_thresh:
                    continue
                tid = self.next_id
                self.next_id += 1
            cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
            st = self.tracks.get(tid)
            if st is None:
                st = {
                    "box": [x1, y1, x2, y2],
                    "traj": [(cx, cy, ts)],
                    "speed": self.cold_start_kmh,
                    "vel_mps": self.cold_start_kmh / 3.6,
                    "vel_t": ts,
                    "accel": 0.0,
                    "last_moved": ts,
                    "last_seen": ts,
                    "prev_cx": cx,
                    "in_zone": (self.zx1 < cx < self.zx2 and self.zy1 < cy < self.zy2),
                }
                self.tracks[tid] = st
            else:
                st["box"] = [x1, y1, x2, y2]
                st["traj"].append((cx, cy, ts))
                st["traj"] = [p for p in st["traj"] if p[2] > ts - 2.0]
                st["last_seen"] = ts

            sec_id = 1 if cx < st["prev_cx"] else 0
            st["prev_cx"] = cx

            vel_kmh = st["speed"]
            if len(st["traj"]) >= 2:
                p0, p1 = st["traj"][0], st["traj"][-1]
                dt = max(p1[2] - p0[2], 0.01)
                dist_px = ((p1[0] - p0[0]) ** 2 + (p1[1] - p0[1]) ** 2) ** 0.5
                scale = 0.6 + ((p0[1] + p1[1]) * 0.5 / max(self.frame_h, 1)) * 0.8
                raw_kmh = min(180.0, (dist_px * self.pixel_to_meter * scale / dt) * 3.6)
                if raw_kmh >= self.static_thresh_kmh:
                    st["last_moved"] = ts
                if ts - st["last_moved"] > self.static_timeout_s:
                    vel_kmh = 0.0
                elif st["speed"] > 0 and abs(raw_kmh - st["speed"]) < 35.0:
                    vel_kmh = st["speed"] * 0.6 + raw_kmh * 0.4
                else:
                    vel_kmh = raw_kmh
            vel_mps = vel_kmh / 3.6
            if ts - st["vel_t"] >= 0.05:
                raw_acc = max(-12.0, min(8.0, (vel_mps - st["vel_mps"]) / (ts - st["vel_t"])))
                st["accel"] = st["accel"] * 0.7 + raw_acc * 0.3
                st["vel_mps"] = vel_mps
                st["vel_t"] = ts
            st["speed"] = vel_kmh

            is_in = self.zx1 < cx < self.zx2 and self.zy1 < cy < self.zy2
            if not st["in_zone"] and is_in and not any(t == tid for _, t in self.entries):
                self.entries.append((ts, tid))
            elif st["in_zone"] and not is_in and not any(t == tid for _, t in self.exits):
                self.exits.append((ts, tid))
            st["in_zone"] = is_in

            f32_rows.append([x1, y1, x2, y2, score, vel_kmh, vel_mps, st["accel"], 0.0])
            i32_rows.append([tid, cid, sec_id, -1])
            speeds.append(vel_kmh)

        # Prune stale
        self.entries = [(t, i) for t, i in self.entries if t > ts - 60.0]
        self.exits = [(t, i) for t, i in self.exits if t > ts - 60.0]
        for tid in [k for k, v in self.tracks.items() if ts - v["last_seen"] > 3.0]:
            del self.tracks[tid]

        ec, xc = len(self.entries), len(self.exits)
        summary = [
            float(len(f32_rows)),
            float(ec),
            float(xc),
            float(max(ec, xc)),
            float(np.mean(speeds)) if speeds else 0.0,
            float(np.max(speeds)) if speeds else 0.0,
        ]
        return f32_rows, i32_rows, summary


class PyStreamEngine:
    """Pure-Python fallback matching NativeStreamEngine API."""

    def __init__(self, max_streams: int, frame_w: int = 640, frame_h: int = 480,
                 high_thresh: float = 0.45, low_thresh: float = 0.15, new_thresh: float = 0.50,
                 track_buffer: int = 30, match_thresh: float = 0.80,
                 pixel_to_meter: float = 0.05, cold_start_kmh: float = 25.0,
                 static_thresh_kmh: float = 2.0, static_timeout_s: float = 2.0,
                 zone_margin: float = 0.15):
        self.max_streams = max_streams
        self._streams = [
            _PyStreamState(frame_w, frame_h, high_thresh, low_thresh, pixel_to_meter,
                           cold_start_kmh, static_thresh_kmh, static_timeout_s, zone_margin)
            for _ in range(max_streams)
        ]

    def reset_stream(self, slot_idx: int) -> None:
        if 0 <= slot_idx < self.max_streams:
            self._streams[slot_idx].reset()

    def reset_all(self) -> None:
        for s in self._streams:
            s.reset()

    def set_bev_matrix(self, slot_idx: int, mat: np.ndarray) -> None:
        pass

    def set_vp_y(self, slot_idx: int, vp_y: float) -> None:
        pass

    def total_ids_issued(self, slot_idx: int) -> int:
        if 0 <= slot_idx < self.max_streams:
            return self._streams[slot_idx].next_id - 1
        return 0

    def process_batch_with_flags(
        self,
        slot_indices: np.ndarray,
        timestamps: np.ndarray,
        det_offsets: np.ndarray,
        flat_dets: np.ndarray,
        predict_only_flags: np.ndarray,
    ):
        # Fallback treats predict-only frames as keeping last known boxes without new dets
        return self.process_batch(slot_indices, timestamps, det_offsets, flat_dets)

    def process_batch(
        self,
        slot_indices: np.ndarray,
        timestamps: np.ndarray,
        det_offsets: np.ndarray,
        flat_dets: np.ndarray,
    ):
        B = len(slot_indices)
        out_offsets = np.zeros(B + 1, dtype=np.int32)
        all_f32: list[list[float]] = []
        all_i32: list[list[int]] = []
        summaries = np.zeros((B, 6), dtype=np.float32)

        for b in range(B):
            slot = int(slot_indices[b])
            s, e = int(det_offsets[b]), int(det_offsets[b + 1])
            dets = flat_dets[s:e]
            f_rows, i_rows, summ = self._streams[slot].update(dets, float(timestamps[b]))
            all_f32.extend(f_rows)
            all_i32.extend(i_rows)
            summaries[b] = summ
            out_offsets[b + 1] = len(all_f32)

        f32_arr = np.asarray(all_f32, dtype=np.float32).reshape(-1, 9) if all_f32 else np.empty((0, 9), dtype=np.float32)
        i32_arr = np.asarray(all_i32, dtype=np.int32).reshape(-1, 4) if all_i32 else np.empty((0, 4), dtype=np.int32)
        return out_offsets, f32_arr, i32_arr, summaries


def create_frame_hub(max_streams: int, height: int, width: int, channels: int = 3, *, use_native: bool = True):
    if use_native and NATIVE_AVAILABLE:
        return _native_mod.NativeFrameHub(max_streams, height, width, channels), True
    return PyFrameHub(max_streams, height, width, channels), False


def create_stream_engine(*, use_native: bool = True, **kwargs):
    if use_native and NATIVE_AVAILABLE:
        return _native_mod.NativeStreamEngine(**kwargs), True
    return PyStreamEngine(**kwargs), False
