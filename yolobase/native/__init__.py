"""Native C++20 acceleration bridge with transparent pure-Python fallback.

When compiled with MSVC (Visual Studio 2022 BuildTools), `yolobase_native`
shares the exact same C runtime as Python 3.12 / PyTorch / OpenCV / SciPy.
"""

from __future__ import annotations

import logging
import math
import threading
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
        self._motion = np.full(max_streams, 255.0, dtype=np.float32)
        self._cursor = 0

    def push_frame(self, slot_idx: int, frame: np.ndarray, frame_id: int, timestamp: float) -> None:
        arr = np.ascontiguousarray(frame, dtype=np.uint8)
        with self._locks[slot_idx]:
            prev = self._frames[slot_idx]
            if prev is not None and prev.shape == arr.shape:
                sy = max(1, self.height // 18)
                sx = max(1, self.width // 32)
                diff = np.abs(arr[sy // 2::sy, sx // 2::sx].astype(np.int16) - prev[sy // 2::sy, sx // 2::sx].astype(np.int16))
                m = float(diff.mean())
                self._motion[slot_idx] = m if self._versions[slot_idx] == 1 else (0.45 * float(self._motion[slot_idx]) + 0.55 * m)
            else:
                self._motion[slot_idx] = 255.0
            self._frames[slot_idx] = arr
            self._frame_ids[slot_idx] = int(frame_id)
            self._timestamps[slot_idx] = float(timestamp)
            self._versions[slot_idx] += 1

    def ready_count(self) -> int:
        return sum(1 for v, c in zip(self._versions, self._consumed) if v > c)

    def get_motion_scores(self) -> np.ndarray:
        return self._motion.copy()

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

    def pack_batch_selected(
        self,
        dst_batch: np.ndarray,
        max_batch: int,
        copy_mask: np.ndarray,
        only_updated: bool = True,
    ) -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        limit = min(max_batch, self.max_streams)
        max_copy = int(dst_batch.shape[0])
        slots, fids, ts, cflags = [], [], [], []
        start = self._cursor
        packed = 0
        copied = 0
        for offset in range(self.max_streams):
            if packed >= limit:
                break
            idx = (start + offset) % self.max_streams
            if self._versions[idx] == 0:
                continue
            if only_updated and self._versions[idx] <= self._consumed[idx]:
                continue
            want_copy = bool(copy_mask[idx])
            if want_copy and copied >= max_copy:
                continue
            with self._locks[idx]:
                f = self._frames[idx]
                if f is None:
                    continue
                if want_copy:
                    dst_batch[copied] = f
                fid = self._frame_ids[idx]
                t = self._timestamps[idx]
                self._consumed[idx] = self._versions[idx]
            slots.append(idx)
            fids.append(fid)
            ts.append(t)
            cflags.append(1 if want_copy else 0)
            if want_copy:
                copied += 1
            packed += 1
            self._cursor = (idx + 1) % self.max_streams
        return (
            packed,
            copied,
            np.asarray(slots, dtype=np.int32),
            np.asarray(fids, dtype=np.int64),
            np.asarray(ts, dtype=np.float64),
            np.asarray(cflags, dtype=np.uint8),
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
    _MAX_SPEED_KMH = 200.0
    _MIN_WIN_S = 0.70
    _MAX_WIN_S = 2.20
    _SIG_REF_M = 0.12
    _TAU_MULT = 1.2
    _PIXEL_NOISE_PX = 1.5
    _HUBER_DELTA = 2.0
    _HUBER_ITERS = 2
    _STATIC_PX = 2.5
    _STATIC_PX_MAX_KMH = 8.0
    _UNCALIB_REF_M = 4.6
    _UNCALIB_VERT_BOOST = 2.2

    def __init__(self, frame_w: int, frame_h: int, high_thresh: float, low_thresh: float,
                 pixel_to_meter: float, cold_start_kmh: float, static_thresh_kmh: float,
                 static_timeout_s: float, zone_margin: float, anchor_y_ratio: float = 0.98):
        self.frame_w = max(1, int(frame_w))
        self.frame_h = max(1, int(frame_h))
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.pixel_to_meter = pixel_to_meter
        self.cold_start_kmh = cold_start_kmh
        self.static_thresh_kmh = static_thresh_kmh
        self.static_timeout_s = static_timeout_s
        self.anchor_y_ratio = max(0.0, min(1.0, float(anchor_y_ratio)))
        self.zx1 = self.frame_w * zone_margin
        self.zy1 = self.frame_h * zone_margin
        self.zx2 = self.frame_w - self.zx1
        self.zy2 = self.frame_h - self.zy1
        self.bev: Optional[np.ndarray] = None
        self.vp_y: Optional[float] = None
        self.next_id = 1
        self.tracks: dict[int, dict] = {}
        self.entries: list[tuple[float, int]] = []
        self.exits: list[tuple[float, int]] = []

    def reset(self):
        self.next_id = 1
        self.tracks.clear()
        self.entries.clear()
        self.exits.clear()

    def set_bev_matrix(self, mat: np.ndarray) -> None:
        arr = np.asarray(mat, dtype=np.float64).reshape(9)
        self.bev = arr

    def clear_bev_matrix(self) -> None:
        self.bev = None

    def set_vp_y(self, vp_y: float) -> None:
        self.vp_y = float(vp_y)

    def set_anchor_y_ratio(self, ratio: float) -> None:
        self.anchor_y_ratio = max(0.0, min(1.0, float(ratio)))

    def _to_ground_and_sigma(self, px: float, py: float) -> tuple[float, float, float]:
        b = self.bev
        assert b is not None
        h00, h01, h02, h10, h11, h12, h20, h21, h22 = b
        nx = h00 * px + h01 * py + h02
        nz = h10 * px + h11 * py + h12
        w = h20 * px + h21 * py + h22
        if abs(w) < 1e-6:
            w = 1e-6 if w >= 0.0 else -1e-6
        inv_w = 1.0 / w
        gx = nx * inv_w
        gz = nz * inv_w
        j00 = (h00 - gx * h20) * inv_w
        j01 = (h01 - gx * h21) * inv_w
        j10 = (h10 - gz * h20) * inv_w
        j11 = (h11 - gz * h21) * inv_w
        frob2 = j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11
        sig_m = max(0.02, self._PIXEL_NOISE_PX * math.sqrt(0.5 * frob2))
        return gx, gz, sig_m

    def _perspective_scale(self, cy: float) -> float:
        if self.vp_y is not None and cy > self.vp_y + 5.0:
            denom = max(cy - self.vp_y, 10.0)
            s = 1.4 * (self.frame_h - self.vp_y) / denom
            return max(0.5, min(8.0, s))
        ratio = cy / float(self.frame_h)
        return max(0.35, min(6.0, 0.55 / max(ratio - 0.12, 0.08)))

    def _adaptive_window_s(self, sig_m: float) -> float:
        ratio = max(sig_m / self._SIG_REF_M, 0.1)
        return max(self._MIN_WIN_S, min(self._MAX_WIN_S, self._MIN_WIN_S * (ratio ** 0.45)))

    def update(self, dets: np.ndarray, ts: float):
        # Simple IoU fallback tracker + kinematics (parity with C++20 NativeKinematics)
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
        row_states = []
        ground_cache = []
        speeds = []
        has_bev = self.bev is not None
        max_hist_s = self._MAX_WIN_S + 0.15
        for prev_st in self.tracks.values():
            prev_st["active"] = False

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

            cx = (x1 + x2) * 0.5
            cy_mid = (y1 + y2) * 0.5
            bw = max(x2 - x1, 6.0)
            bh = max(y2 - y1, 6.0)
            anchor_y = y1 + self.anchor_y_ratio * bh
            sz_px = math.sqrt(bw * bh)

            if has_bev:
                gx, gz, sig_m = self._to_ground_and_sigma(cx, anchor_y)
            else:
                gx, gz, sig_m = cx, anchor_y, 0.10

            st = self.tracks.get(tid)
            if st is None:
                s_clamped = max(0.05, min(1.0, score))
                st = {
                    "box": [x1, y1, x2, y2],
                    "score": score,
                    "vx_px": 0.0,
                    "vy_px": 0.0,
                    "pred_t": ts,
                    "active": True,
                    "section_id": 0,
                    "preceding_id": -1,
                    "space_headway": 0.0,
                    "traj": [(gx, gz, cx, anchor_y, sig_m, ts)],
                    "speed": self.cold_start_kmh,
                    "vx_mps": 0.0,
                    "vz_mps": 0.0,
                    "vel_mps": self.cold_start_kmh / 3.6,
                    "vel_t": ts,
                    "accel": 0.0,
                    "sz_ema": sz_px,
                    "last_moved": ts,
                    "last_seen": ts,
                    "prev_cx": cx,
                    "prev_cy": cy_mid,
                    "in_zone": (self.zx1 < cx < self.zx2 and self.zy1 < cy_mid < self.zy2),
                    "has_valid_speed": False,
                    "has_prev_vel": False,
                    "class_id": cid,
                    "class_votes": {cid: s_clamped * s_clamped},
                }
                self.tracks[tid] = st
            else:
                dt_obs = ts - st["last_seen"]
                if 0.005 <= dt_obs <= 1.0:
                    inst_vx = (cx - st.get("prev_cx", cx)) / dt_obs
                    inst_vy = (cy_mid - st.get("prev_cy", cy_mid)) / dt_obs
                    st["vx_px"] = st["vx_px"] * 0.4 + inst_vx * 0.6
                    st["vy_px"] = st["vy_px"] * 0.4 + inst_vy * 0.6
                elif dt_obs > 1.0:
                    st["vx_px"] = 0.0
                    st["vy_px"] = 0.0
                st["box"] = [x1, y1, x2, y2]
                st["score"] = score
                st["pred_t"] = ts
                st["active"] = True
                st["sz_ema"] = st["sz_ema"] * 0.85 + sz_px * 0.15
                st["traj"].append((gx, gz, cx, anchor_y, sig_m, ts))
                cutoff_max = ts - max_hist_s
                while len(st["traj"]) > 3 and st["traj"][0][5] < cutoff_max:
                    st["traj"].pop(0)
                st["last_seen"] = ts
                # Confidence-squared EMA class voting with hysteresis lock (parity with C++20 ByteTrack)
                votes = st["class_votes"]
                for k_c in list(votes.keys()):
                    votes[k_c] *= 0.96
                s_clamped = max(0.05, min(1.0, score))
                w_scale = 1.0 if score >= self.high_thresh else 0.25
                votes[cid] = votes.get(cid, 0.0) + (s_clamped * s_clamped) * w_scale
                best_cls = max(votes, key=votes.get)
                cur_cls = st["class_id"]
                if best_cls != cur_cls and votes[best_cls] > votes.get(cur_cls, 0.0) * 1.35 + 0.25:
                    st["class_id"] = best_cls
            stable_cid = st["class_id"]

            sec_id = 1 if cx < st["prev_cx"] else 0
            st["prev_cx"] = cx
            st["prev_cy"] = cy_mid
            st["section_id"] = sec_id

            vel_kmh = st["speed"]
            if len(st["traj"]) >= 2:
                if has_bev:
                    w_adapt = self._adaptive_window_s(sig_m)
                    win_cutoff = ts - w_adapt
                    pts = [p for p in st["traj"] if p[5] >= win_cutoff]
                    if len(pts) < 2:
                        pts = st["traj"][-2:]
                    dt_span = pts[-1][5] - pts[0][5]
                    if dt_span >= 0.08:
                        arr = np.asarray(pts, dtype=np.float64)
                        xs, zs, pxs, pys, sigs, t_arr = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4], arr[:, 5]
                        inv_tau = 1.0 / max(w_adapt * self._TAU_MULT, 0.1)
                        w_base = np.exp(-(t_arr[-1] - t_arr) * inv_tau)
                        w_cur = w_base.copy()
                        vx, vz = 0.0, 0.0
                        iters = (1 + self._HUBER_ITERS) if len(pts) >= 4 else 1
                        for it in range(iters):
                            w_sum = float(np.sum(w_cur))
                            if w_sum <= 1e-12:
                                break
                            t_bar = float(np.sum(w_cur * t_arr)) / w_sum
                            x_bar = float(np.sum(w_cur * xs)) / w_sum
                            z_bar = float(np.sum(w_cur * zs)) / w_sum
                            dt = t_arr - t_bar
                            denom = float(np.sum(w_cur * dt * dt))
                            if denom <= 1e-8:
                                break
                            vx = float(np.sum(w_cur * dt * (xs - x_bar))) / denom
                            vz = float(np.sum(w_cur * dt * (zs - z_bar))) / denom
                            if it + 1 < iters:
                                rx = xs - (x_bar + vx * dt)
                                rz = zs - (z_bar + vz * dt)
                                r_norm = np.hypot(rx, rz) / np.maximum(sigs, 0.05)
                                scale_h = np.where(r_norm > self._HUBER_DELTA,
                                                   self._HUBER_DELTA / np.maximum(r_norm, 1e-6), 1.0)
                                w_cur = w_base * scale_h

                        raw_kmh = min(self._MAX_SPEED_KMH, max(0.0, math.hypot(vx, vz) * 3.6))
                        dpx_net = math.hypot(pxs[-1] - pxs[0], pys[-1] - pys[0])
                        if raw_kmh < self.static_thresh_kmh or (
                            dt_span >= 0.45 and dpx_net < self._STATIC_PX and raw_kmh < self._STATIC_PX_MAX_KMH
                        ):
                            raw_kmh = 0.0
                            vx = 0.0
                            vz = 0.0
                        else:
                            st["last_moved"] = ts

                        if (ts - st["last_moved"]) > self.static_timeout_s and raw_kmh < self.static_thresh_kmh:
                            vel_kmh = 0.0
                            vx = 0.0
                            vz = 0.0
                        elif not st["has_valid_speed"]:
                            vel_kmh = raw_kmh
                            st["has_valid_speed"] = True
                        else:
                            a = 0.80 if abs(raw_kmh - st["speed"]) < 25.0 else 0.90
                            vel_kmh = st["speed"] * (1.0 - a) + raw_kmh * a
                        st["vx_mps"] = vx
                        st["vz_mps"] = vz
                else:
                    win_cutoff = ts - 1.0
                    pts = [p for p in st["traj"] if p[5] >= win_cutoff]
                    if len(pts) < 2:
                        pts = st["traj"][-2:]
                    dt_span = pts[-1][5] - pts[0][5]
                    if dt_span >= 0.08:
                        arr = np.asarray(pts, dtype=np.float64)
                        pxs, pys, t_arr = arr[:, 2], arr[:, 3], arr[:, 5]
                        t_bar = float(np.mean(t_arr))
                        dt = t_arr - t_bar
                        denom = float(np.sum(dt * dt))
                        if denom > 1e-8:
                            vx_px = float(np.sum(dt * (pxs - float(np.mean(pxs))))) / denom
                            vy_px = float(np.sum(dt * (pys - float(np.mean(pys))))) / denom
                            if self.vp_y is not None:
                                raw_mps = math.hypot(vx_px, vy_px) * self.pixel_to_meter * self._perspective_scale(float(np.mean(pys)))
                            else:
                                v_px = math.hypot(vx_px, vy_px * self._UNCALIB_VERT_BOOST)
                                raw_mps = v_px * (self._UNCALIB_REF_M / max(st["sz_ema"], 8.0))
                            raw_kmh = min(self._MAX_SPEED_KMH, max(0.0, raw_mps * 3.6))
                            dpx_net = math.hypot(pxs[-1] - pxs[0], pys[-1] - pys[0])
                            if raw_kmh < self.static_thresh_kmh or (
                                dt_span >= 0.45 and dpx_net < self._STATIC_PX and raw_kmh < self._STATIC_PX_MAX_KMH
                            ):
                                raw_kmh = 0.0
                            else:
                                st["last_moved"] = ts
                            if not st["has_valid_speed"]:
                                vel_kmh = raw_kmh
                                st["has_valid_speed"] = True
                            else:
                                vel_kmh = st["speed"] * 0.45 + raw_kmh * 0.55

            vel_mps = vel_kmh / 3.6
            if st["has_prev_vel"] and ts - st["vel_t"] >= 0.05:
                raw_acc = max(-12.0, min(8.0, (vel_mps - st["vel_mps"]) / (ts - st["vel_t"])))
                st["accel"] = st["accel"] * 0.7 + raw_acc * 0.3
                st["vel_mps"] = vel_mps
                st["vel_t"] = ts
            elif not st["has_prev_vel"]:
                st["vel_mps"] = vel_mps
                st["vel_t"] = ts
                st["has_prev_vel"] = True
            st["speed"] = vel_kmh

            is_in = self.zx1 < cx < self.zx2 and self.zy1 < cy_mid < self.zy2
            if not st["in_zone"] and is_in and not any(t == tid for _, t in self.entries):
                self.entries.append((ts, tid))
            elif st["in_zone"] and not is_in and not any(t == tid for _, t in self.exits):
                self.exits.append((ts, tid))
            st["in_zone"] = is_in

            f32_rows.append([x1, y1, x2, y2, score, vel_kmh, vel_mps, st["accel"], 0.0])
            i32_rows.append([tid, stable_cid, sec_id, -1])
            row_states.append(st)
            ground_cache.append((gx, gz, st["vx_mps"], st["vz_mps"]))
            speeds.append(vel_kmh)

        # Preceding vehicle & space headway (meters)
        n = len(f32_rows)
        for i in range(n):
            if has_bev:
                gxi, gzi, vxi, vzi = ground_cache[i]
                vmag = math.hypot(vxi, vzi)
                if vmag >= 0.8:
                    ux, uz = vxi / vmag, vzi / vmag
                    best_lon = 1e9
                    prec_id = -1
                    for j in range(n):
                        if i == j:
                            continue
                        gxj, gzj, vxj, vzj = ground_cache[j]
                        dx, dz = gxj - gxi, gzj - gzi
                        lon = dx * ux + dz * uz
                        if lon <= 1.0 or lon >= best_lon:
                            continue
                        if abs(-dx * uz + dz * ux) > 2.2:
                            continue
                        vmag_j = math.hypot(vxj, vzj)
                        if vmag_j >= 1.5 and (vxj * ux + vzj * uz) < 0.0:
                            continue
                        best_lon = lon
                        prec_id = i32_rows[j][0]
                    if prec_id != -1:
                        i32_rows[i][3] = prec_id
                        f32_rows[i][8] = best_lon
                    continue

            cxi = (f32_rows[i][0] + f32_rows[i][2]) * 0.5
            cyi = (f32_rows[i][1] + f32_rows[i][3]) * 0.5
            wi = max(f32_rows[i][2] - f32_rows[i][0], 20.0)
            best_dy = 1e9
            prec_id = -1
            prec_idx = -1
            for j in range(n):
                if i == j:
                    continue
                cxj = (f32_rows[j][0] + f32_rows[j][2]) * 0.5
                cyj = (f32_rows[j][1] + f32_rows[j][3]) * 0.5
                if abs(cxj - cxi) > wi * 1.2:
                    continue
                dy = cyi - cyj
                if 0.0 < dy < best_dy:
                    best_dy = dy
                    prec_id = i32_rows[j][0]
                    prec_idx = j
            if prec_id != -1:
                i32_rows[i][3] = prec_id
                if has_bev and prec_idx >= 0:
                    f32_rows[i][8] = math.hypot(
                        ground_cache[prec_idx][0] - ground_cache[i][0],
                        ground_cache[prec_idx][1] - ground_cache[i][1],
                    )
                else:
                    f32_rows[i][8] = best_dy * self.pixel_to_meter * self._perspective_scale(cyi)

        for i, st in enumerate(row_states):
            st["preceding_id"] = i32_rows[i][3]
            st["space_headway"] = f32_rows[i][8]

        # Prune stale
        self.entries = [(t, i) for t, i in self.entries if t > ts - 60.0]
        self.exits = [(t, i) for t, i in self.exits if t > ts - 60.0]
        for tid in [k for k, v in self.tracks.items() if ts - v["last_seen"] > 10.0]:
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

    def predict_only(self, ts: float, max_gap_s: float = 1.0):
        """Propagate active tracks with constant pixel velocity on skipped detection frames."""
        f32_rows = []
        i32_rows = []
        speeds = []
        fw = float(self.frame_w)
        fh = float(self.frame_h)

        for tid, st in self.tracks.items():
            if not st.get("active", False):
                continue
            gap = ts - st["last_seen"]
            if gap > max_gap_s:
                st["active"] = False
                continue
            dt = min(max(0.0, ts - st.get("pred_t", st["last_seen"])), 0.5)
            bx1, by1, bx2, by2 = st["box"]
            bw = bx2 - bx1
            bh = by2 - by1
            dx = st.get("vx_px", 0.0) * dt
            dy = st.get("vy_px", 0.0) * dt
            nx1 = max(0.0, min(fw - bw, bx1 + dx))
            ny1 = max(0.0, min(fh - bh, by1 + dy))
            nx2 = nx1 + bw
            ny2 = ny1 + bh
            st["box"] = [nx1, ny1, nx2, ny2]
            st["pred_t"] = ts

            spd = float(st["speed"])
            f32_rows.append([
                nx1, ny1, nx2, ny2,
                float(st.get("score", self.high_thresh)),
                spd,
                spd / 3.6,
                float(st["accel"]),
                float(st.get("space_headway", 0.0)),
            ])
            i32_rows.append([
                tid,
                int(st["class_id"]),
                int(st.get("section_id", 0)),
                int(st.get("preceding_id", -1)),
            ])
            speeds.append(spd)

        self.entries = [(t, i) for t, i in self.entries if t > ts - 60.0]
        self.exits = [(t, i) for t, i in self.exits if t > ts - 60.0]
        for tid in [k for k, v in self.tracks.items() if ts - v["last_seen"] > 10.0]:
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
                 pixel_to_meter: float = 0.05, cold_start_kmh: float = 0.0,
                 static_thresh_kmh: float = 2.0, static_timeout_s: float = 2.0,
                 zone_margin: float = 0.15, anchor_y_ratio: float = 0.98):
        self.max_streams = max_streams
        self._streams = [
            _PyStreamState(frame_w, frame_h, high_thresh, low_thresh, pixel_to_meter,
                           cold_start_kmh, static_thresh_kmh, static_timeout_s, zone_margin,
                           anchor_y_ratio)
            for _ in range(max_streams)
        ]

    def reset_stream(self, slot_idx: int) -> None:
        if 0 <= slot_idx < self.max_streams:
            self._streams[slot_idx].reset()

    def reset_all(self) -> None:
        for s in self._streams:
            s.reset()

    def set_bev_matrix(self, slot_idx: int, mat: np.ndarray) -> None:
        if 0 <= slot_idx < self.max_streams:
            self._streams[slot_idx].set_bev_matrix(mat)

    def clear_bev_matrix(self, slot_idx: int) -> None:
        if 0 <= slot_idx < self.max_streams:
            self._streams[slot_idx].clear_bev_matrix()

    def set_vp_y(self, slot_idx: int, vp_y: float) -> None:
        if 0 <= slot_idx < self.max_streams:
            self._streams[slot_idx].set_vp_y(vp_y)

    def set_anchor_y_ratio(self, slot_idx: int, ratio: float) -> None:
        if 0 <= slot_idx < self.max_streams:
            self._streams[slot_idx].set_anchor_y_ratio(ratio)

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
        B = len(slot_indices)
        has_flags = predict_only_flags is not None and len(predict_only_flags) == B
        if not has_flags:
            return self.process_batch(slot_indices, timestamps, det_offsets, flat_dets)

        out_offsets = np.zeros(B + 1, dtype=np.int32)
        all_f32: list[list[float]] = []
        all_i32: list[list[int]] = []
        summaries = np.zeros((B, 6), dtype=np.float32)

        for b in range(B):
            slot = int(slot_indices[b])
            ts = float(timestamps[b])
            if int(predict_only_flags[b]) != 0:
                f_rows, i_rows, summ = self._streams[slot].predict_only(ts)
            else:
                s, e = int(det_offsets[b]), int(det_offsets[b + 1])
                dets = flat_dets[s:e]
                f_rows, i_rows, summ = self._streams[slot].update(dets, ts)
            all_f32.extend(f_rows)
            all_i32.extend(i_rows)
            summaries[b] = summ
            out_offsets[b + 1] = len(all_f32)

        f32_arr = np.asarray(all_f32, dtype=np.float32).reshape(-1, 9) if all_f32 else np.empty((0, 9), dtype=np.float32)
        i32_arr = np.asarray(all_i32, dtype=np.int32).reshape(-1, 4) if all_i32 else np.empty((0, 4), dtype=np.int32)
        return out_offsets, f32_arr, i32_arr, summaries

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
