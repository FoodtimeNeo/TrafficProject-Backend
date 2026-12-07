"""Traditional CV + BEV Geometry Hybrid Verifier & Optional Low-Frequency Transformer Auditor.

Combines three complementary perception signals for fixed-mount road CCTV cameras:
  1. **Detection-Gated Selective Background Modeling (160x90 EMA)** per stream:
     Updates background ONLY outside confirmed YOLO boxes so stopped red-light queues and
     parked vehicles never fade into the background, while lighting changes adapt smoothly.
  2. **Two-Way DL <-> Traditional CV + BEV Physical-Size Fusion**:
     - Horizon physical gate: drops physically impossible detections floating above `vp_y`.
     - Low-confidence soft-threshold rescue: promotes weak YOLO candidates (`soft_conf <= c < conf`)
       confirmed by foreground silhouette + BEV physical width prior (`0.4m .. 6.2m`).
     - Pure traditional foreground blob rescue: extracts moving blobs missed even below `soft_conf`,
       rejects flat cast shadows via Sobel edge energy, enforces BEV physical vehicle dimensions
       (`1.2m .. 4.8m`) and 2-frame temporal persistence, and hands them to ByteTrack.
  3. **Optional Slow-Fast Low-Frequency Transformer Auditor (e.g. RT-DETR)**:
     Runs asynchronously on 1 camera at a time (prioritizing streams with entering/unclaimed
     blobs) at low frequency (~0.5-2 Hz) so global self-attention catches newly entering or
     occluded vehicles with negligible GPU power, then hands continuous 30 FPS tracking off
     to fast YOLO26s + ByteTrack.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

import cv2
import numpy as np

from yolobase.calibration import CameraCalibration

logger = logging.getLogger(__name__)


def _box_iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    ab = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    return inter / (aa + ab - inter + 1e-6)


def estimate_bev_physical_width(
    cal: Optional[CameraCalibration],
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    anchor_y_ratio: float = 0.98,
) -> tuple[Optional[float], Optional[float]]:
    """Project bbox bottom-edge endpoints to ground meters via BEV homography.

    Returns `(width_m, dist_from_cam_m)` or `(None, None)` if uncalibrated / degenerate.
    """
    if cal is None or cal.bev_matrix is None:
        return None, None
    H = cal.bev_matrix
    vy = y1 + anchor_y_ratio * (y2 - y1)
    w1 = float(H[2, 0] * x1 + H[2, 1] * vy + H[2, 2])
    w2 = float(H[2, 0] * x2 + H[2, 1] * vy + H[2, 2])
    if abs(w1) < 1e-5 or abs(w2) < 1e-5:
        return None, None
    gx1 = float(H[0, 0] * x1 + H[0, 1] * vy + H[0, 2]) / w1
    gz1 = float(H[1, 0] * x1 + H[1, 1] * vy + H[1, 2]) / w1
    gx2 = float(H[0, 0] * x2 + H[0, 1] * vy + H[0, 2]) / w2
    gz2 = float(H[1, 0] * x2 + H[1, 1] * vy + H[1, 2]) / w2
    phys_w = math.hypot(gx2 - gx1, gz2 - gz1)

    dist_m: Optional[float] = None
    if cal.cam_pos is not None:
        mx, mz = 0.5 * (gx1 + gx2), 0.5 * (gz1 + gz2)
        dist_m = math.hypot(mx - float(cal.cam_pos[0]), mz - float(cal.cam_pos[2]))
    return phys_w, dist_m


def estimate_3d_box_dimensions(
    cal: Optional[CameraCalibration],
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    anchor_y_ratio: float = 0.96,
) -> tuple[Optional[float], Optional[float], Optional[float]]:
    """Estimate apparent 3D physical width, height (meters), and camera depth for a non-edge box.

    Returns `(phys_w_m, phys_h_m, depth_m)` or `(None, None, None)` when uncalibrated, edge-clipped,
    or outside reliable geometric range `[5m, 155m]`.
    """
    if cal is None or cal.bev_matrix is None or cal.cam_pos is None or cal.fx <= 0.0 or cal.fy <= 0.0:
        return None, None, None
    edge_m = max(4.0, 0.012 * min(float(cal.frame_w), float(cal.frame_h)))
    if (
        x1 <= edge_m
        or y1 <= edge_m
        or x2 >= (float(cal.frame_w) - edge_m)
        or y2 >= (float(cal.frame_h) - edge_m)
    ):
        return None, None, None

    H = cal.bev_matrix
    cx = 0.5 * (x1 + x2)
    vy = y1 + anchor_y_ratio * (y2 - y1)
    w0 = float(H[2, 0] * cx + H[2, 1] * vy + H[2, 2])
    if abs(w0) < 1e-5:
        return None, None, None
    gx = float(H[0, 0] * cx + H[0, 1] * vy + H[0, 2]) / w0
    gz = float(H[1, 0] * cx + H[1, 1] * vy + H[1, 2]) / w0

    pos = cal.cam_pos
    fwd = cal.cam_fwd
    up = cal.cam_up
    dx0, dy0, dz0 = gx - float(pos[0]), float(cal.ground_y) - float(pos[1]), gz - float(pos[2])
    zc = dx0 * float(fwd[0]) + dy0 * float(fwd[1]) + dz0 * float(fwd[2])
    if zc < 5.0 or zc > 155.0:
        return None, None, None

    # Exact vertical pixel-per-meter scale at (gx, ground_y, gz) by projecting +1.0m along world +Y
    dy1 = dy0 + 1.0
    zc1 = dx0 * float(fwd[0]) + dy1 * float(fwd[1]) + dz0 * float(fwd[2])
    if zc1 < 1.0:
        return None, None, None
    yc0 = dx0 * float(up[0]) + dy0 * float(up[1]) + dz0 * float(up[2])
    yc1 = dx0 * float(up[0]) + dy1 * float(up[1]) + dz0 * float(up[2])
    v0 = cal.frame_h * 0.5 - cal.fy * (yc0 / zc)
    v1 = cal.frame_h * 0.5 - cal.fy * (yc1 / zc1)
    px_per_m_v = max(abs(v0 - v1), 0.5)

    phys_w = (x2 - x1) * zc / cal.fx
    phys_h = (y2 - y1) / px_per_m_v
    return phys_w, phys_h, zc


@dataclass(slots=True)
class HybridStats:
    horizon_filtered: int = 0
    soft_rescued: int = 0
    blob_rescued: int = 0
    transformer_rescued: int = 0
    cross_class_deduped: int = 0
    size_reclassified: int = 0


class HybridMotionVerifier:
    """Fast per-stream Traditional CV + BEV verifier designed for 30-stream real-time pipelines."""

    def __init__(
        self,
        num_streams: int,
        frame_w: int,
        frame_h: int,
        *,
        conf_threshold: float = 0.28,
        soft_conf_threshold: float = 0.12,
        bg_alpha: float = 0.02,
        fg_diff_thresh: float = 20.0,
        enable_blob_rescue: bool = False,
        enable_3d_size_prior: bool = True,
        max_car_phys_height_m: float = 2.65,
        max_car_phys_area_m2: float = 11.5,
        anchor_y_ratio: float = 0.98,
        car_class_id: int = 1,
        bus_class_id: int = 2,
        truck_class_id: int = 3,
        work_w: int = 160,
        work_h: int = 90,
    ) -> None:
        self.num_streams = max(1, int(num_streams))
        self.frame_w = max(1, int(frame_w))
        self.frame_h = max(1, int(frame_h))
        self.conf_threshold = float(conf_threshold)
        self.soft_conf_threshold = min(float(soft_conf_threshold), self.conf_threshold)
        self.bg_alpha = float(bg_alpha)
        self.fg_diff_thresh = float(fg_diff_thresh)
        self.enable_blob_rescue = bool(enable_blob_rescue)
        self.enable_3d_size_prior = bool(enable_3d_size_prior)
        self.max_car_phys_height_m = float(max_car_phys_height_m)
        self.max_car_phys_area_m2 = float(max_car_phys_area_m2)
        self.anchor_y_ratio = float(anchor_y_ratio)
        self.car_class_id = int(car_class_id)
        self.bus_class_id = int(bus_class_id)
        self.truck_class_id = int(truck_class_id)
        self.work_w = max(64, int(work_w))
        self.work_h = max(36, int(work_h))

        self._sx = self.work_w / float(self.frame_w)
        self._sy = self.work_h / float(self.frame_h)
        self._inv_sx = float(self.frame_w) / float(self.work_w)
        self._inv_sy = float(self.frame_h) / float(self.work_h)

        # Per-stream selective EMA background in float32 (160x90 grayscale)
        self._bg: list[Optional[np.ndarray]] = [None] * self.num_streams
        self._warmup_frames: list[int] = [0] * self.num_streams
        # Previous unclaimed foreground blobs per slot for 2-frame persistence: list of (cx, cy, bw, bh)
        self._prev_blobs: list[list[tuple[float, float, float, float]]] = [[] for _ in range(self.num_streams)]
        self._kernel = np.ones((3, 3), dtype=np.uint8)
        self._stats = HybridStats()
        self._audit_hints: dict[int, float] = {}

    @property
    def stats(self) -> HybridStats:
        return self._stats

    def pop_priority_audit_slot(self) -> Optional[int]:
        """Return the slot with the freshest unconfirmed entering motion blob (for slow Transformer audit)."""
        if not self._audit_hints:
            return None
        slot = max(self._audit_hints, key=self._audit_hints.get)
        del self._audit_hints[slot]
        return slot

    def _apply_3d_size_class_prior(
        self, box: np.ndarray, cal: Optional[CameraCalibration]
    ) -> np.ndarray:
        """Correct physically impossible Truck/Bus predictions on passenger-car-sized 3D vehicles."""
        if not self.enable_3d_size_prior or cal is None:
            return box
        cls_id = int(round(float(box[5])))
        score = float(box[4])
        if cls_id not in (self.truck_class_id, self.bus_class_id) or score >= 0.94:
            return box
        pw, ph, _zc = estimate_3d_box_dimensions(
            cal, float(box[0]), float(box[1]), float(box[2]), float(box[3])
        )
        if pw is None or ph is None:
            return box
        if ph < self.max_car_phys_height_m and (pw * ph) < self.max_car_phys_area_m2:
            fixed = box.copy()
            fixed[5] = float(self.car_class_id)
            # Strong geometric confirmation helps ByteTrack class voting override any prior edge misread
            fixed[4] = max(score, 0.72)
            self._stats.size_reclassified += 1
            return fixed
        return box

    def _dedup_cross_class(self, boxes: list[np.ndarray], iou_thresh: float = 0.60) -> list[np.ndarray]:
        """Remove overlapping end-to-end cross-class duplicate boxes (keep highest score per vehicle)."""
        if len(boxes) <= 1:
            return boxes
        ordered = sorted(boxes, key=lambda r: float(r[4]), reverse=True)
        kept: list[np.ndarray] = []
        for cand in ordered:
            if any(_box_iou_xyxy(cand, k) > iou_thresh for k in kept):
                self._stats.cross_class_deduped += 1
                continue
            kept.append(cand)
        return kept

    def verify_and_rescue(
        self,
        slot: int,
        frame_bgr: Optional[np.ndarray],
        dets: np.ndarray,
        cal: Optional[CameraCalibration] = None,
        extra_audit_dets: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Filter horizon false positives, dedup cross-class boxes, apply 3D size class prior, and rescue weak hits."""
        vp_y = float(cal.vp_y) if (cal is not None and cal.vp_y is not None) else None

        primary: list[np.ndarray] = []
        weak: list[np.ndarray] = []

        if dets is not None and len(dets) > 0:
            for row in dets:
                x1, y1, x2, y2, sc, cls_id = float(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[4]), float(row[5])
                if x2 <= x1 + 2.0 or y2 <= y1 + 2.0:
                    continue
                # 1. Horizon physical plausibility gate (ground vehicles cannot float above the sky horizon!)
                if vp_y is not None and vp_y > 10.0 and y2 < (vp_y - 6.0):
                    self._stats.horizon_filtered += 1
                    continue
                arr = np.array([x1, y1, x2, y2, sc, cls_id], dtype=np.float32)
                if sc >= self.conf_threshold:
                    primary.append(arr)
                elif sc >= self.soft_conf_threshold:
                    weak.append(arr)

        # Apply 3D physical-size class prior first (prevents 1.5-2.0m tall sedans/SUVs from being called Truck/Bus),
        # then deduplicate end2end cross-class overlapping boxes so only one clean class enters ByteTrack!
        primary = [self._apply_3d_size_class_prior(p, cal) for p in primary]
        primary = self._dedup_cross_class(primary, iou_thresh=0.60)

        # Merge any low-frequency Transformer audit detections that don't duplicate primary YOLO boxes
        if extra_audit_dets is not None and len(extra_audit_dets) > 0:
            for row in extra_audit_dets:
                if vp_y is not None and vp_y > 10.0 and float(row[3]) < (vp_y - 6.0):
                    continue
                if not any(_box_iou_xyxy(row, p) > 0.35 for p in primary):
                    primary.append(self._apply_3d_size_class_prior(row.astype(np.float32, copy=True), cal))
                    self._stats.transformer_rescued += 1

        if frame_bgr is None or slot < 0 or slot >= self.num_streams:
            return np.vstack(primary) if primary else np.empty((0, 6), dtype=np.float32)

        # 2. Ultra-fast 4x strided luma subsampling (~15 us vs ~300 us cv2.resize+cvtColor)
        stride_x = max(1, frame_bgr.shape[1] // self.work_w)
        stride_y = max(1, frame_bgr.shape[0] // self.work_h)
        # Green channel carries ~59% luminance with zero allocation overhead
        gray = frame_bgr[::stride_y, ::stride_x, 1]
        if gray.shape != (self.work_h, self.work_w):
            gray = cv2.resize(gray, (self.work_w, self.work_h), interpolation=cv2.INTER_NEAREST)
        gray_f = gray.astype(np.float32)

        bg = self._bg[slot]
        if bg is None:
            self._bg[slot] = gray_f.copy()
            self._warmup_frames[slot] = 1
            return np.vstack(primary) if primary else np.empty((0, 6), dtype=np.float32)

        self._warmup_frames[slot] += 1
        bg_ready = self._warmup_frames[slot] >= 4

        # Only build foreground mask / morphology when weak candidates or blob rescue actually need it!
        if bg_ready and (weak or self.enable_blob_rescue):
            diff = np.abs(gray_f - bg)
            fg_raw = (diff > self.fg_diff_thresh).astype(np.uint8) * 255
            fg_clean = cv2.morphologyEx(fg_raw, cv2.MORPH_OPEN, self._kernel)
        else:
            fg_clean = None

        # 3. Low-Confidence Soft-Threshold Rescue (foreground silhouette + BEV physical width prior!)
        if bg_ready and weak and fg_clean is not None:
            for wbox in weak:
                if any(_box_iou_xyxy(wbox, p) > 0.40 for p in primary):
                    continue
                sx1 = max(0, int(wbox[0] * self._sx))
                sy1 = max(0, int(wbox[1] * self._sy))
                sx2 = min(self.work_w, max(sx1 + 1, int(math.ceil(wbox[2] * self._sx))))
                sy2 = min(self.work_h, max(sy1 + 1, int(math.ceil(wbox[3] * self._sy))))
                fg_ratio = float(np.mean(fg_clean[sy1:sy2, sx1:sx2] > 0))
                if fg_ratio < 0.22:
                    continue

                # BEV physical size check when calibrated
                phys_w, dist_m = estimate_bev_physical_width(
                    cal, float(wbox[0]), float(wbox[1]), float(wbox[2]), float(wbox[3]), self.anchor_y_ratio
                )
                if phys_w is not None:
                    if phys_w < 0.45 or phys_w > 6.5:
                        continue
                    if dist_m is not None and dist_m > 220.0:
                        continue

                # Confirmed real foreground vehicle! Promote score & apply 3D size class sanity prior
                promoted = wbox.copy()
                promoted[4] = max(float(wbox[4]), self.conf_threshold + 0.05)
                promoted = self._apply_3d_size_class_prior(promoted, cal)
                primary.append(promoted)
                self._stats.soft_rescued += 1

        # 4. Pure Traditional Foreground Blob Rescue (opt-in; enforces strong Sobel texture + motion persistence)
        if bg_ready and self.enable_blob_rescue and fg_clean is not None:
            fg_closed = cv2.morphologyEx(fg_clean, cv2.MORPH_CLOSE, self._kernel)
            unclaimed = fg_closed.copy()
            # Mask out all confirmed YOLO boxes so we only inspect truly missed objects
            for p in primary:
                px1 = max(0, int(p[0] * self._sx) - 1)
                py1 = max(0, int(p[1] * self._sy) - 1)
                px2 = min(self.work_w, int(math.ceil(p[2] * self._sx)) + 1)
                py2 = min(self.work_h, int(math.ceil(p[3] * self._sy)) + 1)
                unclaimed[py1:py2, px1:px2] = 0

            # Mask out sky above horizon
            if vp_y is not None and vp_y > 8.0:
                hy = max(0, min(self.work_h, int(vp_y * self._sy) + 1))
                unclaimed[:hy, :] = 0

            n_lbl, _labels, cc_stats, _centroids = cv2.connectedComponentsWithStats(unclaimed, connectivity=8)
            curr_blobs: list[tuple[float, float, float, float]] = []
            prev_blobs = self._prev_blobs[slot]

            if n_lbl > 1:
                # Cheap Sobel gradient magnitude for shadow rejection (flat shadows have low internal edges!)
                gx_s = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3)
                gy_s = cv2.Sobel(gray, cv2.CV_16S, 0, 1, ksize=3)
                edge_mag = (np.abs(gx_s) + np.abs(gy_s))

                for li in range(1, n_lbl):
                    area = int(cc_stats[li, cv2.CC_STAT_AREA])
                    if area < 14 or area > int(self.work_w * self.work_h * 0.28):
                        continue
                    bx = int(cc_stats[li, cv2.CC_STAT_LEFT])
                    by = int(cc_stats[li, cv2.CC_STAT_TOP])
                    bw = int(cc_stats[li, cv2.CC_STAT_WIDTH])
                    bh = int(cc_stats[li, cv2.CC_STAT_HEIGHT])
                    if bw < 4 or bh < 3:
                        continue
                    aspect = bw / float(max(1, bh))
                    if aspect < 0.35 or aspect > 4.2:
                        continue
                    # Reject flat cast shadows / lighting flicker with weak internal structure
                    mean_edge = float(np.mean(edge_mag[by : by + bh, bx : bx + bw]))
                    if mean_edge < 42.0:
                        continue

                    fx1, fy1 = bx * self._inv_sx, by * self._inv_sy
                    fx2, fy2 = (bx + bw) * self._inv_sx, (by + bh) * self._inv_sy

                    # Enforce BEV physical vehicle dimensions when calibrated
                    phys_w, dist_m = estimate_bev_physical_width(cal, fx1, fy1, fx2, fy2, self.anchor_y_ratio)
                    if phys_w is not None:
                        if phys_w < 1.25 or phys_w > 4.8:
                            continue
                        if dist_m is not None and (dist_m < 4.0 or dist_m > 175.0):
                            continue

                    cx, cy = bx + 0.5 * bw, by + 0.5 * bh
                    curr_blobs.append((cx, cy, float(bw), float(bh)))

                    # Require 2-frame persistence (matches a nearby blob in previous detect cycle!)
                    matched_prev = any(
                        math.hypot(cx - pcx, cy - pcy) <= max(10.0, 1.2 * max(bw, bh))
                        and 0.45 <= (bw / max(pbw, 1.0)) <= 2.2
                        for pcx, pcy, pbw, pbh in prev_blobs
                    )
                    if matched_prev:
                        est_cls = self.truck_class_id if (phys_w is not None and phys_w > 2.35) else self.car_class_id
                        cand = np.array([fx1, fy1, fx2, fy2, self.conf_threshold + 0.06, float(est_cls)], dtype=np.float32)
                        if not any(_box_iou_xyxy(cand, p) > 0.25 for p in primary):
                            primary.append(cand)
                            self._stats.blob_rescued += 1
                    else:
                        # Newly appearing unconfirmed blob -> hint slow-tier Transformer auditor if enabled!
                        self._audit_hints[slot] = time.perf_counter()

            self._prev_blobs[slot] = curr_blobs[:24]

        # 5. Detection-Gated Selective Background Update:
        # Mask out ALL confirmed vehicles so stopped red-light cars & parked cars NEVER fade into bg!
        update_mask = np.ones((self.work_h, self.work_w), dtype=bool)
        for p in primary:
            px1 = max(0, int(p[0] * self._sx) - 2)
            py1 = max(0, int(p[1] * self._sy) - 2)
            px2 = min(self.work_w, int(math.ceil(p[2] * self._sx)) + 2)
            py2 = min(self.work_h, int(math.ceil(p[3] * self._sy)) + 2)
            update_mask[py1:py2, px1:px2] = False
        # Fast initial convergence on first 15 frames, then gentle EMA
        alpha = 0.18 if self._warmup_frames[slot] < 15 else self.bg_alpha
        bg[update_mask] = (1.0 - alpha) * bg[update_mask] + alpha * gray_f[update_mask]

        return np.vstack(primary) if primary else np.empty((0, 6), dtype=np.float32)


class LowFreqTransformerAuditor:
    """Optional Slow-Fast low-frequency Transformer (e.g. RT-DETR) background auditor.

    Periodically inspects 1 stream at a time (prioritizing streams where HybridMotionVerifier
    detected a newly entering unconfirmed blob) without blocking the 30 FPS fast YOLO26s loop.
    Confirmed boxes are buffered briefly and merged into the fast loop so ByteTrack + YOLO26s
    continue tracking the vehicle at full 30 FPS.
    """

    def __init__(
        self,
        num_streams: int,
        *,
        model_path: str = "",
        device: str = "cpu",
        interval_s: float = 1.0,
        conf_threshold: float = 0.35,
        imgsz: int = 640,
        ttl_s: float = 0.5,
        detector_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> None:
        self.num_streams = max(1, int(num_streams))
        self.model_path = str(model_path)
        self.device = str(device or "cpu").lower()
        self.interval_s = max(0.1, float(interval_s))
        self.conf_threshold = float(conf_threshold)
        self.imgsz = int(imgsz)
        self.ttl_s = max(0.1, float(ttl_s))
        self._detector_fn = detector_fn
        self._model: Any = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._latest: dict[int, tuple[float, np.ndarray]] = {}
        self._rr_cursor = 0
        self.audits_completed = 0

    def _resolve_device(self) -> tuple[str, bool]:
        import torch

        if self.device == "cpu":
            return "cpu", False
        if self.device == "cuda" and torch.cuda.is_available():
            return "0", True
        if self.device == "auto" and torch.cuda.is_available():
            try:
                free_b, _tot_b = torch.cuda.mem_get_info()
                if free_b >= 1536 * 1024 * 1024:
                    return "0", True
            except Exception:
                pass
        return "cpu", False

    def _load_default_detector(self) -> Optional[Callable[[np.ndarray], np.ndarray]]:
        if not self.model_path:
            return None
        try:
            from ultralytics import RTDETR

            dev, use_half = self._resolve_device()
            model = RTDETR(self.model_path)
            self._model = model
            # Map COCO traffic classes to 5-class taxonomy when auditing with COCO RT-DETR
            coco_to_5 = {0: 0, 1: 4, 2: 1, 3: 4, 5: 2, 7: 3}

            def _infer(frame_bgr: np.ndarray) -> np.ndarray:
                res = model.predict(
                    frame_bgr,
                    imgsz=self.imgsz,
                    conf=self.conf_threshold,
                    device=dev,
                    half=use_half,
                    verbose=False,
                )[0]
                if res.boxes is None or len(res.boxes) == 0:
                    return np.empty((0, 6), dtype=np.float32)
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                clss = res.boxes.cls.cpu().numpy().astype(int)
                is_coco = len(getattr(model, "names", {})) >= 80
                rows = []
                for b, cf, cl in zip(xyxy, confs, clss):
                    if is_coco:
                        if cl not in coco_to_5:
                            continue
                        cl = coco_to_5[cl]
                    rows.append([float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(cf), float(cl)])
                return np.asarray(rows, dtype=np.float32) if rows else np.empty((0, 6), dtype=np.float32)

            logger.info(
                "LowFreqTransformerAuditor loaded RT-DETR model=%s on device=%s (half=%s)",
                self.model_path, dev, use_half,
            )
            return _infer
        except Exception:
            logger.exception("Failed to load LowFreqTransformerAuditor model: %s", self.model_path)
            return None

    def start(
        self,
        frame_getter: Callable[[int], Optional[np.ndarray]],
        priority_slot_getter: Optional[Callable[[], Optional[int]]] = None,
    ) -> None:
        if self._detector_fn is None:
            self._detector_fn = self._load_default_detector()
        if self._detector_fn is None:
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run,
            args=(frame_getter, priority_slot_getter),
            name="yolobase-transformer-audit",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def consume_slot_dets(self, slot: int) -> Optional[np.ndarray]:
        """Pop fresh Transformer audit boxes for `slot` if within TTL."""
        now = time.perf_counter()
        with self._lock:
            entry = self._latest.pop(slot, None)
        if entry is None or (now - entry[0]) > self.ttl_s:
            return None
        return entry[1]

    def _run(
        self,
        frame_getter: Callable[[int], Optional[np.ndarray]],
        priority_slot_getter: Optional[Callable[[], Optional[int]]],
    ) -> None:
        while not self._stop.is_set():
            slot = priority_slot_getter() if priority_slot_getter is not None else None
            if slot is None:
                slot = self._rr_cursor % self.num_streams
                self._rr_cursor += 1
            try:
                frame = frame_getter(slot)
                if frame is not None and self._detector_fn is not None:
                    dets = self._detector_fn(frame)
                    if dets is not None and len(dets) > 0:
                        with self._lock:
                            self._latest[slot] = (time.perf_counter(), dets)
                    self.audits_completed += 1
            except Exception:
                logger.exception("LowFreqTransformerAuditor failed on slot=%d", slot)
            self._stop.wait(self.interval_s)
