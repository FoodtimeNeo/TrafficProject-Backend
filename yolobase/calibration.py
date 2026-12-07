"""Camera calibration and Bird's-Eye-View (BEV) homography utilities.

Supports three calibration sources:
  1. Direct 3x3 pixel-to-ground homography matrix (`bev_matrix`, 9 floats).
  2. Four or more 2D-image <-> 2D-ground-meter correspondences (`image_points` / `ground_points`),
     standard for real-world CCTV deployments.
  3. 3D pinhole camera parameters (`position`, `look_at`, `vfov_deg` or `hfov_deg` + `fov_scale`,
     `ground_y`), including native import of TrafficProject-Sandbox `road_network.json` files
     with automatic frustum-median road elevation estimation.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import yaml


@dataclass(slots=True)
class CameraCalibration:
    """Resolved per-stream geometric calibration ready for NativeStreamEngine."""

    stream_id: str
    bev_matrix: np.ndarray | None = None  # float32 (3, 3): pixel (u, v, 1) -> ground meters (X, Z, w)
    vp_y: float | None = None             # horizon line y-coordinate in pixels
    ground_y: float = 0.0                 # reference ground plane elevation (meters)


def compute_bev_from_camera_3d(
    position: Sequence[float],
    look_at: Sequence[float],
    width: int,
    height: int,
    *,
    vfov_deg: float | None = None,
    hfov_deg: float | None = None,
    fov_scale: float = 1.0,
    ground_y: float = 0.0,
    up_axis: Sequence[float] = (0.0, 1.0, 0.0),
) -> tuple[np.ndarray, float]:
    """Compute exact 3x3 pixel -> ground-plane (X, Z) homography and horizon vp_y.

    Uses right-handed Y-up camera conventions matching Godot 4 Camera3D
    (`keep_aspect = KEEP_HEIGHT`, where `vfov_deg = hfov_deg * fov_scale` when
    Godot stores `cam.fov = hfov_deg * 0.62`).

    When only `hfov_deg` is provided with `fov_scale == 1.0`, computes the true
    vertical FOV from aspect ratio: `2 * atan(tan(hfov/2) * height / width)`.
    When `fov_scale != 1.0` (e.g. `0.62`), interprets `vfov_deg = hfov_deg * fov_scale`.
    """
    w_img = float(max(1, int(width)))
    h_img = float(max(1, int(height)))

    pos = np.asarray(position, dtype=np.float64).reshape(3)
    tgt = np.asarray(look_at, dtype=np.float64).reshape(3)
    up_w = np.asarray(up_axis, dtype=np.float64).reshape(3)

    fwd = tgt - pos
    fwd_norm = float(np.linalg.norm(fwd))
    if fwd_norm < 1e-9:
        raise ValueError("camera position and look_at cannot coincide")
    fwd /= fwd_norm

    right = np.cross(fwd, up_w)
    r_norm = float(np.linalg.norm(right))
    if r_norm < 1e-9:
        raise ValueError("camera viewing axis cannot be parallel to up_axis")
    right /= r_norm
    up = np.cross(right, fwd)

    if vfov_deg is not None:
        v_deg = float(vfov_deg)
    elif hfov_deg is not None:
        if abs(fov_scale - 1.0) > 1e-6:
            v_deg = float(hfov_deg) * float(fov_scale)
        else:
            half_h = math.tan(math.radians(float(hfov_deg)) * 0.5)
            v_deg = math.degrees(2.0 * math.atan(half_h * (h_img / w_img)))
    else:
        v_deg = 40.0

    v_deg = max(5.0, min(150.0, v_deg))
    fy = (h_img * 0.5) / math.tan(math.radians(v_deg) * 0.5)
    fx = fy

    # Ray direction in world coordinates: d(u_px, v_px) = M @ [u_px, v_px, 1]^T
    M = np.zeros((3, 3), dtype=np.float64)
    M[:, 0] = right / fx
    M[:, 1] = -up / fy
    M[:, 2] = fwd - (w_img * 0.5 / fx) * right + (h_img * 0.5 / fy) * up

    # Intersect ray P(s) = pos + s * d with horizontal plane Y = ground_y
    dy_plane = float(ground_y) - pos[1]
    H_mat = np.zeros((3, 3), dtype=np.float64)
    H_mat[0, :] = pos[0] * M[1, :] + dy_plane * M[0, :]
    H_mat[1, :] = pos[2] * M[1, :] + dy_plane * M[2, :]
    H_mat[2, :] = M[1, :]

    row2_norm = float(np.linalg.norm(H_mat[2, :]))
    if row2_norm > 1e-12:
        H_mat /= row2_norm

    # Horizon (vanishing line) y-coordinate for horizontal forward ray
    horiz = np.array([fwd[0], 0.0, fwd[2]], dtype=np.float64)
    h_norm = float(np.linalg.norm(horiz))
    vp_y = 0.0
    if h_norm > 1e-6:
        horiz /= h_norm
        zc = float(np.dot(horiz, fwd))
        if zc > 1e-6:
            yc = float(np.dot(horiz, up))
            vp_y = float(h_img * 0.5 - fy * (yc / zc))

    return H_mat.astype(np.float32), vp_y


def compute_bev_from_correspondences(
    image_points: Sequence[Sequence[float]],
    ground_points: Sequence[Sequence[float]],
) -> np.ndarray:
    """Compute 3x3 pixel -> ground-meter homography from >=4 point correspondences."""
    src = np.asarray(image_points, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(ground_points, dtype=np.float64).reshape(-1, 2)
    if len(src) < 4 or len(src) != len(dst):
        raise ValueError("Need at least 4 matching (image_points, ground_points) pairs")
    H_mat, _ = cv2.findHomography(src, dst, method=0)
    if H_mat is None:
        raise ValueError("Degenerate correspondences: could not estimate homography")
    return H_mat.astype(np.float32)


def _rescale_homography(H_mat: np.ndarray, src_w: int, src_h: int, dst_w: int, dst_h: int) -> np.ndarray:
    """Adapt a homography calibrated at (src_w, src_h) to frames sized (dst_w, dst_h)."""
    if src_w <= 0 or src_h <= 0 or (src_w == dst_w and src_h == dst_h):
        return H_mat.astype(np.float32)
    sx = float(src_w) / float(max(1, dst_w))
    sy = float(src_h) / float(max(1, dst_h))
    S = np.diag([sx, sy, 1.0])
    return (H_mat.astype(np.float64) @ S).astype(np.float32)


def _estimate_frustum_road_y(
    cam: Mapping[str, Any],
    road_pts: np.ndarray,
    width: int,
    height: int,
    *,
    fov_scale: float = 0.62,
    min_depth_m: float = 15.0,
    max_depth_m: float = 180.0,
) -> float:
    """Estimate representative road surface elevation inside camera frustum."""
    if len(road_pts) == 0:
        return 0.0
    pos = np.asarray(cam["position"], dtype=np.float64)
    tgt = np.asarray(cam["look_at"], dtype=np.float64)
    vfov = float(cam.get("vfov_deg", float(cam.get("hfov_deg", 62.0)) * fov_scale))
    fwd = tgt - pos
    fwd /= max(float(np.linalg.norm(fwd)), 1e-9)
    right = np.cross(fwd, np.array([0.0, 1.0, 0.0], dtype=np.float64))
    right /= max(float(np.linalg.norm(right)), 1e-9)
    up = np.cross(right, fwd)
    fy = (height * 0.5) / math.tan(math.radians(max(5.0, min(150.0, vfov))) * 0.5)

    rel = road_pts - pos[None, :]
    xc = rel @ right
    yc = rel @ up
    zc = rel @ fwd
    ok = (zc >= min_depth_m) & (zc <= max_depth_m)
    if not np.any(ok):
        return 0.0
    safe_z = np.where(ok, zc, 1.0)
    u_px = width * 0.5 + fy * (xc / safe_z)
    v_px = height * 0.5 - fy * (yc / safe_z)
    vis = ok & (u_px >= 0.0) & (u_px < width) & (v_px >= 0.0) & (v_px < height)
    if not np.any(vis):
        return 0.0
    return float(np.median(road_pts[vis, 1]))


def _densify_road_points(roads: Sequence[Mapping[str, Any]], step_m: float = 5.0) -> np.ndarray:
    pts_out: list[np.ndarray] = []
    for road in roads:
        raw = road.get("points") or []
        if len(raw) < 2:
            continue
        arr = np.asarray(raw, dtype=np.float64)
        for i in range(len(arr) - 1):
            p0, p1 = arr[i], arr[i + 1]
            dist = float(np.linalg.norm(p1 - p0))
            n_seg = max(1, int(dist / step_m))
            for k in range(n_seg):
                pts_out.append(p0 + (k / n_seg) * (p1 - p0))
    return np.asarray(pts_out, dtype=np.float64) if pts_out else np.empty((0, 3), dtype=np.float64)


def resolve_camera_calibration(
    stream_id: str,
    spec: Mapping[str, Any],
    frame_w: int,
    frame_h: int,
    *,
    default_fov_scale: float = 1.0,
) -> CameraCalibration | None:
    """Build a CameraCalibration from a single dict specification."""
    if not spec:
        return None

    # 1. Explicit 3x3 BEV matrix
    raw_bev = spec.get("bev_matrix")
    if raw_bev is not None:
        arr = np.asarray(raw_bev, dtype=np.float32).reshape(3, 3)
        cal_w = int(spec.get("calib_width", frame_w))
        cal_h = int(spec.get("calib_height", frame_h))
        arr = _rescale_homography(arr, cal_w, cal_h, frame_w, frame_h)
        vp = spec.get("vp_y")
        vp_scaled = float(vp) * (frame_h / max(1, cal_h)) if vp is not None else None
        return CameraCalibration(stream_id=stream_id, bev_matrix=arr, vp_y=vp_scaled)

    # 2. 4+ point ground correspondences
    if spec.get("image_points") and spec.get("ground_points"):
        arr = compute_bev_from_correspondences(spec["image_points"], spec["ground_points"])
        cal_w = int(spec.get("calib_width", frame_w))
        cal_h = int(spec.get("calib_height", frame_h))
        arr = _rescale_homography(arr, cal_w, cal_h, frame_w, frame_h)
        vp = spec.get("vp_y")
        vp_scaled = float(vp) * (frame_h / max(1, cal_h)) if vp is not None else None
        return CameraCalibration(stream_id=stream_id, bev_matrix=arr, vp_y=vp_scaled)

    # 3. 3D pinhole camera parameters (either nested under camera_3d or top-level)
    cam3d = spec.get("camera_3d") if isinstance(spec.get("camera_3d"), Mapping) else spec
    if cam3d.get("position") is not None and cam3d.get("look_at") is not None:
        ground_y = float(cam3d.get("ground_y", 0.0))
        fov_scale = float(cam3d.get("fov_scale", default_fov_scale))
        H_mat, vp_y = compute_bev_from_camera_3d(
            cam3d["position"],
            cam3d["look_at"],
            frame_w,
            frame_h,
            vfov_deg=cam3d.get("vfov_deg"),
            hfov_deg=cam3d.get("hfov_deg"),
            fov_scale=fov_scale,
            ground_y=ground_y,
        )
        return CameraCalibration(stream_id=stream_id, bev_matrix=H_mat, vp_y=vp_y, ground_y=ground_y)

    # 4. Vanishing-point-only calibration
    if spec.get("vp_y") is not None:
        cal_h = int(spec.get("calib_height", frame_h))
        vp_scaled = float(spec["vp_y"]) * (frame_h / max(1, cal_h))
        return CameraCalibration(stream_id=stream_id, bev_matrix=None, vp_y=vp_scaled)

    return None


def load_calibrations_from_file(
    path: Path | str,
    frame_w: int,
    frame_h: int,
) -> dict[str, CameraCalibration]:
    """Load per-stream BEV calibrations from a JSON/YAML calibration file or Sandbox road_network.json."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Calibration file not found: {file_path}")

    text = file_path.read_text(encoding="utf-8")
    data = json.loads(text) if file_path.suffix.lower() == ".json" else (yaml.safe_load(text) or {})
    if not isinstance(data, Mapping):
        return {}

    result: dict[str, CameraCalibration] = {}

    # Format A: Sandbox road_network.json (contains "cameras" list and optionally "roads")
    if isinstance(data.get("cameras"), list):
        default_fov_scale = float(data.get("fov_scale", 0.62 if "roads" in data else 1.0))
        road_pts = _densify_road_points(data["roads"]) if isinstance(data.get("roads"), list) else np.empty((0, 3))
        for cam in data["cameras"]:
            if not isinstance(cam, Mapping) or "id" not in cam:
                continue
            cid = str(cam["id"])
            cam_copy = dict(cam)
            if "ground_y" not in cam_copy and len(road_pts) > 0:
                cam_copy["ground_y"] = round(
                    _estimate_frustum_road_y(cam_copy, road_pts, frame_w, frame_h, fov_scale=default_fov_scale),
                    3,
                )
            cal = resolve_camera_calibration(
                cid, cam_copy, frame_w, frame_h, default_fov_scale=default_fov_scale
            )
            if cal is not None:
                result[cid] = cal
        return result

    # Format B: Map under "streams" or top-level {stream_id: {...}}
    streams_map = data.get("streams") if isinstance(data.get("streams"), Mapping) else data
    default_fov_scale = float(data.get("fov_scale", 1.0))
    for sid, spec in streams_map.items():
        if not isinstance(spec, Mapping):
            continue
        cal = resolve_camera_calibration(
            str(sid), spec, frame_w, frame_h, default_fov_scale=default_fov_scale
        )
        if cal is not None:
            result[str(sid)] = cal
    return result
