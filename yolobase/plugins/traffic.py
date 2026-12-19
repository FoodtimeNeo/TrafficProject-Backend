"""Built-in TrafficAnalyticsPlugin preserving downstream risk-feature contracts.

Emits:
  - 8-field `enriched` records compatible with SummerProject2026's TrafficFeatureExtractor (LSTM):
    (track_id, frame_id, timestamp_ms, section_id, velocity, acceleration, preceding_id, space_headway)
  - 15-minute rolling unique track_id cumulative count & weighted avg speed for legacy risk features
  - Real-time per-camera snapshot for SSE / WebSocket consumers
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any

from yolobase.plugins.base import BasePlugin, StreamFrameResult

PREDICTION_WINDOW_SECONDS = 15 * 60
SAMPLE_INTERVAL_SECONDS = 5.0


class TrafficAnalyticsPlugin(BasePlugin):
    name = "traffic_analytics"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest: dict[str, dict[str, Any]] = {}
        self._latest_enriched: dict[str, list[dict[str, Any]]] = {}
        self._window_tracks: dict[str, dict[int, float]] = {}
        self._speed_samples: dict[str, deque[tuple[float, float, int]]] = {}
        self._last_sample: dict[str, float] = {}

    def on_start(self, stream_ids: list[str]) -> None:
        with self._lock:
            self._latest.clear()
            self._latest_enriched.clear()
            self._window_tracks.clear()
            self._speed_samples.clear()
            self._last_sample.clear()

    def on_batch_results(self, results: list[StreamFrameResult]) -> None:
        now = time.time()
        cutoff = now - PREDICTION_WINDOW_SECONDS
        with self._lock:
            for r in results:
                cid = r.stream_id
                fw, fh = int(r.frame_width), int(r.frame_height)
                boxes = []
                for o in r.objects:
                    item: dict[str, Any] = {
                        "track_id": o.track_id,
                        "class_id": o.class_id,
                        "class_name": o.class_name,
                        "confidence": round(o.confidence, 3),
                        "bbox": [round(v, 1) for v in o.bbox],
                        "speed": round(o.speed_kmh, 1),
                        "accel": round(o.acceleration_mps2, 2),
                    }
                    if fw > 0 and fh > 0:
                        item["bbox_norm"] = [
                            round(o.bbox[0] / fw, 4),
                            round(o.bbox[1] / fh, 4),
                            round(o.bbox[2] / fw, 4),
                            round(o.bbox[3] / fh, 4),
                        ]
                    if o.cuboid_2d is not None:
                        item["cuboid_2d"] = o.cuboid_2d
                    if o.world_x is not None and o.world_z is not None:
                        item["world_x"] = round(o.world_x, 2)
                        item["world_z"] = round(o.world_z, 2)
                    boxes.append(item)
                enriched = [
                    {
                        "track_id": o.track_id,
                        "frame_id": r.frame_id,
                        "timestamp_ms": r.timestamp_ms,
                        "section_id": o.section_id,
                        "velocity": round(o.velocity_mps, 3),
                        "acceleration": round(o.acceleration_mps2, 3),
                        "preceding_id": o.preceding_id,
                        "space_headway": round(o.space_headway_m, 2),
                    }
                    for o in r.objects
                ]
                cls_counts: dict[str, int] = {}
                for o in r.objects:
                    cls_counts[o.class_name] = cls_counts.get(o.class_name, 0) + 1
                self._latest[cid] = {
                    "stream_id": cid,
                    "frame_id": r.frame_id,
                    "timestamp_ms": r.timestamp_ms,
                    "updated_wall_s": now,
                    "frame_width": fw,
                    "frame_height": fh,
                    "vehicle_count": r.vehicle_count,
                    "class_counts": cls_counts,
                    "entry_count": r.entry_count,
                    "exit_count": r.exit_count,
                    "flow_per_min": round(r.flow_per_min, 1),
                    "avg_speed_kmh": round(r.avg_speed_kmh, 1),
                    "max_speed_kmh": round(r.max_speed_kmh, 1),
                    "boxes": boxes,
                }
                self._latest_enriched[cid] = enriched

                # 15-min rolling tracks for legacy cumulative count
                tmap = self._window_tracks.setdefault(cid, {})
                for o in r.objects:
                    if o.track_id > 0:
                        tmap[o.track_id] = now
                if len(tmap) > 500:
                    stale = [tid for tid, t in tmap.items() if t < cutoff]
                    for tid in stale:
                        del tmap[tid]

                # 5s speed sampling
                if now - self._last_sample.get(cid, 0.0) >= SAMPLE_INTERVAL_SECONDS:
                    q = self._speed_samples.setdefault(cid, deque())
                    q.append((now, r.avg_speed_kmh, r.vehicle_count))
                    while q and q[0][0] < cutoff:
                        q.popleft()
                    self._last_sample[cid] = now

    def get_stream_boxes(self, stream_id: str) -> dict[str, Any] | None:
        with self._lock:
            return self._latest.get(stream_id)

    def get_enriched_for_lstm(self, stream_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._latest_enriched.get(stream_id, ()))

    def get_prediction_window(self, stream_id: str) -> dict[str, Any]:
        now = time.time()
        cutoff = now - PREDICTION_WINDOW_SECONDS
        with self._lock:
            tmap = self._window_tracks.get(stream_id, {})
            cum_cnt = sum(1 for t in tmap.values() if t >= cutoff)
            samples = [s for s in self._speed_samples.get(stream_id, ()) if s[0] >= cutoff and s[1] > 0 and s[2] > 0]
            w_sum = sum(s[2] for s in samples)
            avg_spd = sum(s[1] * s[2] for s in samples) / w_sum if w_sum > 0 else 0.0
            return {
                "cumulative_vehicle_count": cum_cnt,
                "avg_speed_kmh": round(avg_spd, 2),
                "sample_count": len(samples),
            }

    def get_all_vehicles(self, max_age_s: float = 3.0) -> list[dict[str, Any]]:
        """Return latest pure-vision BEV-projected tracked vehicles across all active streams."""
        cutoff = time.time() - max_age_s
        out: list[dict[str, Any]] = []
        with self._lock:
            for cid, snap in self._latest.items():
                if float(snap.get("updated_wall_s", 0.0)) < cutoff:
                    continue
                for b in snap.get("boxes", ()):
                    wx = b.get("world_x")
                    wz = b.get("world_z")
                    if wx is None or wz is None:
                        continue
                    cname = str(b.get("class_name", "car")).lower()
                    if cname == "person":
                        continue
                    spd = float(b.get("speed", 0.0))
                    out.append(
                        {
                            "id": int(b.get("track_id", 0)),
                            "stream_id": cid,
                            "type": cname,
                            "x": float(wx),
                            "y_bp": round(-float(wz), 2),
                            "speed_kmh": spd,
                            "anomaly": False,
                        }
                    )
        return out

    def get_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                cid: {
                    "frame_id": d["frame_id"],
                    "vehicle_count": d["vehicle_count"],
                    "flow_per_min": d["flow_per_min"],
                    "avg_speed_kmh": d["avg_speed_kmh"],
                    "boxes_count": len(d["boxes"]),
                }
                for cid, d in self._latest.items()
            }
