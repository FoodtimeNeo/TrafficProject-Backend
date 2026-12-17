"""Streaming conflict-episode state for the real-time risk index."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Iterable

from .core import (
    RiskConfig,
    is_dangerous,
    risk_level,
    risk_score_from_conflicts,
    surrogate_metrics,
)

_PEDESTRIAN_NAMES = {"person", "pedestrian", "pedestrians", "human"}


def _attr(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


@dataclass(slots=True)
class _TrackState:
    velocity_mps: float
    class_name: str
    first_seen_s: float
    last_seen_s: float


@dataclass(slots=True)
class ConflictRecord:
    follower_id: int
    leader_id: int
    first_seen_s: float
    last_danger_s: float
    min_ttc_s: float
    max_drac_mps2: float
    closing_speed_mps: float
    space_headway_m: float
    samples: int = 1


@dataclass(slots=True)
class StreamRiskState:
    stream_id: str
    tracks: dict[int, _TrackState] = field(default_factory=dict)
    conflicts: dict[tuple[int, int], ConflictRecord] = field(default_factory=dict)
    history: deque[tuple[float, float]] = field(default_factory=deque)
    last_frame_s: float | None = None
    last_update_wall_s: float | None = None
    last_history_s: float | None = None
    frame_count: int = 0
    latest: dict[str, Any] = field(default_factory=dict)


class RealtimeRiskEngine:
    """Compute surrogate-safety risk from tracker outputs.

    The engine is deliberately not a probability model.  The output is a
    relative conflict-risk index in [0, 1], with a documented physical meaning
    and a reference calibration from real NGSIM trajectories (or from a
    supplied calibration file).
    """

    def __init__(self, config: RiskConfig | None = None, stale_after_s: float = 30.0) -> None:
        self.config = config or RiskConfig.load()
        self.stale_after_s = float(stale_after_s)
        self._streams: dict[str, StreamRiskState] = {}
        self._lock = threading.RLock()

    def reset(self, stream_ids: Iterable[str] | None = None) -> None:
        with self._lock:
            if stream_ids is None:
                self._streams.clear()
            else:
                for stream_id in stream_ids:
                    self._streams.pop(str(stream_id), None)

    def update_stream(self, stream_id: str, timestamp_s: float, objects: Iterable[Any]) -> dict[str, Any]:
        """Ingest one frame and return the updated stream risk snapshot."""

        stream_id = str(stream_id)
        timestamp = float(timestamp_s)
        objects = list(objects or ())
        with self._lock:
            state = self._streams.get(stream_id)
            if state is None:
                state = StreamRiskState(stream_id=stream_id)
                self._streams[stream_id] = state
            self._update_locked(state, timestamp, objects)
            return self._snapshot_locked(state)

    def _update_locked(self, state: StreamRiskState, timestamp: float, objects: list[Any]) -> None:
        cfg = self.config
        thresholds = cfg.thresholds
        current: dict[int, _TrackState] = {}

        for obj in objects:
            track_id_raw = _attr(obj, "track_id", -1)
            try:
                track_id = int(track_id_raw)
            except (TypeError, ValueError):
                continue
            if track_id <= 0:
                continue
            velocity = _attr(obj, "velocity_mps", 0.0)
            if velocity is None:
                velocity = float(_attr(obj, "speed_kmh", 0.0) or 0.0) / 3.6
            try:
                velocity = float(velocity)
            except (TypeError, ValueError):
                velocity = 0.0
            class_name = str(_attr(obj, "class_name", "") or "")
            previous = state.tracks.get(track_id)
            first_seen = previous.first_seen_s if previous is not None else timestamp
            age = _TrackState(
                velocity_mps=velocity,
                class_name=class_name,
                first_seen_s=first_seen,
                last_seen_s=timestamp,
            )
            state.tracks[track_id] = age
            current[track_id] = age

        # Remove tracks that disappeared.  Keeping a few seconds is useful for
        # noisy detections, but tracks must not be reused as leaders forever.
        track_ttl = max(2.0, thresholds.min_track_age_s + 1.5)
        stale_tracks = [tid for tid, st in state.tracks.items() if timestamp - st.last_seen_s > track_ttl]
        for tid in stale_tracks:
            state.tracks.pop(tid, None)

        for obj in objects:
            track_id_raw = _attr(obj, "track_id", -1)
            try:
                follower_id = int(track_id_raw)
            except (TypeError, ValueError):
                continue
            if follower_id <= 0:
                continue
            follower = current.get(follower_id)
            if follower is None or follower.class_name.lower() in _PEDESTRIAN_NAMES:
                continue
            preceding_raw = _attr(obj, "preceding_id", -1)
            try:
                leader_id = int(preceding_raw)
            except (TypeError, ValueError):
                continue
            if leader_id <= 0 or leader_id == follower_id:
                continue
            leader = current.get(leader_id)
            if leader is None:
                leader = state.tracks.get(leader_id)
                if leader is not None and timestamp - leader.last_seen_s > 1.0:
                    leader = None
            if leader is None or leader.class_name.lower() in _PEDESTRIAN_NAMES:
                continue
            if timestamp - follower.first_seen_s < thresholds.min_track_age_s:
                continue
            if timestamp - leader.first_seen_s < thresholds.min_track_age_s:
                continue
            headway = _attr(obj, "space_headway_m", 0.0)
            try:
                headway = float(headway or 0.0)
            except (TypeError, ValueError):
                continue
            metrics = surrogate_metrics(
                follower_id=follower_id,
                leader_id=leader_id,
                follower_speed_mps=follower.velocity_mps,
                leader_speed_mps=leader.velocity_mps,
                space_headway_m=headway,
                thresholds=thresholds,
            )
            if metrics is None or not is_dangerous(metrics, thresholds):
                continue

            pair = (follower_id, leader_id)
            record = state.conflicts.get(pair)
            if record is None:
                state.conflicts[pair] = ConflictRecord(
                    follower_id=follower_id,
                    leader_id=leader_id,
                    first_seen_s=timestamp,
                    last_danger_s=timestamp,
                    min_ttc_s=metrics.ttc_s,
                    max_drac_mps2=metrics.drac_mps2,
                    closing_speed_mps=metrics.closing_speed_mps,
                    space_headway_m=metrics.space_headway_m,
                )
            else:
                record.last_danger_s = timestamp
                record.min_ttc_s = min(record.min_ttc_s, metrics.ttc_s)
                record.max_drac_mps2 = max(record.max_drac_mps2, metrics.drac_mps2)
                record.closing_speed_mps = metrics.closing_speed_mps
                record.space_headway_m = metrics.space_headway_m
                record.samples += 1

        # Keep only conflict records that can still affect the current window.
        stale_conflicts = [
            pair for pair, rec in state.conflicts.items() if timestamp - rec.last_danger_s > cfg.window.duration_s + 1.0
        ]
        for pair in stale_conflicts:
            state.conflicts.pop(pair, None)

        window_conflicts = [
            rec for rec in state.conflicts.values() if timestamp - rec.last_danger_s <= cfg.window.duration_s
        ]
        conflict_count = len(window_conflicts)
        score = risk_score_from_conflicts(conflict_count, cfg.window)

        state.last_frame_s = timestamp
        state.frame_count += 1
        state.last_update_wall_s = time.time()
        score_value = float(score)
        if state.last_history_s is None or timestamp - state.last_history_s >= cfg.window.step_s:
            state.history.append((timestamp, score_value))
            state.last_history_s = timestamp
        while state.history and timestamp - state.history[0][0] > max(3600.0, cfg.window.duration_s * 4):
            state.history.popleft()

        top_conflicts = sorted(
            window_conflicts,
            key=lambda rec: (rec.min_ttc_s, -rec.max_drac_mps2, rec.follower_id, rec.leader_id),
        )[:8]
        state.latest = {
            "stream_id": state.stream_id,
            "risk_score": round(score_value, 4),
            "risk_level": risk_level(score_value, cfg),
            "conflict_count": conflict_count,
            "active_conflict_count": sum(
                1 for rec in window_conflicts if timestamp - rec.last_danger_s <= max(2.0, thresholds.min_track_age_s)
            ),
            "window_sec": cfg.window.duration_s,
            "step_sec": cfg.window.step_s,
            "min_ttc_s": round(min(rec.min_ttc_s for rec in window_conflicts), 3) if window_conflicts else None,
            "max_drac_mps2": round(max(rec.max_drac_mps2 for rec in window_conflicts), 3) if window_conflicts else None,
            "track_count": len(state.tracks),
            "conflicts": [
                {
                    "follower_id": rec.follower_id,
                    "leader_id": rec.leader_id,
                    "ttc_s": round(rec.min_ttc_s, 3),
                    "drac_mps2": round(rec.max_drac_mps2, 3),
                    "closing_speed_mps": round(rec.closing_speed_mps, 3),
                    "space_headway_m": round(rec.space_headway_m, 2),
                    "last_seen_s": round(timestamp - rec.last_danger_s, 2),
                    "samples": rec.samples,
                }
                for rec in top_conflicts
            ],
            "timestamp_s": timestamp,
            "updated_wall_s": state.last_update_wall_s,
            "stale": False,
            "calibration_version": cfg.version,
            "definition": "surrogate_safety_conflict_risk",
            "source": cfg.source,
        }

    def _snapshot_locked(self, state: StreamRiskState) -> dict[str, Any]:
        payload = dict(state.latest)
        wall = state.last_update_wall_s
        payload["stale"] = wall is None or (time.time() - wall) > self.stale_after_s
        return payload

    def get_stream_risk(self, stream_id: str) -> dict[str, Any] | None:
        with self._lock:
            state = self._streams.get(str(stream_id))
            if state is None:
                return None
            return self._snapshot_locked(state)

    def get_all_risks(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {sid: self._snapshot_locked(state) for sid, state in self._streams.items()}

    def get_reference(self) -> dict[str, Any]:
        cfg = self.config
        return {
            "version": cfg.version,
            "method": "surrogate_safety_conflict_episode_index",
            "thresholds": {
                "ttc_s": cfg.thresholds.ttc_s,
                "drac_mps2": cfg.thresholds.drac_mps2,
                "min_closing_speed_mps": cfg.thresholds.min_closing_speed_mps,
                "min_space_headway_m": cfg.thresholds.min_space_headway_m,
            },
            "window": {
                "duration_s": cfg.window.duration_s,
                "step_s": cfg.window.step_s,
                "risk_scale": cfg.window.risk_scale,
                "calibration_quantile": cfg.window.quantile,
                "quantile_risk": cfg.window.quantile_risk,
            },
            "risk_ranges": {
                "normal": [0.0, cfg.normal_max],
                "busy": [cfg.normal_max, cfg.busy_max],
                "risk": [cfg.busy_max, cfg.risk_max],
                "danger": [cfg.risk_max, 1.0],
            },
            "source": cfg.source,
            "calibration": cfg.calibration,
        }

    def get_snapshot(self) -> dict[str, Any]:
        return {"streams": self.get_all_risks(), "reference": self.get_reference()}
