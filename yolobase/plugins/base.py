"""Extensible plugin interface for downstream YOLO business logic.

To build a new project on top of YoLoEx (e.g., PPE safety detection, industrial defect
inspection, retail analytics, or traffic LSTM risk prediction), implement `BasePlugin`
and register it with `YoloPipeline` — no changes to ingest, GPU inference, or tracking needed.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(slots=True)
class TrackedObject:
    track_id: int
    class_id: int
    class_name: str
    bbox: list[float]         # [x1, y1, x2, y2] in original frame pixels
    confidence: float
    speed_kmh: float = 0.0
    velocity_mps: float = 0.0
    acceleration_mps2: float = 0.0
    section_id: int = 0
    preceding_id: int = -1
    space_headway_m: float = 0.0
    cuboid_2d: list[list[float]] | None = None  # optional 8-pt fitted 3D perspective wireframe [b0..b3, t0..t3]
    world_x: float | None = None                # pure-vision BEV-projected ground X (meters)
    world_z: float | None = None                # pure-vision BEV-projected ground Z (meters, y_bp = -world_z)


@dataclass(slots=True)
class StreamFrameResult:
    """Standard per-stream output emitted on every processed frame."""

    slot_idx: int
    stream_id: str
    frame_id: int
    timestamp_s: float
    timestamp_ms: int
    objects: list[TrackedObject]
    vehicle_count: int
    entry_count: int
    exit_count: int
    flow_per_min: float
    avg_speed_kmh: float
    max_speed_kmh: float
    frame_width: int = 0
    frame_height: int = 0
    extras: dict[str, Any] = field(default_factory=dict)


class BasePlugin(abc.ABC):
    """Base hook for consuming tracked & kinematic frame outputs."""

    name: str = "base"

    def on_start(self, stream_ids: list[str]) -> None:
        """Called when the pipeline starts or reconfigures."""

    def on_stop(self) -> None:
        """Called when the pipeline stops."""

    @abc.abstractmethod
    def on_batch_results(self, results: list[StreamFrameResult]) -> None:
        """Consume a batch of processed stream results (must be fast / non-blocking)."""

    def get_snapshot(self) -> dict[str, Any]:
        """Return plugin-specific metrics for API / dashboard inspection."""
        return {}
