"""Abstract FrameSource interface and stream health metadata."""

from __future__ import annotations

import abc
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Union

import numpy as np

if TYPE_CHECKING:
    from torch import Tensor

FrameCallback = Callable[[int, Union[np.ndarray, "Tensor"], int, float], None]


@dataclass
class StreamStatus:
    slot_idx: int
    stream_id: str
    name: str
    source_type: str
    state: str = "stopped"  # connecting | online | reconnecting | offline | stopped
    source_fps: float = 0.0
    frames_read: int = 0
    frames_produced: int = 0
    frames_rate_limited: int = 0
    reconnect_count: int = 0
    last_frame_at: float = 0.0


class BaseFrameSource(abc.ABC):
    """Publishes a frame, its monotonic timestamp and sequence number to a hub slot."""

    def __init__(self, slot_idx: int, stream_id: str, name: str, width: int, height: int, target_fps: int):
        self.slot_idx = slot_idx
        self.stream_id = stream_id
        self.name = name or stream_id
        self.width = width
        self.height = height
        self.target_fps = max(1, target_fps)
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._status = StreamStatus(
            slot_idx=slot_idx,
            stream_id=stream_id,
            name=self.name,
            source_type=self.source_type,
        )
        self._win_start = time.perf_counter()
        self._win_frames = 0

    @property
    @abc.abstractmethod
    def source_type(self) -> str:
        """Identifier such as 'synthetic_traffic', 'rtsp', or 'video_file'."""

    @abc.abstractmethod
    def start(self, on_frame: FrameCallback) -> None:
        """Start producing frames asynchronously."""

    @abc.abstractmethod
    def stop(self) -> None:
        """Stop producing frames and release resources."""

    def request_stop(self) -> None:
        self._stop_event.set()

    def _record_produced(self, now: float) -> None:
        with self._lock:
            self._status.frames_produced += 1
            self._status.last_frame_at = now
            self._status.state = "online"
            self._win_frames += 1
            dt = now - self._win_start
            if dt >= 2.0:
                self._status.source_fps = round(self._win_frames / dt, 2)
                self._win_frames = 0
                self._win_start = now

    def get_status(self) -> StreamStatus:
        with self._lock:
            return StreamStatus(**self._status.__dict__)
