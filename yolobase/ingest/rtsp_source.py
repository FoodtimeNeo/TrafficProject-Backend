"""Real RTSP and local video file ingest source with exponential backoff reconnect."""

from __future__ import annotations

import logging
import os
import random
import threading
import time
from typing import Optional

import cv2

from yolobase.ingest.base import BaseFrameSource, FrameCallback

logger = logging.getLogger(__name__)

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|threads;1")
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")


class OpenCVStreamSource(BaseFrameSource):
    """Handles RTSP URLs, local MP4/MKV loops, or webcam indices."""

    def __init__(
        self,
        slot_idx: int,
        stream_id: str,
        name: str,
        url: str,
        width: int = 640,
        height: int = 480,
        target_fps: int = 30,
        *,
        is_file: bool = False,
        hw_accel: bool = False,
    ):
        self._is_file = is_file
        self.url = url
        self.hw_accel = hw_accel
        super().__init__(slot_idx, stream_id, name, width, height, target_fps)
        self._thread: Optional[threading.Thread] = None

    @property
    def source_type(self) -> str:
        return "video_file" if self._is_file else "rtsp"

    def start(self, on_frame: FrameCallback) -> None:
        self._stop_event.clear()
        with self._lock:
            self._status.state = "connecting"
        self._thread = threading.Thread(
            target=self._run, args=(on_frame,), name=f"ingest-{self.stream_id}", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=4.0)
            self._thread = None
        with self._lock:
            self._status.state = "stopped"

    def _open(self) -> Optional[cv2.VideoCapture]:
        params: list[int] = []
        if not self._is_file:
            if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
                params.extend([int(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC), 5000])
            if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
                params.extend([int(cv2.CAP_PROP_READ_TIMEOUT_MSEC), 5000])
        if self.hw_accel and hasattr(cv2, "CAP_PROP_HW_ACCELERATION"):
            params.extend([int(cv2.CAP_PROP_HW_ACCELERATION), int(cv2.VIDEO_ACCELERATION_ANY)])

        try:
            cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG, params) if params else cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
        except Exception:
            cap = cv2.VideoCapture(self.url)

        if not cap.isOpened():
            cap.release()
            return None
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _run(self, on_frame: FrameCallback) -> None:
        interval = 1.0 / self.target_fps
        delay = 1.0
        frame_id = 0

        while not self._stop_event.is_set():
            cap = self._open()
            if cap is None:
                with self._lock:
                    self._status.state = "offline"
                    self._status.reconnect_count += 1
                self._stop_event.wait(delay * random.uniform(0.85, 1.15))
                delay = min(delay * 1.5, 20.0)
                continue

            delay = 1.0
            last_pub = 0.0
            try:
                while not self._stop_event.is_set():
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        if self._is_file:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            continue
                        with self._lock:
                            self._status.state = "reconnecting"
                            self._status.reconnect_count += 1
                        break

                    now = time.perf_counter()
                    if self._is_file:
                        rem = interval - (now - last_pub)
                        if rem > 0.001:
                            self._stop_event.wait(rem)
                            now = time.perf_counter()
                    elif now - last_pub < interval:
                        continue

                    last_pub = now
                    if frame.shape[1] != self.width or frame.shape[0] != self.height:
                        frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)

                    frame_id += 1
                    on_frame(self.slot_idx, frame, frame_id, now)
                    self._record_produced(now)
            finally:
                cap.release()
