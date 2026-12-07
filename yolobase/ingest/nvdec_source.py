"""RTSP/TCP H.264 reader for the TensorRT device-frame path."""

import logging
import threading
import time

import torch

from yolobase.ingest.base import BaseFrameSource
from yolobase.ingest.rtsp_source import PublishClock

logger = logging.getLogger(__name__)


class UnsupportedStream(ValueError):
    """A media format that this decoder cannot pass to the NV12 conversion kernel."""


class MediaPublishClock:
    """Limit using display time when a decoder releases several pictures together."""

    def __init__(self, fps):
        self.interval = 1.0 / fps
        self.media = PublishClock(self.interval)
        self.arrival = PublishClock(self.interval)
        self.last_pts = None
        self.origin = 0

    def accept(self, pts, time_base, now):
        wall_due = self.arrival.accept(now)
        if pts is None or not time_base or pts == self.last_pts:
            return wall_due
        if self.last_pts is None or pts < self.last_pts:
            self.media = PublishClock(self.interval)
            self.origin = pts
        self.last_pts = pts
        return self.media.accept((pts - self.origin) * time_base)


def _h264_packets(container, video, stop):
    import av

    headers = video.codec_context.extradata or b""
    avcc = av.BitStreamFilterContext("h264_mp4toannexb", video) if headers[:1] == b"\x01" else None
    if headers and not avcc and not headers.startswith((b"\x00\x00\x01", b"\x00\x00\x00\x01")):
        raise UnsupportedStream("Unrecognized H.264 parameter data")
    waiting_for_keyframe = True
    for packet in container.demux(video):
        if stop.is_set():
            return
        if not packet.size or (waiting_for_keyframe and not packet.is_keyframe):
            continue
        waiting_for_keyframe = False
        if avcc:
            for data in avcc.filter(packet):
                yield data, data.pts
        else:
            data = av.Packet(headers + bytes(packet)) if packet.is_keyframe and headers else packet
            yield data, packet.pts


def decoded_nv12(container, nvcodec, stream, stop):
    """Yield a borrowed NV12 CUDA view and display PTS. Consume before advancing."""
    video = container.streams.video[0]
    codec = video.codec_context
    if codec.name != "h264" or codec.color_range not in (0, 1):
        raise UnsupportedStream("NVDEC ingest requires limited-range 8-bit H.264 4:2:0")
    decoder = nvcodec.CreateDecoder(codec=nvcodec.cudaVideoCodec.H264, cudastream=stream.cuda_stream,
                                    usedevicememory=True, outputColorType=nvcodec.OutputColorType.NATIVE)
    for data, pts in _h264_packets(container, video, stop):
        encoded = nvcodec.PacketData()
        encoded.bsl, encoded.bsl_data = data.size, data.buffer_ptr
        encoded.pts = pts or 0
        for frame in decoder.Decode(encoded):
            if frame.format.name != "NV12":
                raise UnsupportedStream(f"Unsupported NVDEC format {frame.format.name}")
            view = torch.from_dlpack(frame)
            if (view.ndim != 2 or view.dtype != torch.uint8 or not view.is_cuda
                    or view.shape[0] % 3 or view.shape[1] % 2):
                raise UnsupportedStream("Expected an even-sized 8-bit NV12 CUDA frame")
            yield view, frame.getPTS()


class NvdecStreamSource(BaseFrameSource):
    decoder = "nvdec"

    def __init__(self, slot_idx, stream_id, name, url, width, height, target_fps):
        super().__init__(slot_idx, stream_id, name, width, height, target_fps)
        import av
        import PyNvVideoCodec

        self._av = av
        self._nvcodec = PyNvVideoCodec
        self.url = url
        self._thread = None

    @property
    def source_type(self):
        return "rtsp"

    def start(self, on_frame):
        self._stop_event.clear()
        with self._lock:
            self._status.state = "connecting"
        self._thread = threading.Thread(target=self._run, args=(on_frame,), name=f"nvdec-{self.stream_id}", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        with self._lock:
            self._status.state = "stopped"

    def _run(self, on_frame):
        stream = torch.cuda.Stream()
        frame_id = 0
        delay = 1.0
        with torch.inference_mode(), torch.cuda.stream(stream):
            while not self._stop_event.is_set():
                clock = MediaPublishClock(self.target_fps)
                try:
                    with self._av.open(self.url, options={"rtsp_transport": "tcp"}, timeout=(8.0, 5.0)) as container:
                        time_base = float(container.streams.video[0].time_base or 0)
                        for frame, pts in decoded_nv12(container, self._nvcodec, stream, self._stop_event):
                            now = time.perf_counter()
                            with self._lock:
                                self._status.frames_read += 1
                                if not clock.accept(pts, time_base, now):
                                    self._status.frames_rate_limited += 1
                                    continue
                            # A decoder may recycle its surface on the next Decode(). Keep one
                            # independent device copy and publish only after that copy completes.
                            owned = frame.clone(memory_format=torch.contiguous_format)
                            stream.synchronize()
                            if self._stop_event.is_set():
                                return
                            frame_id += 1
                            on_frame(self.slot_idx, owned, frame_id, now)
                            self._record_produced(now)
                            delay = 1.0
                except Exception as exc:
                    if not self._stop_event.is_set():
                        # Network exceptions may contain RTSP credentials.
                        reason = str(exc) if isinstance(exc, UnsupportedStream) else type(exc).__name__
                        logger.warning("NVDEC reader %s: %s", self.stream_id, reason)
                if not self._stop_event.is_set():
                    with self._lock:
                        self._status.state = "reconnecting"
                        self._status.reconnect_count += 1
                    self._stop_event.wait(delay)
                    delay = min(20.0, delay * 1.5)
