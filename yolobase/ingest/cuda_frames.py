"""Latest NV12 frames on CUDA, packed into the detector's BGR input geometry."""

from collections import deque
import os
import threading

import numpy as np
import torch


_AREA_BGR = r"""
extern "C" __global__ void area_bgr(const unsigned char* nv12, unsigned char* out,
                                    int width, int height, int out_w, int out_h) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= out_w * out_h) return;
    int x = index % out_w, y = index / out_w;
    int left = x * width, right = left + width;
    int top = y * height, bottom = top + height;
    float b = 0, g = 0, r = 0;
    for (int j = top / out_h; j * out_h < bottom; ++j) {
        int wy = min(bottom, (j+1)*out_h) - max(top, j*out_h);
        for (int i = left / out_w; i * out_w < right; ++i) {
            int wx = min(right, (i+1)*out_w) - max(left, i*out_w);
            float weight = (float)wx * wy;
            int uv = height * width + (j/2)*width + (i & ~1);
            int u = (int)nv12[uv]-128, v = (int)nv12[uv+1]-128;
            // Limited-range BT.601 with the fixed-point rounding of the CPU BGR path.
            int luma = (((int)nv12[j*width+i]-16)*9539) >> 13;
            b += weight * min(255, max(0, luma + ((u*16525)>>13)));
            g += weight * min(255, max(0, luma + ((u*-3209)>>13) + ((v*-6660)>>13)));
            r += weight * min(255, max(0, luma + ((v*13075)>>13)));
        }
    }
    float area = (float)width * height;
    out[3*index]   = __float2int_rn(b / area);
    out[3*index+1] = __float2int_rn(g / area);
    out[3*index+2] = __float2int_rn(r / area);
}
"""


class CudaFrameHub:
    def __init__(self, slots: int, height: int, width: int):
        os.environ.setdefault("CUPY_CACHE_IN_MEMORY", "1")
        import cupy

        self.height, self.width = height, width
        self._cupy = cupy
        self._kernel = cupy.RawKernel(_AREA_BGR, "area_bgr")
        self._kernel.compile()
        self._lock = threading.Lock()
        self._latest = [None] * slots
        self._queued = [False] * slots
        self._pending = deque()
        self._staging = None
        self._uploaded = None

    def push_frame(self, slot, frame, frame_id, timestamp):
        # Sources publish independent CUDA NV12 or CPU BGR frames.
        with self._lock:
            self._latest[slot] = (frame, frame_id, timestamp)
            if not self._queued[slot]:
                self._pending.append(slot)
                self._queued[slot] = True

    def ready_count(self):
        with self._lock:
            return len(self._pending)

    def _convert(self, nv12, destination, stream, external):
        rows, width = nv12.shape
        height = rows * 2 // 3
        dims = (width, height, self.width, self.height)
        args = (np.uint64(nv12.data_ptr()), np.uint64(destination.data_ptr()), *(np.int32(v) for v in dims))
        self._kernel(((self.width*self.height+255)//256,), (256,), args, stream=external)
        # The producer can replace its latest frame before the consumer kernel finishes.
        nv12.record_stream(stream)

    def pack_batch(self, destination, limit):
        with self._lock:
            slots = [self._pending.popleft() for _ in range(min(limit, len(self._pending)))]
            frames = [self._latest[slot] for slot in slots]
            for slot in slots:
                self._queued[slot] = False
        stream = torch.cuda.current_stream(destination.device)
        external = self._cupy.cuda.Stream.from_external(stream)
        cpu_rows = [i for i, (frame, _, _) in enumerate(frames) if isinstance(frame, np.ndarray)]
        if cpu_rows:
            # The same pinned rows can be reused even on predict-only batches, where
            # TensorRT has not synchronized the upload.
            if self._uploaded is not None:
                self._uploaded.synchronize()
            if self._staging is None or self._staging.shape[0] < limit:
                self._staging = torch.empty((limit, self.height, self.width, 3), dtype=torch.uint8, pin_memory=True)
                self._uploaded = torch.cuda.Event()
            staging = self._staging.numpy()
            for i in cpu_rows:
                staging[i] = frames[i][0]
                destination[i].copy_(self._staging[i], non_blocking=True)
            self._uploaded.record(stream)
        for i, (frame, _, _) in enumerate(frames):
            if isinstance(frame, torch.Tensor):
                self._convert(frame, destination[i], stream, external)
        return (len(slots), np.asarray(slots, np.int32), np.asarray([f[1] for f in frames], np.int64),
                np.asarray([f[2] for f in frames], np.float64))

    def read_latest(self, slot):
        with self._lock:
            latest = self._latest[slot]
        if latest is None:
            return None, -1, 0.0
        frame, fid, ts = latest
        if isinstance(frame, np.ndarray):
            return frame, fid, ts
        out = torch.empty((self.height, self.width, 3), dtype=torch.uint8, device=frame.device)
        stream = torch.cuda.current_stream(frame.device)
        self._convert(frame, out, stream, self._cupy.cuda.Stream.from_external(stream))
        return out.cpu().numpy(), fid, ts
