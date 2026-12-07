"""Optional single-pass CUDA letterbox for full-frame TensorRT float inputs."""

import logging
import os

import numpy as np
import torch

from yolobase.inference.base import compute_letterbox_params, gpu_preprocess_batch


KERNEL = r"""
extern "C" __global__ void letterbox(const unsigned char* src, float* dst,
    int count, int height, int width, int out_h, int out_w,
    int resized_h, int resized_w, int pad_top, int pad_left) {
    int pixel = blockDim.x * blockIdx.x + threadIdx.x;
    int area = out_h * out_w;
    if (pixel >= count * area) return;

    int batch = pixel / area;
    int y = (pixel % area) / out_w - pad_top;
    int x = pixel % out_w - pad_left;
    float bgr[3] = {114.f/255.f, 114.f/255.f, 114.f/255.f};
    if (x >= 0 && x < resized_w && y >= 0 && y < resized_h) {
        float fx = fmaxf(0.f, (x + 0.5f) * ((float)width / resized_w) - 0.5f);
        float fy = fmaxf(0.f, (y + 0.5f) * ((float)height / resized_h) - 0.5f);
        int x0 = (int)fx, y0 = (int)fy;
        int x1 = min(x0 + 1, width - 1), y1 = min(y0 + 1, height - 1);
        float dx = fx - x0, dy = fy - y0;
        const unsigned char* frame = src + batch * height * width * 3;
        for (int c = 0; c < 3; ++c) {
            float tl = frame[(y0 * width + x0) * 3 + c] * (1.f/255.f);
            float tr = frame[(y0 * width + x1) * 3 + c] * (1.f/255.f);
            float bl = frame[(y1 * width + x0) * 3 + c] * (1.f/255.f);
            float br = frame[(y1 * width + x1) * 3 + c] * (1.f/255.f);
            bgr[c] = (1.f-dy) * ((1.f-dx)*tl + dx*tr) + dy * ((1.f-dx)*bl + dx*br);
        }
    }
    int pos = batch * 3 * area + pixel % area;
    for (int c = 0; c < 3; ++c) dst[pos + c * area] = bgr[2 - c];
}
"""


def fused_preprocessor(cupy, kernel, destination):
    def preprocess(batch, count, *, device, half, imgsz, stride, roi):
        _, height, width, _ = batch.shape
        oh, ow, nh, nw, scale, top, left = compute_letterbox_params(height, width, imgsz, stride)
        if (half or roi != [0.0, 0.0, 1.0, 1.0] or batch.dtype != torch.uint8
                or batch.shape[-1] != 3 or not batch.is_contiguous()
                or count > min(batch.shape[0], destination.shape[0]) or destination.shape[2:] != (oh, ow)):
            return gpu_preprocess_batch(batch, count, device=device, half=half,
                                        imgsz=imgsz, stride=stride, roi=roi)
        src = batch[:count].to(device, non_blocking=True)
        out = destination[:count]
        current = torch.cuda.current_stream(device)
        stream = cupy.cuda.Stream.from_external(current)
        dims = (count, height, width, oh, ow, nh, nw, top, left)
        args = (np.uint64(src.data_ptr()), np.uint64(out.data_ptr()), *(np.int32(v) for v in dims))
        kernel(((count * oh * ow + 255) // 256,), (256,), args, stream=stream)
        return out, scale, left, top, 0, 0

    return preprocess


def make_fused_preprocessor(destination):
    try:
        # A single NVRTC kernel is reused for the lifetime of the engine.
        os.environ.setdefault("CUPY_CACHE_IN_MEMORY", "1")
        import cupy

        with cupy.cuda.Device(destination.device.index):
            cupy.cuda.Stream.from_external(torch.cuda.current_stream(destination.device))
            kernel = cupy.RawKernel(KERNEL, "letterbox")
            kernel.compile()
    except Exception as exc:
        logging.getLogger(__name__).warning("Using torch letterbox: %s", exc)
        return gpu_preprocess_batch
    return fused_preprocessor(cupy, kernel, destination)
