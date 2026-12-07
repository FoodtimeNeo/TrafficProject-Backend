"""Compare TensorRT preprocessing and service configurations on 30 road streams."""

import argparse
import gc
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from yolobase.config import StreamSpec, load_config
from yolobase.inference import tensorrt_engine
from yolobase.inference.base import compute_letterbox_params
from yolobase.inference.fused_letterbox import KERNEL, fused_preprocessor
from yolobase.pipeline import YoloPipeline


def verify_inputs(config, cupy, kernel):
    width, height = config.ingest.width, config.ingest.height
    imgsz = config.inference.imgsz
    paths = sorted((ROOT / "train/datasets/road_8cls/images/test").glob("*.jpg"))
    if not paths:
        raise RuntimeError("Road test images are required for the input comparison.")
    batch = torch.empty((1, height, width, 3), dtype=torch.uint8, pin_memory=True)
    kwargs = dict(device=torch.device("cuda:0"), half=False, imgsz=imgsz, stride=32, roi=config.inference.roi)
    oh, ow, *_ = compute_letterbox_params(height, width, imgsz)
    out = torch.empty((1, 3, oh, ow), dtype=torch.float32, device="cuda:0")
    fused = fused_preprocessor(cupy, kernel, out)
    max_error = 0.0
    for path in paths:
        frame = cv2.imread(str(path))
        batch[0].numpy()[:] = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        reference = tensorrt_engine.gpu_preprocess_batch(batch, 1, **kwargs)[0]
        actual = fused(batch, 1, **kwargs)[0]
        error = (actual - reference).abs().max().item()
        if not np.isfinite(error) or error > 1e-4:
            raise RuntimeError(f"Preprocessing mismatch on {path.name}: max error {error}")
        max_error = max(max_error, error)
    print(f"Compared {len(paths)} road images, maximum network-input error {max_error:.8g}", flush=True)


def measure(pipe, seconds):
    deadline = time.perf_counter() + 90
    while pipe._custom_sources and not all(s.get_status().state == "online" for s in pipe._custom_sources):
        if time.perf_counter() >= deadline:
            raise RuntimeError("Timed out waiting for all camera feeds")
        time.sleep(0.1)
    time.sleep(5)

    def snapshot():
        rows = pipe.get_streams_summary()
        return np.array([[r[k] for k in ("frames_processed", "frames_published", "frames_rate_limited", "frames_read")]
                         for r in rows], dtype=np.int64)

    start = snapshot()
    wall_start = time.time()
    timestamp = time.perf_counter()
    time.sleep(seconds)
    end = snapshot()
    elapsed = time.perf_counter() - timestamp
    processed, published, skipped, reads = ((end - start) / elapsed).T
    if not np.all(processed > 0):
        raise RuntimeError("One or more streams had no completed detections")
    metrics = pipe.get_metrics()
    return dict(start_epoch_s=round(wall_start, 3), seconds=round(elapsed, 2), total_fps=round(processed.sum(), 2),
                per_camera=round(processed.mean(), 3), slowest=round(processed.min(), 3),
                published=round(published.mean(), 3), limited=round(skipped.mean(), 3),
                read=round(reads.mean(), 3) if pipe._custom_sources else None,
                frame_age_p95_ms=metrics.frame_age_p95_ms, track_ms=metrics.track_kinematics_ms,
                batch=metrics.avg_batch_fill, fused=metrics.fused_preprocess_active,
                cuda_graph=metrics.cuda_graph_active, engine=pipe._gpu_engine.engine_path.name,
                reconnects=sum(s.get_status().reconnect_count for s in pipe._custom_sources))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=10, help="Measurement time per window")
    parser.add_argument("--width", type=int, default=1280, help="Synthetic camera width")
    parser.add_argument("--height", type=int, default=720, help="Synthetic camera height")
    parser.add_argument("--imgsz", type=int, default=960, help="Detector long edge")
    parser.add_argument("--conf", type=float, default=0.25, help="Detector confidence threshold")
    parser.add_argument("--video", type=Path, help="Replay one local video through 30 independent decoders")
    parser.add_argument("--decoder-threads", type=int, help="FFmpeg threads per video decoder")
    parser.add_argument("--track-workers", type=int, help="Native tracking workers (1 for preprocess-only, 4 for service)")
    parser.add_argument("--rtsp-config", type=Path, help="YAML containing 30 live stream definitions")
    parser.add_argument("--nvdec-streams", type=int, help="Use NVDEC for the first N RTSP feeds and OpenCV for the rest")
    service = parser.add_mutually_exclusive_group()
    service.add_argument("--compare-service", action="store_true", help="Also compare serial vs parallel, overlapped tracking")
    service.add_argument("--optimized-only", action="store_true", help="Measure one window with all service optimizations")
    parser.add_argument("--output", type=Path, help="Append one JSON record per measurement window")
    opts = parser.parse_args()
    if not np.isfinite(opts.seconds) or opts.seconds <= 0:
        parser.error("--seconds must be positive and finite")
    if min(opts.width, opts.height, opts.imgsz) < 32:
        parser.error("Frame and detector dimensions must be at least 32")
    if not 0 <= opts.conf <= 1:
        parser.error("--conf must be between 0 and 1")
    if opts.video is not None and not opts.video.is_file():
        parser.error("--video must point to an existing file")
    if opts.video and opts.rtsp_config:
        parser.error("Choose one of --video and --rtsp-config")
    if opts.nvdec_streams is not None and (not opts.rtsp_config or not 0 <= opts.nvdec_streams <= 30):
        parser.error("--nvdec-streams requires --rtsp-config and a count from 0 to 30")
    if opts.decoder_threads is not None and (not (opts.video or opts.rtsp_config) or opts.decoder_threads < 1):
        parser.error("--decoder-threads needs a file or RTSP source and a positive thread count")
    if opts.track_workers is not None and not 1 <= opts.track_workers <= 30:
        parser.error("--track-workers must be between 1 and 30")

    # No persistent CuPy compilation cache is needed for a one-process benchmark.
    os.environ.setdefault("CUPY_CACHE_IN_MEMORY", "1")
    os.environ.setdefault("CUPY_CACHE_DIR", tempfile.gettempdir())
    import cupy

    cfg = load_config()
    cfg.inference.backend = "tensorrt"
    cfg.inference.model_path = "train/runs/road_26m_nwd/weights/best.pt"
    cfg.inference.precision = "int8"
    cfg.inference.calib_dir = "train/datasets/road_8cls/images/val"
    cfg.inference.use_cuda_graph = True
    cfg.inference.detect_stride = 1
    cfg.inference.conf_threshold = opts.conf
    cfg.inference.imgsz = opts.imgsz
    cfg.inference.roi = [0.0, 0.0, 1.0, 1.0]
    cfg.inference.batch_size = cfg.ingest.num_streams = 30
    cfg.ingest.mode = "synthetic_traffic"
    cfg.ingest.width, cfg.ingest.height, cfg.ingest.fps = opts.width, opts.height, 30
    if opts.video is not None:
        cfg.ingest.mode = "video_file"
        if opts.decoder_threads is not None:
            cfg.ingest.decoder_threads = opts.decoder_threads
        print(f"FFmpeg threads per decoder: {cfg.ingest.decoder_threads or 'backend default'}", flush=True)
        cfg.ingest.streams = [StreamSpec(id=f"file-{i+1:02}", url=str(opts.video.resolve())) for i in range(30)]
    kernel = cupy.RawKernel(KERNEL, "letterbox")
    verify_inputs(cfg, cupy, kernel)

    if opts.rtsp_config:
        ref = load_config(opts.rtsp_config).ingest
        if ref.mode != "rtsp" or len(ref.streams) != 30:
            parser.error("--rtsp-config requires 30 RTSP streams")
        cfg.ingest.mode, cfg.ingest.streams = "rtsp", ref.streams
        cfg.ingest.decoder = ref.decoder
        cfg.ingest.decoder_threads = opts.decoder_threads or ref.decoder_threads
        if opts.nvdec_streams is not None:
            for i, spec in enumerate(cfg.ingest.streams):
                spec.decoder = "nvdec" if i < opts.nvdec_streams else "opencv"
    workers = opts.track_workers or (4 if opts.compare_service or opts.optimized_only else 1)
    labels = ("fused",) if opts.optimized_only else ("stock", "fused", "fused", "stock")
    for label in labels:
        fused = label == "fused"
        cfg.inference.fused_preprocess = fused
        cfg.inference.overlap_postprocess = (opts.compare_service or opts.optimized_only) and fused
        cfg.native.post_workers = 1 if opts.compare_service and not fused else workers
        pipe = YoloPipeline(cfg)
        try:
            pipe.start()
            if pipe.get_metrics().fused_preprocess_active != fused:
                raise RuntimeError("Requested preprocessing path unavailable")
            if not pipe.get_metrics().use_native or pipe._gpu_engine.precision != "int8":
                raise RuntimeError("The road benchmark requires native tracking and INT8")
            record = measure(pipe, opts.seconds)
            record.update(case=label, decoder=pipe.get_metrics().ingest_decoder, workers=cfg.native.post_workers,
                          nvdec_streams=sum(row["decoder"] == "nvdec" for row in pipe.get_streams_summary()),
                          overlap=cfg.inference.overlap_postprocess)
            print(json.dumps(record), flush=True)
            if opts.output:
                with opts.output.open("a", encoding="utf-8") as out:
                    out.write(json.dumps(record) + "\n")
        finally:
            pipe.stop()
        del pipe
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
