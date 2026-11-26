"""End-to-end 30/60-stream benchmark comparing FP16, INT8 (ModelOpt), CUDA Graph, GPU ROI,
and C++20 Kalman strided interleaving across YOLO11n & YOLO11m."""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s")

from yolobase.config import load_config
from yolobase.inference import MODELOPT_AVAILABLE, TRT_AVAILABLE, TRT_VERSION
from yolobase.pipeline import YoloPipeline


def run_case(
    label: str,
    *,
    backend: str,
    model_path: str,
    imgsz: int = 640,
    precision: str = "fp16",
    use_cuda_graph: bool = True,
    detect_stride: int = 1,
    roi: Optional[list[float]] = None,
    num_streams: int = 30,
    use_native: bool = True,
    duration_s: float = 8.0,
) -> dict:
    cfg = load_config()
    cfg.inference.backend = backend
    cfg.inference.model_path = model_path
    cfg.inference.imgsz = imgsz
    cfg.inference.precision = precision
    cfg.inference.half = precision in ("fp16", "int8")
    cfg.inference.use_cuda_graph = use_cuda_graph
    cfg.inference.detect_stride = detect_stride
    cfg.inference.roi = roi if roi is not None else [0.0, 0.0, 1.0, 1.0]
    cfg.inference.batch_size = num_streams
    cfg.inference.batch_collect_ms = 5.0
    cfg.ingest.num_streams = num_streams
    cfg.ingest.fps = 60
    cfg.native.enabled = use_native

    pipe = YoloPipeline(cfg)
    t_start = time.perf_counter()
    pipe.start()
    startup_s = time.perf_counter() - t_start

    time.sleep(2.0)
    time.sleep(duration_s)
    m = pipe.get_metrics()
    streams = pipe.get_streams_summary()
    pipe.stop()

    avg_dets = sum(s["detections"] for s in streams) / max(1, len(streams))
    avg_tracks = sum(s["tracks"] for s in streams) / max(1, len(streams))
    avg_ids = sum(s["total_ids"] for s in streams) / max(1, len(streams))

    cg = "CG" if m.cuda_graph_active else "--"
    row = {
        "label": label,
        "startup_s": round(startup_s, 1),
        "total_fps": m.total_fps,
        "per_cam_fps": m.per_stream_fps,
        "gpu_fps": m.gpu_detect_fps,
        "cycle_ms": m.cycle_ms,
        "pack_ms": m.pack_ms,
        "pre_ms": m.preprocess_ms,
        "fwd_ms": m.forward_ms,
        "nms_ms": m.nms_ms,
        "trk_ms": m.track_kinematics_ms,
        "plg_ms": m.plugin_ms,
        "avg_dets": round(avg_dets, 1),
        "avg_tracks": round(avg_tracks, 1),
        "avg_ids": round(avg_ids, 1),
        "cuda_graph": m.cuda_graph_active,
    }
    print(
        f"  {label:<44} [{cg}] | {row['total_fps']:6.1f} FPS ({row['per_cam_fps']:5.1f}/cam) "
        f"| cycle={row['cycle_ms']:5.1f}ms [pack={row['pack_ms']:4.1f} pre={row['pre_ms']:4.1f} "
        f"fwd={row['fwd_ms']:5.1f} nms={row['nms_ms']:4.1f} trk={row['trk_ms']:4.2f}] "
        f"| det={row['avg_dets']:4.1f} trk={row['avg_tracks']:4.1f} ids={row['avg_ids']:4.1f}",
        flush=True,
    )
    return row


def main() -> None:
    print("=" * 136)
    print(f"  YoLoEx High-Concurrency Benchmark (TRT={TRT_AVAILABLE} v{TRT_VERSION}, ModelOpt={MODELOPT_AVAILABLE})")
    print("=" * 136, flush=True)

    if TRT_AVAILABLE:
        run_case("1. 30cam YOLO11m@640 | TRT FP16 + CGraph", backend="tensorrt", model_path="models/yolo11m.pt", precision="fp16", num_streams=30)
        if MODELOPT_AVAILABLE:
            run_case("2. 30cam YOLO11m@640 | TRT INT8 + CGraph", backend="tensorrt", model_path="models/yolo11m.pt", precision="int8", num_streams=30)
            run_case("3. 30cam YOLO11m@640 | TRT INT8 + ROI", backend="tensorrt", model_path="models/yolo11m.pt", precision="int8", roi=[0.15, 0.0, 0.90, 1.0], num_streams=30)
            run_case("4. 60cam YOLO11m@640 | TRT INT8 + Stride=2", backend="tensorrt", model_path="models/yolo11m.pt", precision="int8", detect_stride=2, num_streams=60)
            run_case("5. 60cam YOLO11n@640 | TRT INT8 + Stride=2", backend="tensorrt", model_path="models/yolo11n.pt", precision="int8", detect_stride=2, num_streams=60)
        else:
            run_case("2. 60cam YOLO11m@640 | TRT FP16 + Stride=2", backend="tensorrt", model_path="models/yolo11m.pt", precision="fp16", detect_stride=2, num_streams=60)
            run_case("3. 60cam YOLO11n@640 | TRT FP16 + Stride=2", backend="tensorrt", model_path="models/yolo11n.pt", precision="fp16", detect_stride=2, num_streams=60)
    else:
        run_case("1. 30cam YOLO11n@640 | PyTorchFast", backend="pytorch_fast", model_path="models/yolo11n.pt", num_streams=30)
        run_case("2. 30cam YOLO11m@640 | PyTorchFast", backend="pytorch_fast", model_path="models/yolo11m.pt", num_streams=30)


if __name__ == "__main__":
    main()
