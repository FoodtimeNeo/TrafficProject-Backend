"""End-to-end 30-stream benchmark comparing Ultralytics vs PyTorchFast vs TensorRT (FP16)
on both YOLO11n and YOLO11m @ imgsz=640 (and 416), plus C++20 ByteTrack overhead."""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s")

from yolobase.config import load_config
from yolobase.inference import TRT_AVAILABLE, TRT_VERSION
from yolobase.pipeline import YoloPipeline


def run_case(label: str, *, backend: str, model_path: str, imgsz: int, num_streams: int = 30,
             use_native: bool = True, duration_s: float = 8.0) -> dict:
    cfg = load_config()
    cfg.inference.backend = backend
    cfg.inference.model_path = model_path
    cfg.inference.imgsz = imgsz
    cfg.inference.batch_size = num_streams
    cfg.inference.batch_collect_ms = 5.0
    cfg.ingest.num_streams = num_streams
    cfg.ingest.fps = 60  # Uncap synthetic producer so we measure true pipeline ceiling
    cfg.native.enabled = use_native

    pipe = YoloPipeline(cfg)
    t_start = time.perf_counter()
    pipe.start()
    startup_s = time.perf_counter() - t_start

    # Warmup + steady-state measurement
    time.sleep(2.0)
    time.sleep(duration_s)
    m = pipe.get_metrics()
    streams = pipe.get_streams_summary()
    pipe.stop()

    avg_dets = sum(s["detections"] for s in streams) / max(1, len(streams))
    avg_tracks = sum(s["tracks"] for s in streams) / max(1, len(streams))
    avg_ids = sum(s["total_ids"] for s in streams) / max(1, len(streams))

    row = {
        "label": label,
        "startup_s": round(startup_s, 1),
        "total_fps": m.total_fps,
        "per_cam_fps": m.per_stream_fps,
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
    }
    print(
        f"  {label:<38} | {row['total_fps']:6.1f} FPS ({row['per_cam_fps']:5.1f}/cam) "
        f"| cycle={row['cycle_ms']:5.1f}ms [pack={row['pack_ms']:4.1f} pre={row['pre_ms']:4.1f} "
        f"fwd={row['fwd_ms']:5.1f} nms={row['nms_ms']:4.1f} cpp_trk={row['trk_ms']:4.2f} plg={row['plg_ms']:4.2f}] "
        f"| det={row['avg_dets']:3.1f} trk={row['avg_tracks']:3.1f} ids={row['avg_ids']:4.1f}",
        flush=True,
    )
    return row


def main() -> None:
    print("=" * 128)
    print(f"  YoLoEx 30-Stream End-to-End Pipeline Benchmark  (TensorRT available={TRT_AVAILABLE}, v={TRT_VERSION})")
    print("=" * 128, flush=True)

    cases = [
        ("1. YOLO11n@640 | ultralytics  | C++20", dict(backend="ultralytics", model_path="models/yolo11n.pt", imgsz=640)),
        ("2. YOLO11n@640 | pytorch_fast | C++20", dict(backend="pytorch_fast", model_path="models/yolo11n.pt", imgsz=640)),
        ("3. YOLO11n@416 | pytorch_fast | C++20", dict(backend="pytorch_fast", model_path="models/yolo11n.pt", imgsz=416)),
        ("4. YOLO11m@640 | ultralytics  | C++20", dict(backend="ultralytics", model_path="models/yolo11m.pt", imgsz=640)),
        ("5. YOLO11m@640 | pytorch_fast | C++20", dict(backend="pytorch_fast", model_path="models/yolo11m.pt", imgsz=640)),
    ]
    if TRT_AVAILABLE:
        cases.extend([
            ("6. YOLO11n@640 | tensorrt FP16| C++20", dict(backend="tensorrt", model_path="models/yolo11n.pt", imgsz=640)),
            ("7. YOLO11m@640 | tensorrt FP16| C++20", dict(backend="tensorrt", model_path="models/yolo11m.pt", imgsz=640)),
        ])

    for label, kw in cases:
        run_case(label, **kw)


if __name__ == "__main__":
    main()
