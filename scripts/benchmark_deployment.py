"""Benchmark one or more unmodified service YAMLs on the deployment host."""

import argparse
import gc
import json
import math
import os
import platform
import sys
import threading
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import cv2
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yolobase.config import load_config
from yolobase.pipeline import YoloPipeline
from yolobase.plugins import BasePlugin


class LatencyWindow(BasePlugin):
    """Whole-window latency, rounded up to a millisecond after the business plugins."""

    def __init__(self):
        self.lock = threading.Lock()
        self.active = False
        self.bins = Counter()

    def on_batch_results(self, results):
        with self.lock:
            if self.active:
                now = time.perf_counter()
                self.bins.update(math.ceil((now - r.timestamp_s) * 1000) for r in results)

    def p95(self):
        target = math.ceil(sum(self.bins.values()) * 0.95)
        count = 0
        for ms, frames in sorted(self.bins.items()):
            count += frames
            if count >= target:
                return ms
        return None


class StreamsNotReady(TimeoutError):
    def __init__(self, rows):
        super().__init__("Timed out waiting for detector output")
        self.streams = [
            {"id": r["stream_id"], "state": r["state"], "read": r["frames_read"],
             "detected": r["frames_detected"], "reconnects": r["reconnects"]}
            for r in rows if r["state"] != "online" or not r["frames_detected"]
        ]


@contextmanager
def gpu_sampler():
    """Return optional whole-device memory and decoder readings for the Torch device."""
    nv = None
    handle = None
    initialized = False
    if torch.cuda.is_available():
        try:
            import pynvml as nv
        except (ImportError, OSError):
            pass
        if nv is not None:
            try:
                nv.nvmlInit()
                initialized = True
                uuid = str(torch.cuda.get_device_properties(0).uuid)
                handle = nv.nvmlDeviceGetHandleByUUID(uuid if uuid.startswith("GPU-") else "GPU-" + uuid)
            except (nv.NVMLError, AttributeError):
                pass

    def sample():
        if handle is None:
            return None, None
        try:
            memory = nv.nvmlDeviceGetMemoryInfo(handle).used / 2**20
        except nv.NVMLError:
            memory = None
        try:
            decoder = nv.nvmlDeviceGetDecoderUtilization(handle)[0]
        except nv.NVMLError:
            decoder = None
        return memory, decoder

    try:
        yield sample
    finally:
        if initialized:
            nv.nvmlShutdown()


def run_window(cfg, seconds, warmup, timeout):
    count = cfg.ingest.num_streams
    if count < 1 or (cfg.ingest.mode in ("rtsp", "video_file") and len(cfg.ingest.streams) < count):
        raise ValueError("The configuration must define all requested streams")
    pipe = YoloPipeline(cfg)
    latency = LatencyWindow()
    pipe.plugins.append(latency)
    try:
        pipe.start()
        deadline = time.monotonic() + timeout
        while True:
            rows = pipe.get_streams_summary()
            if len(rows) == count and all(r["state"] == "online" and r["frames_detected"] for r in rows):
                break
            if time.monotonic() >= deadline:
                raise StreamsNotReady(rows)
            time.sleep(0.1)
        time.sleep(warmup)
        with gpu_sampler() as sample:
            memory, decoder = [], []
            before = pipe.get_streams_summary()
            cpu = time.process_time()
            start_epoch_s = time.time()
            start = time.perf_counter()
            with latency.lock:
                latency.active = True
            while True:
                mem, dec = sample()
                if mem is not None:
                    memory.append(mem)
                if dec is not None:
                    decoder.append(dec)
                remaining = start + seconds - time.perf_counter()
                if remaining <= 0:
                    break
                time.sleep(min(1, remaining))
            with latency.lock:
                latency.active = False
            after = pipe.get_streams_summary()
            elapsed = time.perf_counter() - start
            cpu_pct = (time.process_time() - cpu) * 100 / elapsed / (os.cpu_count() or 1)
        streams = []
        for first, last in zip(before, after, strict=True):
            def rate(key):
                return round((last[key] - first[key]) / elapsed, 3)
            streams.append(dict(id=last["stream_id"], decoder=last["decoder"], state=last["state"],
                                detected_fps=rate("frames_detected"), processed_fps=rate("frames_processed"),
                                published_fps=rate("frames_published"), read_fps=rate("frames_read") if last["decoder"] else None,
                                reconnects=last["reconnects"] - first["reconnects"]))
        metrics = pipe.get_metrics()
        worst = min(streams, key=lambda s: s["detected_fps"])
        return dict(status="ok" if all(s["state"] == "online" and s["detected_fps"] > 0 for s in streams)
                    else "degraded", start_epoch_s=round(start_epoch_s, 3),
                    seconds=round(elapsed, 3), streams=streams, slowest_id=worst["id"],
                    mean_detect_fps=round(sum(s["detected_fps"] for s in streams) / count, 3),
                    slowest_detect_fps=worst["detected_fps"], frame_age_p95_ms=latency.p95(),
                    normalized_process_cpu_pct=round(cpu_pct, 1),
                    device_memory_peak_mib=round(max(memory)) if memory else None,
                    mean_decoder_pct=round(sum(decoder)/len(decoder), 1) if decoder else None,
                    hardware=metrics.gpu_name, os=platform.system(), arch=platform.machine(), cpu_threads=os.cpu_count(),
                    torch=str(torch.__version__),
                    opencv=cv2.__version__, backend=metrics.backend, precision=metrics.precision,
                    model=Path(metrics.model_name).name, imgsz=metrics.imgsz, ingest_size=[cfg.ingest.width, cfg.ingest.height],
                    stride=metrics.detect_stride, threshold=cfg.inference.conf_threshold,
                    input_fps=cfg.ingest.fps, decoder_threads=cfg.ingest.decoder_threads, roi=cfg.inference.roi,
                    collect_ms=cfg.inference.batch_collect_ms,
                    tracking_workers=min(cfg.native.post_workers, count) if metrics.use_native else 1,
                    native=metrics.use_native, graph=metrics.cuda_graph_active, batch=metrics.batch_size,
                    fused=metrics.fused_preprocess_active)
    finally:
        pipe.stop()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("configs", nargs="+", type=Path, help="Service YAMLs in first-round order")
    cli.add_argument("--seconds", type=float, default=60)
    cli.add_argument("--warmup", type=float, default=5)
    cli.add_argument("--ready-timeout", type=float, default=120)
    cli.add_argument("--repeats", type=int, default=1, help="Reverse the case order on alternate rounds")
    cli.add_argument("--output", type=Path, help="Append JSONL. Stream URLs are excluded.")
    args = cli.parse_args()
    times = (args.seconds, args.warmup, args.ready_timeout)
    if not all(map(math.isfinite, times)) or min(args.seconds, args.ready_timeout) <= 0 or args.warmup < 0 or args.repeats < 1:
        cli.error("Invalid measurement duration, warmup, timeout or repeat count")
    if not all(p.is_file() for p in args.configs):
        cli.error("One or more configuration files do not exist")
    failed = False
    for i in range(args.repeats):
        for path in (reversed(args.configs) if i % 2 else args.configs):
            try:
                row = run_window(load_config(path), args.seconds, args.warmup, args.ready_timeout)
            except Exception as exc:
                # Report the failure without putting camera URLs or credentials in shareable JSON.
                print(f"{path.name}: {type(exc).__name__}", file=sys.stderr, flush=True)
                row = dict(status="error", error=type(exc).__name__)
                if isinstance(exc, StreamsNotReady):
                    row["streams"] = exc.streams
                if isinstance(exc, ModuleNotFoundError):
                    row["missing_module"] = exc.name
            failed |= row["status"] != "ok"
            row.update(config=path.name, repeat=i+1)
            line = json.dumps(row, ensure_ascii=False)
            print(line, flush=True)
            if args.output:
                with args.output.open("a", encoding="utf-8") as f:
                    f.write(line + "\n")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
