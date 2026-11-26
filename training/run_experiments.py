"""Resumable Multi-Architecture Comparative Training & Evaluation Orchestrator.

Runs all comparative 8-class road models on the exact same verified dataset (`train/datasets/road_8cls`):
  1. `road_11m_base`    : YOLO11m baseline (standard CIoU/DFL)
  2. `road_11m_nwd`     : YOLO11m + NWD small-object hybrid loss (40.9% tiny boxes)
  3. `road_26m_nwd`     : YOLO26m native NMS-free end-to-end + NWD
  4. `road_11l_teacher` : YOLO11l + NWD high-capacity teacher
  5. `road_11s_kd`      : Transferable CWD + 1x1 AlignConv distillation (`11l -> 11s`)

Skips any completed experiment (where `weights/best.pt` already exists and `--force` is not passed),
then invokes `training/eval_compare.py` on the held-out `test` set (overall, 8-class, day/night/weather/
CN-road/standalone-vehicle slices, and 30-stream YoLoEx TensorRT FP16/INT8 speed).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _run_step(cmd: list[str], title: str) -> None:
    print(f"\n{'=' * 72}\n[RUN] {title}\nCMD: {' '.join(cmd)}\n{'=' * 72}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(ROOT))
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Step `{title}` failed with exit code {proc.returncode} after {dt:.1f}s")
    print(f"[DONE] {title} finished in {dt / 60.0:.2f} min", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full multi-architecture 8-class comparative training suite")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8, help="Batch size for M+NWD models (stays <5.5GB VRAM, zero WDDM spill)")
    parser.add_argument("--teacher-batch", type=int, default=6, help="Batch size for L teacher (stays <6.0GB VRAM, zero WDDM spill)")
    parser.add_argument("--student-batch", type=int, default=10, help="Batch size for S+Teacher KD (stays <5.5GB VRAM, zero WDDM spill)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true", help="Re-run even if best.pt already exists")
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()

    py = sys.executable
    runs_dir = ROOT / "train" / "runs"
    data_yaml = str(ROOT / "training" / "road_dataset.yaml")

    experiments = [
        (
            "road_11m_base",
            "YOLO11m Baseline",
            [
                py, "-u", str(ROOT / "training" / "train_road.py"),
                "--mode", "standard",
                "--model", str(ROOT / "models" / "yolo11m.pt"),
                "--data", data_yaml,
                "--epochs", str(args.epochs),
                "--imgsz", str(args.imgsz),
                "--batch", str(args.batch),
                "--workers", str(args.workers),
                "--project", str(runs_dir),
                "--name", "road_11m_base",
                "--exist-ok",
            ],
        ),
        (
            "road_11m_nwd",
            "YOLO11m + NWD",
            [
                py, "-u", str(ROOT / "training" / "train_road.py"),
                "--mode", "nwd",
                "--model", str(ROOT / "models" / "yolo11m.pt"),
                "--data", data_yaml,
                "--nwd-weight", "0.45",
                "--nwd-constant", "2.0",
                "--epochs", str(args.epochs),
                "--imgsz", str(args.imgsz),
                "--batch", str(args.batch),
                "--workers", str(args.workers),
                "--project", str(runs_dir),
                "--name", "road_11m_nwd",
                "--exist-ok",
            ],
        ),
        (
            "road_26m_nwd",
            "YOLO26m NMS-Free + NWD",
            [
                py, "-u", str(ROOT / "training" / "train_road.py"),
                "--mode", "yolo26",
                "--model", str(ROOT / "models" / "yolo26m.pt"),
                "--data", data_yaml,
                "--nwd-weight", "0.35",
                "--nwd-constant", "2.0",
                "--epochs", str(args.epochs),
                "--imgsz", str(args.imgsz),
                "--batch", str(args.batch),
                "--workers", str(args.workers),
                "--project", str(runs_dir),
                "--name", "road_26m_nwd",
                "--exist-ok",
            ],
        ),
        (
            "road_11l_teacher",
            "YOLO11l + NWD (Teacher)",
            [
                py, "-u", str(ROOT / "training" / "train_road.py"),
                "--mode", "nwd",
                "--model", str(ROOT / "models" / "yolo11l.pt"),
                "--data", data_yaml,
                "--nwd-weight", "0.45",
                "--nwd-constant", "2.0",
                "--epochs", str(args.epochs),
                "--imgsz", str(args.imgsz),
                "--batch", str(args.teacher_batch),
                "--workers", str(args.workers),
                "--project", str(runs_dir),
                "--name", "road_11l_teacher",
                "--exist-ok",
            ],
        ),
        (
            "road_11s_kd",
            "YOLO11s CWD-Distilled (from 11l)",
            [
                py, "-u", str(ROOT / "training" / "train_road.py"),
                "--mode", "distill",
                "--teacher", str(runs_dir / "road_11l_teacher" / "weights" / "best.pt"),
                "--model", str(ROOT / "models" / "yolo11s.pt"),
                "--data", data_yaml,
                "--kd-weight", "1.5",
                "--kd-temp", "4.0",
                "--nwd-weight", "0.45",
                "--nwd-constant", "2.0",
                "--epochs", str(args.epochs),
                "--imgsz", str(args.imgsz),
                "--batch", str(args.student_batch),
                "--workers", str(args.workers),
                "--project", str(runs_dir),
                "--name", "road_11s_kd",
                "--exist-ok",
            ],
        ),
        (
            "road_26s_kd",
            "YOLO26s CWD-Distilled (from 26m)",
            [
                py, "-u", str(ROOT / "training" / "train_road.py"),
                "--mode", "distill",
                "--teacher", str(runs_dir / "road_26m_nwd" / "weights" / "best.pt"),
                "--model", str(ROOT / "models" / "yolo26s.pt"),
                "--data", data_yaml,
                "--kd-weight", "1.5",
                "--kd-temp", "4.0",
                "--nwd-weight", "0.35",
                "--nwd-constant", "2.0",
                "--epochs", str(args.epochs),
                "--imgsz", str(args.imgsz),
                "--batch", str(args.student_batch),
                "--workers", str(args.workers),
                "--project", str(runs_dir),
                "--name", "road_26s_kd",
                "--exist-ok",
            ],
        ),
    ]

    for run_name, label, cmd in experiments:
        best_pt = runs_dir / run_name / "weights" / "best.pt"
        if best_pt.exists() and not args.force:
            print(f"[SKIP] {label} already trained: {best_pt}", flush=True)
            continue
        _run_step(cmd, f"{label} ({run_name})")

    if not args.skip_eval:
        eval_cmd = [
            py, "-u", str(ROOT / "training" / "eval_compare.py"),
            "--data", data_yaml,
            "--dataset-dir", str(ROOT / "train" / "datasets" / "road_8cls"),
            "--split", "test",
            "--imgsz", str(args.imgsz),
            "--bench-int8",
            "--out-dir", str(runs_dir),
        ]
        for run_name, label, _ in experiments:
            best_pt = runs_dir / run_name / "weights" / "best.pt"
            if best_pt.exists():
                eval_cmd.extend(["--model", f"{label}={best_pt}"])
        _run_step(eval_cmd, "Head-to-Head Evaluation & YoLoEx 30-Cam Benchmark")


if __name__ == "__main__":
    main()
