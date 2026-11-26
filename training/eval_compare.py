"""Head-to-Head Model Comparison & Sliced Road Evaluation Suite.

Evaluates one or more trained 8-class models on the exact same held-out dataset split (`test` or `val`):
  1. Overall metrics via Ultralytics `model.val`: mAP@50, mAP@50:95, Precision, Recall, per-class AP50
  2. Sliced evaluation across conditions defined in `slices.json`:
     - `all`, `daytime`, `night`, `adverse_weather` (rain/snow/fog), `visdrone_cn_road`, `bdd100k_road`
     Computes exact per-slice F1, Precision, Recall, mAP@50 (VOC-style AP50 across all 8 classes)
  3. Real deployment throughput in `YoLoEx` (30-stream TensorRT FP16 + INT8 FPS & latency)
  4. Saves structured JSON + Markdown comparison report to `F:/20570/YoLoEx/train/runs/eval_comparison.{json,md}`
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.taxonomy import CLASS_NAMES


def _box_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute (M, N) IoU matrix for xyxy boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def _compute_ap(rec: np.ndarray, prec: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([1.0], prec, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return float(np.trapezoid(np.interp(x, mrec, mpre), x))


def evaluate_slices(
    model_path: str,
    dataset_dir: Path,
    *,
    split: str = "test",
    imgsz: int = 640,
    conf_eval: float = 0.25,
    iou_match: float = 0.50,
) -> dict:
    """Run one inference pass over `split` images and compute exact overall + per-slice metrics."""
    img_dir = dataset_dir / "images" / split
    lbl_dir = dataset_dir / "labels" / split
    slices_path = dataset_dir / "slices.json"
    slices_map: dict[str, list[str]] = {}
    if slices_path.exists():
        slices_map = json.loads(slices_path.read_text(encoding="utf-8")).get(split, {})

    img_paths = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not img_paths:
        raise RuntimeError(f"No images found in {img_dir}")
    if "all" not in slices_map:
        slices_map["all"] = [p.stem for p in img_paths]

    model = YOLO(model_path)

    # Cache GT and predictions per image stem (conf=0.01 for AP50 curve, conf_eval for P/R)
    per_img: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for p in img_paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]
        # Ground truth
        gt_rows = []
        lp = lbl_dir / f"{p.stem}.txt"
        if lp.exists():
            for ln in lp.read_text(encoding="utf-8").splitlines():
                parts = ln.strip().split()
                if len(parts) < 5:
                    continue
                cid = int(float(parts[0]))
                xc, yc, bw, bh = map(float, parts[1:5])
                gt_rows.append([(xc - bw * 0.5) * w, (yc - bh * 0.5) * h, (xc + bw * 0.5) * w, (yc + bh * 0.5) * h, cid])
        gt_arr = np.array(gt_rows, dtype=np.float32) if gt_rows else np.zeros((0, 5), dtype=np.float32)

        res = model(img, imgsz=imgsz, conf=0.01, iou=0.60, verbose=False)[0]
        if res.boxes is not None and len(res.boxes) > 0:
            pred_arr = res.boxes.data.cpu().numpy().astype(np.float32)  # [x1,y1,x2,y2,conf,cls]
        else:
            pred_arr = np.zeros((0, 6), dtype=np.float32)

        per_img[p.stem] = (gt_arr, pred_arr)

    def _score_subset(stems: list[str]) -> dict:
        # Per-class records for AP50 and operating-point P/R @ conf_eval
        cls_preds: dict[int, list[tuple[float, int]]] = defaultdict(list)  # (conf, tp_flag)
        cls_gt_total: dict[int, int] = defaultdict(int)
        tp_op = fp_op = fn_op = 0
        cls_op: dict[int, list[int]] = {c: [0, 0, 0] for c in CLASS_NAMES}  # [tp, fp, fn]

        valid_imgs = 0
        for st in stems:
            if st not in per_img:
                continue
            valid_imgs += 1
            gt, pred = per_img[st]
            for cid in CLASS_NAMES:
                gt_c = gt[gt[:, 4] == cid][:, :4] if len(gt) else np.zeros((0, 4), dtype=np.float32)
                pr_c = pred[pred[:, 5] == cid] if len(pred) else np.zeros((0, 6), dtype=np.float32)
                cls_gt_total[cid] += len(gt_c)

                if len(pr_c) > 0:
                    order = np.argsort(-pr_c[:, 4])
                    pr_c = pr_c[order]

                matched_ap = np.zeros(len(gt_c), dtype=bool)
                ious = _box_iou_matrix(pr_c[:, :4], gt_c) if (len(pr_c) and len(gt_c)) else np.zeros((len(pr_c), len(gt_c)))

                for i in range(len(pr_c)):
                    conf = float(pr_c[i, 4])
                    best_j = -1
                    best_iou = iou_match
                    for j in range(len(gt_c)):
                        if not matched_ap[j] and ious[i, j] >= best_iou:
                            best_iou = float(ious[i, j])
                            best_j = j
                    if best_j >= 0:
                        matched_ap[best_j] = True
                        cls_preds[cid].append((conf, 1))
                    else:
                        cls_preds[cid].append((conf, 0))

                # Operating-point P/R @ conf_eval
                pr_op = pr_c[pr_c[:, 4] >= conf_eval] if len(pr_c) else pr_c
                matched_op = np.zeros(len(gt_c), dtype=bool)
                ious_op = _box_iou_matrix(pr_op[:, :4], gt_c) if (len(pr_op) and len(gt_c)) else np.zeros((len(pr_op), len(gt_c)))
                c_tp = 0
                c_fp = 0
                for i in range(len(pr_op)):
                    best_j = -1
                    best_iou = iou_match
                    for j in range(len(gt_c)):
                        if not matched_op[j] and ious_op[i, j] >= best_iou:
                            best_iou = float(ious_op[i, j])
                            best_j = j
                    if best_j >= 0:
                        matched_op[best_j] = True
                        c_tp += 1
                    else:
                        c_fp += 1
                c_fn = int(len(gt_c) - c_tp)
                tp_op += c_tp
                fp_op += c_fp
                fn_op += c_fn
                cls_op[cid][0] += c_tp
                cls_op[cid][1] += c_fp
                cls_op[cid][2] += c_fn

        per_class_ap50: dict[str, float] = {}
        per_class_pr: dict[str, dict] = {}
        aps = []
        for cid, cname in CLASS_NAMES.items():
            ngt = cls_gt_total[cid]
            recs = cls_preds[cid]
            if ngt == 0:
                continue
            if not recs:
                ap = 0.0
            else:
                recs.sort(key=lambda x: -x[0])
                tps = np.cumsum([r[1] for r in recs], dtype=np.float32)
                fps = np.cumsum([1 - r[1] for r in recs], dtype=np.float32)
                rec = tps / max(ngt, 1)
                prec = tps / np.maximum(tps + fps, 1e-9)
                ap = _compute_ap(rec, prec)
            per_class_ap50[cname] = round(ap, 4)
            aps.append(ap)
            ctp, cfp, cfn = cls_op[cid]
            cp = ctp / max(ctp + cfp, 1)
            cr = ctp / max(ctp + cfn, 1)
            per_class_pr[cname] = {
                "gt": ngt,
                "ap50": round(ap, 4),
                "precision": round(cp, 4),
                "recall": round(cr, 4),
            }

        p_all = tp_op / max(tp_op + fp_op, 1)
        r_all = tp_op / max(tp_op + fn_op, 1)
        f1_all = 2 * p_all * r_all / max(p_all + r_all, 1e-9)
        return {
            "images": valid_imgs,
            "mAP50": round(float(np.mean(aps)) if aps else 0.0, 4),
            "precision": round(p_all, 4),
            "recall": round(r_all, 4),
            "f1": round(f1_all, 4),
            "per_class": per_class_pr,
        }

    slice_results = {}
    for sname, stems in slices_map.items():
        if stems:
            slice_results[sname] = _score_subset(stems)
    return slice_results


def benchmark_yolobase_speed(
    model_path: str,
    *,
    imgsz: int = 640,
    batch_size: int = 30,
    precision: str = "fp16",
    calib_dir: str = "",
    iters: int = 30,
) -> dict:
    """Measure real 30-stream batched GPU throughput inside YoLoEx's TensorRTEngine."""
    from yolobase.inference import TensorRTEngine

    eng = TensorRTEngine(
        model_path,
        cache_dir=str(ROOT / "models" / "cache"),
        imgsz=imgsz,
        precision=precision,
        max_batch=batch_size,
        calib_dir=calib_dir,
        calib_images=64,
        frame_h=480,
        frame_w=640,
    )
    eng.warmup(batch_size=batch_size)
    dummy = torch.randint(0, 255, (batch_size, 480, 640, 3), dtype=torch.uint8).pin_memory()

    # Warm iterations
    for _ in range(5):
        eng.infer_batch(dummy, batch_size)

    t0 = time.perf_counter()
    fwd_sum = 0.0
    nms_sum = 0.0
    for _ in range(iters):
        res = eng.infer_batch(dummy, batch_size)
        fwd_sum += res.forward_ms
        nms_sum += res.nms_ms
    dt = time.perf_counter() - t0
    total_fps = (iters * batch_size) / max(dt, 1e-6)
    out = {
        "precision": precision,
        "batch": batch_size,
        "total_fps": round(total_fps, 1),
        "per_stream_fps": round(total_fps / batch_size, 2),
        "avg_forward_ms": round(fwd_sum / iters, 2),
        "avg_decode_ms": round(nms_sum / iters, 2),
        "cuda_graph": eng.cuda_graph_active,
        "end2end": getattr(eng, "_end2end", False),
    }
    eng.close()
    del eng
    torch.cuda.empty_cache()
    return out


def evaluate_models(
    models: list[tuple[str, str]],
    data_yaml: str,
    dataset_dir: Path,
    *,
    split: str = "test",
    imgsz: int = 640,
    bench_trt: bool = True,
    bench_int8: bool = False,
    out_dir: Path = ROOT / "train" / "runs",
) -> dict:
    report: dict[str, dict] = {}
    calib_dir = str(dataset_dir / "images" / "val")

    for label, weight_path in models:
        print(f"\n================ Evaluating [{label}] ({weight_path}) ================")
        m = YOLO(weight_path)
        val_res = m.val(data=data_yaml, split=split, imgsz=imgsz, batch=16, workers=4, verbose=False)
        box_m = val_res.box
        ul_metrics = {
            "mAP50": round(float(box_m.map50), 4),
            "mAP50_95": round(float(box_m.map), 4),
            "precision": round(float(box_m.mp), 4),
            "recall": round(float(box_m.mr), 4),
            "per_class_ap50": {
                CLASS_NAMES[int(i)]: round(float(ap), 4)
                for i, ap in zip(box_m.ap_class_index, box_m.ap50)
                if int(i) in CLASS_NAMES
            },
        }
        del m
        torch.cuda.empty_cache()

        slices = evaluate_slices(weight_path, dataset_dir, split=split, imgsz=imgsz)

        speed = {}
        if bench_trt and torch.cuda.is_available():
            try:
                speed["trt_fp16_30cam"] = benchmark_yolobase_speed(
                    weight_path, imgsz=imgsz, batch_size=30, precision="fp16"
                )
            except Exception as exc:
                speed["trt_fp16_error"] = str(exc)
            if bench_int8:
                try:
                    speed["trt_int8_30cam"] = benchmark_yolobase_speed(
                        weight_path, imgsz=imgsz, batch_size=30, precision="int8", calib_dir=calib_dir
                    )
                except Exception as exc:
                    speed["trt_int8_error"] = str(exc)

        report[label] = {
            "weights": str(Path(weight_path).resolve()),
            "ultralytics_val": ul_metrics,
            "slices": slices,
            "speed": speed,
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval_comparison.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build clean Markdown summary table
    lines = [
        f"# Road 8-Class Model Comparison (`split={split}`, `imgsz={imgsz}`)\n",
        "## 1. Overall Accuracy & YoLoEx 30-Stream Speed\n",
        "| Model | mAP@50 | mAP@50:95 | Precision | Recall | Night mAP@50 | Adverse Weather mAP@50 | CN Road mAP@50 | Standalone Vehicle mAP@50 | 30-Cam TRT FP16 FPS | 30-Cam TRT INT8 FPS |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, d in report.items():
        ul = d["ultralytics_val"]
        sl = d["slices"]
        sp = d["speed"]
        n_map = sl.get("night", {}).get("mAP50", "-")
        w_map = sl.get("adverse_weather", {}).get("mAP50", "-")
        v_map = sl.get("visdrone_cn_road", {}).get("mAP50", "-")
        s_map = sl.get("standalone_vehicles", {}).get("mAP50", "-")
        fp16_s = f"{sp['trt_fp16_30cam']['total_fps']} ({sp['trt_fp16_30cam']['per_stream_fps']}/cam)" if "trt_fp16_30cam" in sp else "-"
        int8_s = f"{sp['trt_int8_30cam']['total_fps']} ({sp['trt_int8_30cam']['per_stream_fps']}/cam)" if "trt_int8_30cam" in sp else "-"
        lines.append(
            f"| {label} | {ul['mAP50']:.4f} | {ul['mAP50_95']:.4f} | {ul['precision']:.4f} | {ul['recall']:.4f} | "
            f"{n_map} | {w_map} | {v_map} | {s_map} | {fp16_s} | {int8_s} |"
        )

    lines.append("\n## 2. Per-Class AP@50 (Ultralytics Eval)\n")
    cls_headers = " | ".join(CLASS_NAMES[i] for i in sorted(CLASS_NAMES))
    lines.append(f"| Model | {cls_headers} |")
    lines.append("|---|" + "---:|" * len(CLASS_NAMES))
    for label, d in report.items():
        pc = d["ultralytics_val"]["per_class_ap50"]
        vals = " | ".join(f"{pc.get(CLASS_NAMES[i], 0.0):.4f}" for i in sorted(CLASS_NAMES))
        lines.append(f"| {label} | {vals} |")

    md_text = "\n".join(lines) + "\n"
    (out_dir / "eval_comparison.md").write_text(md_text, encoding="utf-8")
    print("\n" + md_text)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare trained 8-class road models on overall, sliced & TRT speed")
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        help="Model spec as `Name=path/to/best.pt` (pass multiple times to compare)",
    )
    parser.add_argument("--data", type=str, default=str(ROOT / "training" / "road_dataset.yaml"))
    parser.add_argument("--dataset-dir", type=str, default=str(ROOT / "train" / "datasets" / "road_8cls"))
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--no-trt", action="store_true")
    parser.add_argument("--bench-int8", action="store_true")
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "train" / "runs"))
    args = parser.parse_args()

    specs: list[tuple[str, str]] = []
    for item in args.model:
        if "=" in item:
            name, path = item.split("=", 1)
        else:
            path = item
            name = Path(item).parent.parent.name
        specs.append((name.strip(), path.strip()))

    evaluate_models(
        specs,
        args.data,
        Path(args.dataset_dir),
        split=args.split,
        imgsz=args.imgsz,
        bench_trt=not args.no_trt,
        bench_int8=args.bench_int8,
        out_dir=Path(args.out_dir),
    )


if __name__ == "__main__":
    main()
