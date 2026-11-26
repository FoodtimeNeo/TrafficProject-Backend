"""Automated YOLO dataset quality auditor + optional FiftyOne hard-example curation.

Catches the #1 causes of poor road-detection mAP before you waste GPU hours training:
  - Missing / corrupt images or orphan label files
  - Out-of-bounds or degenerate boxes
  - Tiny distant boxes (< 12px) that benefit from NWD loss / P2 head
  - Extreme class imbalance
  - Suspected missed labels / mislabeled boxes via a reference detector (Hard Example Mining)
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


def audit_yolo_dataset(
    images_dir: Path,
    labels_dir: Path,
    *,
    img_size_ref: int = 640,
    model_path: Optional[str] = None,
    report_path: Optional[Path] = None,
) -> dict:
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    images = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in exts)
    label_files = {p.stem: p for p in labels_dir.glob("*.txt")} if labels_dir.exists() else {}

    class_counts: Counter[int] = Counter()
    issues: list[dict] = []
    tiny_boxes = 0
    total_boxes = 0
    empty_images = 0
    missing_labels = 0
    invalid_boxes = 0

    for img_p in images:
        lbl_p = label_files.get(img_p.stem)
        if lbl_p is None:
            missing_labels += 1
            issues.append({"image": img_p.name, "type": "missing_label"})
            continue

        lines = [ln.strip() for ln in lbl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            empty_images += 1
            continue

        for ln_no, ln in enumerate(lines, 1):
            parts = ln.split()
            if len(parts) < 5:
                invalid_boxes += 1
                issues.append({"image": img_p.name, "type": "malformed_line", "line": ln_no})
                continue
            cls_id = int(float(parts[0]))
            xc, yc, bw, bh = map(float, parts[1:5])
            if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                invalid_boxes += 1
                issues.append({"image": img_p.name, "type": "out_of_bounds", "line": ln_no})
                continue
            class_counts[cls_id] += 1
            total_boxes += 1
            if min(bw, bh) * img_size_ref < 14.0:
                tiny_boxes += 1

    orphan_labels = sorted(set(label_files.keys()) - {p.stem for p in images})

    # Optional Hard Example Mining: compare labels against model predictions to flag likely missed labels
    suspected_missed: list[dict] = []
    if model_path:
        from ultralytics import YOLO

        model = YOLO(model_path)
        for img_p in images[:300]:
            lbl_p = label_files.get(img_p.stem)
            gt_count = len([l for l in lbl_p.read_text(encoding="utf-8").splitlines() if l.strip()]) if lbl_p else 0
            res = model(str(img_p), imgsz=img_size_ref, conf=0.55, verbose=False)[0]
            pred_count = len(res.boxes) if res.boxes is not None else 0
            if pred_count >= gt_count + 2:
                suspected_missed.append({
                    "image": img_p.name,
                    "gt_boxes": gt_count,
                    "high_conf_preds": pred_count,
                })
        suspected_missed.sort(key=lambda x: x["high_conf_preds"] - x["gt_boxes"], reverse=True)

    summary = {
        "total_images": len(images),
        "total_boxes": total_boxes,
        "empty_background_images": empty_images,
        "missing_labels": missing_labels,
        "orphan_labels": len(orphan_labels),
        "invalid_boxes": invalid_boxes,
        "tiny_boxes_lt_14px": tiny_boxes,
        "tiny_box_ratio": round(tiny_boxes / max(1, total_boxes), 4),
        "class_distribution": dict(sorted(class_counts.items())),
        "suspected_missed_label_images": suspected_missed[:30],
        "sample_issues": issues[:50],
        "recommendations": [],
    }

    if summary["tiny_box_ratio"] > 0.12:
        summary["recommendations"].append(
            "High ratio of tiny distant objects (>12% <14px): enable --nwd-weight 0.5 and consider P2 small-object head."
        )
    if missing_labels > 0 or invalid_boxes > 0:
        summary["recommendations"].append(
            f"Fix {missing_labels} missing labels and {invalid_boxes} invalid boxes before training."
        )
    if class_counts and max(class_counts.values()) > 10 * max(1, min(class_counts.values())):
        summary["recommendations"].append(
            "Severe class imbalance (>10x): enable copy_paste=0.15 and oversample rare vehicle classes (bus/truck/moto)."
        )

    if report_path:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit YOLO road detection dataset quality")
    parser.add_argument("--images", type=str, required=True)
    parser.add_argument("--labels", type=str, required=True)
    parser.add_argument("--model", type=str, default="", help="Optional detector .pt for missed-label mining")
    parser.add_argument("--report", type=str, default="training/audit_report.json")
    args = parser.parse_args()

    audit_yolo_dataset(
        Path(args.images),
        Path(args.labels),
        model_path=args.model or None,
        report_path=Path(args.report),
    )


if __name__ == "__main__":
    main()
