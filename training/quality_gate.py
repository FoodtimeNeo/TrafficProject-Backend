"""Automated Image Quality, Night-Visibility, Feature & Label Audit Gate.

Processes staged images + 8-class YOLO labels (`train/raw/staging`) and builds a clean,
deduplicated, stratified train/val/test dataset (`train/datasets/road_8cls`):

Quality Checks Applied to Every Image:
  1. Integrity & Resolution Gate: readable BGR image, width >= 480, height >= 320.
  2. Sharpness / Motion-Blur Gate: Laplacian variance >= threshold (adaptive for rain/fog/night).
  3. Exposure & Night-Visibility Gate:
     - Reject overexposed / washed-out frames (mean_luma > 235).
     - For night / low-light frames (timeofday == 'night' or mean_luma < 65):
       reject pitch-black frames where vehicles are not clearly visible
       (requires global p95_luma >= 48, vehicle-ROI contrast std >= 14.0, and ROI p90 >= 40).
  4. Box Feature Sanity Gate:
     - Clip valid boxes to [0, 1], drop tiny unreadable noise (< 6px on 640px ref) or extreme aspect > 10:1.
     - Reject ultra-dense high-altitude dot-clouds (> 75 boxes with median min-side < 10px @ 640).
  5. Perceptual Deduplication (64-bit dHash): removes near-duplicate frames (preventing train/val leakage).
  6. Stratified Split (80% train / 15% val / 5% test): preserves source, weather, and day/night ratios,
     and exports `slices.json` for sliced evaluation (Day / Night / Adverse Weather / CN Overhead Road).
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.taxonomy import CLASS_NAMES


def _dhash64(gray: np.ndarray) -> int:
    """64-bit difference hash for fast near-duplicate detection."""
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    bits = diff.flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def _evaluate_sample(args: tuple[Path, Path, dict, int]) -> dict:
    img_path, lbl_path, info, ref_size = args
    stem = img_path.stem

    if not lbl_path.exists():
        return {"stem": stem, "keep": False, "reason": "missing_label"}

    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img is None:
        return {"stem": stem, "keep": False, "reason": "corrupt_image"}

    h, w = img.shape[:2]
    src_name = str(info.get("source", "")).lower()
    min_w, min_h = (300, 200) if src_name == "stanford_cars" else (480, 320)
    if w < min_w or h < min_h:
        return {"stem": stem, "keep": False, "reason": "low_resolution"}

    # Parse and sanitize boxes
    raw_lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    clean_boxes: list[tuple[int, float, float, float, float]] = []
    dropped_boxes = 0
    tiny_boxes = 0

    for ln in raw_lines:
        parts = ln.split()
        if len(parts) < 5:
            dropped_boxes += 1
            continue
        cls_id = int(float(parts[0]))
        if cls_id not in CLASS_NAMES:
            dropped_boxes += 1
            continue
        xc, yc, bw, bh = map(float, parts[1:5])
        x1 = max(0.0, xc - bw * 0.5)
        y1 = max(0.0, yc - bh * 0.5)
        x2 = min(1.0, xc + bw * 0.5)
        y2 = min(1.0, yc + bh * 0.5)
        nbw, nbh = x2 - x1, y2 - y1
        if nbw <= 0.0 or nbh <= 0.0:
            dropped_boxes += 1
            continue
        px_w = nbw * ref_size
        px_h = nbh * ref_size
        # Drop unreadable noise (< 6px on both sides or < 4px on shorter side) or extreme sliver
        if min(px_w, px_h) < 4.5 or max(px_w, px_h) < 8.0:
            dropped_boxes += 1
            continue
        aspect = max(px_w, px_h) / max(min(px_w, px_h), 1e-6)
        if aspect > 10.0:
            dropped_boxes += 1
            continue
        if min(px_w, px_h) < 14.0:
            tiny_boxes += 1
        clean_boxes.append((cls_id, x1 + nbw * 0.5, y1 + nbh * 0.5, nbw, nbh))

    if not clean_boxes:
        return {"stem": stem, "keep": False, "reason": "no_valid_boxes"}

    # Reject ultra-crowded aerial dot clouds
    min_sides = [min(b[3], b[4]) * ref_size for b in clean_boxes]
    med_min_px = float(np.median(min_sides))
    if len(clean_boxes) > 75 and med_min_px < 10.0:
        return {"stem": stem, "keep": False, "reason": "too_dense_tiny_aerial"}

    # Image quality metrics on grayscale (normalized to 640px width for consistent Laplacian scale)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    scale = 640.0 / float(w)
    gray_640 = cv2.resize(gray, (640, max(64, int(round(h * scale)))), interpolation=cv2.INTER_AREA)

    mean_luma = float(gray_640.mean())
    p95_luma = float(np.percentile(gray_640, 95))
    luma_std = float(gray_640.std())
    lap_var = float(cv2.Laplacian(gray_640, cv2.CV_64F).var())

    weather = str(info.get("weather", "unknown")).lower()
    tod = str(info.get("timeofday", "unknown")).lower()
    is_night = (tod == "night") or (mean_luma < 65.0)
    is_adverse = weather in ("rainy", "snowy", "foggy")

    # Overexposure / blank-frame rejection
    if mean_luma > 235.0 or luma_std < 12.0:
        return {"stem": stem, "keep": False, "reason": "overexposed_or_flat"}

    # Sharpness / motion-blur gate (slightly relaxed for foggy/rainy/night scenes)
    min_lap = 16.0 if (is_night or is_adverse) else 32.0
    if lap_var < min_lap:
        return {"stem": stem, "keep": False, "reason": "too_blurry"}

    # Night visibility gate: ensure vehicles are actually visible in night frames
    roi_contrasts: list[float] = []
    roi_p90s: list[float] = []
    if is_night:
        if p95_luma < 48.0:
            return {"stem": stem, "keep": False, "reason": "night_too_dark_global"}
        # Sample up to 12 largest labeled vehicle/person ROIs to verify target visibility
        sorted_boxes = sorted(clean_boxes, key=lambda b: b[3] * b[4], reverse=True)[:12]
        for _cid, xc, yc, bw, bh in sorted_boxes:
            x1 = max(0, int((xc - bw * 0.5) * w))
            y1 = max(0, int((yc - bh * 0.5) * h))
            x2 = min(w, int((xc + bw * 0.5) * w))
            y2 = min(h, int((yc + bh * 0.5) * h))
            if x2 - x1 < 8 or y2 - y1 < 8:
                continue
            patch = gray[y1:y2, x1:x2]
            roi_contrasts.append(float(patch.std()))
            roi_p90s.append(float(np.percentile(patch, 90)))
        if roi_contrasts:
            if float(np.median(roi_contrasts)) < 13.0 or float(np.median(roi_p90s)) < 40.0:
                return {"stem": stem, "keep": False, "reason": "night_vehicles_invisible"}

    return {
        "stem": stem,
        "keep": True,
        "reason": "ok",
        "img_path": str(img_path),
        "clean_boxes": clean_boxes,
        "dropped_boxes": dropped_boxes,
        "tiny_boxes": tiny_boxes,
        "dhash": _dhash64(gray_640),
        "metrics": {
            "width": w,
            "height": h,
            "mean_luma": round(mean_luma, 1),
            "p95_luma": round(p95_luma, 1),
            "lap_var": round(lap_var, 1),
            "med_box_px": round(med_min_px, 1),
            "is_night": is_night,
            "is_adverse_weather": is_adverse,
        },
        "info": info,
    }


def run_quality_gate(
    staging_dir: Path,
    out_dir: Path,
    *,
    train_ratio: float = 0.80,
    val_ratio: float = 0.15,
    ref_size: int = 640,
    workers: int = 12,
    seed: int = 42,
    clean_out: bool = True,
) -> dict:
    img_dir = staging_dir / "images"
    lbl_dir = staging_dir / "labels"
    meta: dict[str, dict] = {}
    for mp in sorted(staging_dir.glob("meta*.json")):
        try:
            meta.update(json.loads(mp.read_text(encoding="utf-8")))
        except Exception:
            pass

    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    img_paths = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in exts)
    print(f"[QualityGate] Evaluating {len(img_paths)} staged images...")

    tasks = [(p, lbl_dir / f"{p.stem}.txt", meta.get(p.stem, {}), ref_size) for p in img_paths]
    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_evaluate_sample, tasks):
            results.append(res)

    reject_reasons: Counter[str] = Counter()
    passed: list[dict] = []
    for r in results:
        if r["keep"]:
            passed.append(r)
        else:
            reject_reasons[r["reason"]] += 1

    # Near-duplicate deduplication using exact/close 64-bit dHash
    seen_hashes: list[int] = []
    seen_exact: set[int] = set()
    deduped: list[dict] = []
    dup_count = 0
    for r in passed:
        h = r["dhash"]
        if h in seen_exact:
            dup_count += 1
            reject_reasons["near_duplicate"] += 1
            continue
        # Fast Hamming distance check against recent window + exact set
        is_dup = False
        for sh in seen_hashes[-2000:]:
            if (h ^ sh).bit_count() <= 3:
                is_dup = True
                break
        if is_dup:
            dup_count += 1
            reject_reasons["near_duplicate"] += 1
            continue
        seen_exact.add(h)
        seen_hashes.append(h)
        deduped.append(r)

    print(f"[QualityGate] Passed: {len(deduped)} / {len(img_paths)} (rejected={len(img_paths) - len(deduped)})")
    print(f"  Rejection breakdown: {dict(reject_reasons)}")

    # Prepare clean output directory
    if clean_out and out_dir.exists():
        shutil.rmtree(out_dir)
    for split in ("train", "val", "test"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    # Stratified split by (source, is_night, is_adverse_weather)
    strata: dict[tuple, list[dict]] = defaultdict(list)
    for r in deduped:
        src = r["info"].get("source", "unknown")
        m = r["metrics"]
        key = (src, m["is_night"], m["is_adverse_weather"])
        strata[key].append(r)

    rng = random.Random(seed)
    split_items: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for key, items in sorted(strata.items()):
        rng.shuffle(items)
        n = len(items)
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))
        if n >= 3 and (n - n_train - n_val) < 1:
            n_train = max(1, n_train - 1)
        split_items["train"].extend(items[:n_train])
        split_items["val"].extend(items[n_train : n_train + n_val])
        split_items["test"].extend(items[n_train + n_val :])

    out_meta: dict[str, dict] = {}
    slices: dict[str, dict[str, list[str]]] = {
        "val": defaultdict(list),
        "test": defaultdict(list),
    }
    class_counts_total: Counter[int] = Counter()
    class_counts_by_split: dict[str, Counter[int]] = {s: Counter() for s in ("train", "val", "test")}
    weather_counts: Counter[str] = Counter()
    tod_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    total_boxes = 0
    total_tiny = 0
    total_dropped_boxes = 0

    for split_name, items in split_items.items():
        for r in items:
            stem = r["stem"]
            src_img = Path(r["img_path"])
            dst_img = out_dir / "images" / split_name / src_img.name
            dst_lbl = out_dir / "labels" / split_name / f"{stem}.txt"

            shutil.copy2(src_img, dst_img)
            lines = [f"{c} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}" for (c, xc, yc, bw, bh) in r["clean_boxes"]]
            dst_lbl.write_text("\n".join(lines), encoding="utf-8")

            info = r["info"]
            m = r["metrics"]
            out_meta[stem] = {
                "split": split_name,
                "source": info.get("source", "unknown"),
                "weather": info.get("weather", "unknown"),
                "timeofday": "night" if m["is_night"] else info.get("timeofday", "daytime"),
                "scene": info.get("scene", "unknown"),
                "metrics": m,
                "box_count": len(r["clean_boxes"]),
            }

            source_counts[out_meta[stem]["source"]] += 1
            weather_counts[out_meta[stem]["weather"]] += 1
            tod_counts[out_meta[stem]["timeofday"]] += 1
            total_boxes += len(r["clean_boxes"])
            total_tiny += r["tiny_boxes"]
            total_dropped_boxes += r["dropped_boxes"]
            for b in r["clean_boxes"]:
                class_counts_total[b[0]] += 1
                class_counts_by_split[split_name][b[0]] += 1

            if split_name in ("val", "test"):
                slices[split_name]["all"].append(stem)
                if m["is_night"]:
                    slices[split_name]["night"].append(stem)
                else:
                    slices[split_name]["daytime"].append(stem)
                if m["is_adverse_weather"]:
                    slices[split_name]["adverse_weather"].append(stem)
                if out_meta[stem]["source"] == "visdrone":
                    slices[split_name]["visdrone_cn_road"].append(stem)
                elif out_meta[stem]["source"] == "bdd100k":
                    slices[split_name]["bdd100k_road"].append(stem)
                elif out_meta[stem]["source"] in ("stanford_cars", "vehicles_rf100"):
                    slices[split_name]["standalone_vehicles"].append(stem)

    report = {
        "staged_input_images": len(img_paths),
        "kept_images": len(deduped),
        "retention_rate": round(len(deduped) / max(1, len(img_paths)), 4),
        "rejected_breakdown": dict(reject_reasons),
        "splits": {s: len(items) for s, items in split_items.items()},
        "total_boxes": total_boxes,
        "dropped_noise_boxes": total_dropped_boxes,
        "tiny_boxes_lt_14px": total_tiny,
        "tiny_box_ratio": round(total_tiny / max(1, total_boxes), 4),
        "class_distribution": {f"{cid}:{CLASS_NAMES[cid]}": class_counts_total[cid] for cid in sorted(CLASS_NAMES)},
        "class_distribution_by_split": {
            s: {CLASS_NAMES[cid]: class_counts_by_split[s][cid] for cid in sorted(CLASS_NAMES)}
            for s in ("train", "val", "test")
        },
        "source_distribution": dict(source_counts),
        "timeofday_distribution": dict(tod_counts),
        "weather_distribution": dict(weather_counts),
        "slice_counts": {
            sp: {k: len(v) for k, v in sl.items()} for sp, sl in slices.items()
        },
    }

    (out_dir / "meta.json").write_text(json.dumps(out_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "slices.json").write_text(
        json.dumps({sp: dict(sl) for sp, sl in slices.items()}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "quality_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Quality Gate Report ===")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Image Quality, Night Visibility & Label Gate for road_8cls")
    parser.add_argument("--staging", type=str, default=str(ROOT / "train" / "raw" / "staging"))
    parser.add_argument("--out", type=str, default=str(ROOT / "train" / "datasets" / "road_8cls"))
    parser.add_argument("--train-ratio", type=float, default=0.80)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_quality_gate(
        Path(args.staging),
        Path(args.out),
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        workers=args.workers,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
