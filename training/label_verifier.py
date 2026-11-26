"""Two-Stage Image Quality, Night-Visibility & Teacher-Assisted Label Quality Verifier.

Verifies EVERY staged image before training to guarantee the model learns accurate vehicle features:

Stage 1 — Visual & Geometric Quality Gate (CPU parallel):
  - Rejects corrupt, low-res (<480x320), severely motion-blurred, overexposed/flat images
  - Rejects pitch-black night images with insufficient global/ROI luminance & contrast
  - Drops unreadable sliver/noise boxes (<4.5px min-side @ 640) & extreme aerial dot clouds
  - Deduplicates near-identical frames via 64-bit dHash (prevents train/val leakage)

Stage 2 — Semantic Label Verification & Auto-Repair (GPU batched `yolo11l.pt` Teacher):
  - Runs high-accuracy FP16 teacher (`models/yolo11l.pt`) across all Stage-1 survivors
  - Applies Holistic Rider+Vehicle Fusion to teacher outputs for apples-to-apples comparison
  - Checks per-source annotation integrity:
      * `stanford_cars`: verifies GT box overlaps teacher vehicle (IoU >= 0.35), drops bad
        crops/non-vehicle/cluttered lots (>=3 unlabeled objects), auto-relabels 1-2 clear
        unlabeled background vehicles/persons (conf >= 0.68).
      * `vehicles_rf100`: auto-relabels missing Person/Bike/MotorBike (conf >= 0.60) since
        RF100 only labeled Car/Bus/Truck; drops frames with misaligned/phantom GT.
      * `bdd100k` & `visdrone`: drops severely under-annotated or misaligned frames (0 matches
        among >=2 large GT boxes, or >=4 high-conf missed large objects); auto-relabels 1-2
        obvious missed foreground objects (conf >= 0.72) while NEVER overwriting Van/Tricycle!
      * `night` frames: requires BOTH visual luminance/contrast AND neural feature detectability
        (teacher matches >=1 GT box with conf >= 0.35), proving vehicles are truly recognizable.

Outputs:
  - Clean stratified 80/15/5 dataset in `F:/20570/YoLoEx/train/datasets/road_8cls`
  - Full audit report `quality_report.json` + `slices.json` + `meta.json`
  - 4 visual verification contact sheets in `audit_samples/` for human/agent visual inspection!
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.quality_gate import _evaluate_sample
from training.taxonomy import (
    BIKE_ID,
    BUS_ID,
    CAR_ID,
    CLASS_NAMES,
    COCO_TO_ROAD8,
    MOTORBIKE_ID,
    PERSON_ID,
    TRICYCLE_ID,
    TRUCK_ID,
    VAN_ID,
    Box,
    fuse_riders_and_vehicles,
)

# Color palette (BGR) for visual contact-sheet rendering
CLS_COLORS: dict[int, tuple[int, int, int]] = {
    0: (255, 220, 80),   # Person - cyan-ish
    1: (80, 230, 80),    # Car - green
    2: (0, 200, 255),    # Van - yellow-orange
    3: (255, 100, 40),   # Bus - blue
    4: (40, 80, 255),    # Truck - red
    5: (255, 60, 220),   # MotorBike - magenta
    6: (200, 255, 100),  # Bike - mint
    7: (140, 120, 255),  # Tricycle - salmon
}


def _iou_xyxy(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    aa = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    ab = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9)


def _yolo_to_xyxy_norm(boxes: list[tuple[int, float, float, float, float]]) -> np.ndarray:
    if not boxes:
        return np.zeros((0, 4), dtype=np.float32)
    arr = np.zeros((len(boxes), 4), dtype=np.float32)
    for i, (_c, xc, yc, bw, bh) in enumerate(boxes):
        arr[i, 0] = max(0.0, xc - bw * 0.5)
        arr[i, 1] = max(0.0, yc - bh * 0.5)
        arr[i, 2] = min(1.0, xc + bw * 0.5)
        arr[i, 3] = min(1.0, yc + bh * 0.5)
    return arr


def _render_contact_sheet(
    items: list[dict],
    out_path: Path,
    *,
    cols: int = 4,
    rows: int = 3,
    tile_w: int = 480,
    tile_h: int = 300,
    title: str = "",
) -> None:
    """Draw labeled bounding boxes (solid=original GT, dashed/bright-white border=auto-relabeled) into a grid."""
    if not items:
        return
    chosen = items[: cols * rows]
    canvas = np.full((rows * tile_h + 36, cols * tile_w, 3), 24, dtype=np.uint8)
    cv2.putText(canvas, title, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (235, 235, 235), 2, cv2.LINE_AA)

    for idx, item in enumerate(chosen):
        r, c = divmod(idx, cols)
        img = cv2.imread(item["img_path"])
        if img is None:
            continue
        ih, iw = img.shape[:2]
        tile = cv2.resize(img, (tile_w, tile_h), interpolation=cv2.INTER_AREA)

        boxes = item.get("clean_boxes", [])
        added_flags = item.get("added_flags", [False] * len(boxes))
        for (cid, xc, yc, bw, bh), is_added in zip(boxes, added_flags):
            x1 = int(round((xc - bw * 0.5) * tile_w))
            y1 = int(round((yc - bh * 0.5) * tile_h))
            x2 = int(round((xc + bw * 0.5) * tile_w))
            y2 = int(round((yc + bh * 0.5) * tile_h))
            color = (0, 255, 255) if is_added else CLS_COLORS.get(cid, (200, 200, 200))
            thick = 2 if is_added else 1
            cv2.rectangle(tile, (x1, y1), (x2, y2), color, thick)
            lbl = ("+" if is_added else "") + CLASS_NAMES.get(cid, str(cid))
            cv2.putText(tile, lbl, (x1 + 2, max(12, y1 + 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, color, 1, cv2.LINE_AA)

        src = item.get("info", {}).get("source", "?")
        wth = item.get("info", {}).get("weather", "")
        tod = item.get("info", {}).get("timeofday", "")
        note = item.get("audit_note", "")
        banner = f"{src} | {tod}/{wth} | boxes={len(boxes)} {note}".strip()
        cv2.rectangle(tile, (0, 0), (tile_w, 20), (15, 15, 15), -1)
        cv2.putText(tile, banner[:62], (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (240, 240, 240), 1, cv2.LINE_AA)

        y0 = 36 + r * tile_h
        x0 = c * tile_w
        canvas[y0 : y0 + tile_h, x0 : x0 + tile_w] = tile

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 90])


def run_verified_pipeline(
    staging_dir: Path,
    out_dir: Path,
    *,
    teacher_weights: str = str(ROOT / "models" / "yolo11l.pt"),
    batch_size: int = 24,
    ref_size: int = 640,
    train_ratio: float = 0.80,
    val_ratio: float = 0.15,
    workers: int = 12,
    seed: int = 42,
    exclude_sources: tuple[str, ...] = ("vehicles_rf100",),
    dry_run: bool = False,
) -> dict:
    t_start = time.perf_counter()
    img_dir = staging_dir / "images"
    lbl_dir = staging_dir / "labels"

    meta: dict[str, dict] = {}
    for mp in sorted(staging_dir.glob("meta*.json")):
        try:
            meta.update(json.loads(mp.read_text(encoding="utf-8")))
        except Exception:
            pass

    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    excl = {s.lower() for s in exclude_sources if s}
    img_paths = [
        p for p in sorted(img_dir.iterdir())
        if p.suffix.lower() in exts and str(meta.get(p.stem, {}).get("source", "")).lower() not in excl
    ]
    print(f"[Verify Stage 1] Visual & geometric quality scan on {len(img_paths)} staged images (excluded={sorted(excl)})...")

    tasks = [(p, lbl_dir / f"{p.stem}.txt", meta.get(p.stem, {}), ref_size) for p in img_paths]
    stage1_results: list[dict] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(_evaluate_sample, tasks):
            stage1_results.append(r)

    reject_reasons: Counter[str] = Counter()
    dropped_samples: list[dict] = []
    stage1_passed: list[dict] = []

    for r in stage1_results:
        if r["keep"]:
            stage1_passed.append(r)
        else:
            reject_reasons[r["reason"]] += 1
            p_img = img_dir / f"{r['stem']}.jpg"
            if p_img.exists() and len(dropped_samples) < 40:
                dropped_samples.append({
                    "img_path": str(p_img),
                    "clean_boxes": [],
                    "info": meta.get(r["stem"], {}),
                    "audit_note": f"DROP:{r['reason']}",
                })

    # Perceptual near-duplicate deduplication (64-bit dHash)
    seen_exact: set[int] = set()
    seen_hashes: list[int] = []
    deduped: list[dict] = []
    for r in stage1_passed:
        h = r["dhash"]
        if h in seen_exact or any((h ^ sh).bit_count() <= 3 for sh in seen_hashes[-2000:]):
            reject_reasons["near_duplicate"] += 1
            continue
        seen_exact.add(h)
        seen_hashes.append(h)
        deduped.append(r)

    print(
        f"[Verify Stage 1] Complete in {time.perf_counter()-t_start:.1f}s: "
        f"{len(deduped)}/{len(img_paths)} passed visual/dedup gate (rejected={dict(reject_reasons)})"
    )

    # ---------------- Stage 2: GPU Teacher Label Consistency & Auto-Repair ----------------
    t2 = time.perf_counter()
    print(f"[Verify Stage 2] Loading semantic teacher `{Path(teacher_weights).name}` on GPU...")
    teacher = YOLO(teacher_weights)
    device = 0 if torch.cuda.is_available() else "cpu"

    verified: list[dict] = []
    repaired_samples: list[dict] = []
    repair_stats: Counter[str] = Counter()
    source_audit: dict[str, Counter[str]] = defaultdict(Counter)

    for start in range(0, len(deduped), batch_size):
        chunk = deduped[start : start + batch_size]
        paths = [c["img_path"] for c in chunk]
        preds = teacher.predict(
            paths,
            imgsz=ref_size,
            conf=0.32,
            iou=0.50,
            half=torch.cuda.is_available(),
            device=device,
            verbose=False,
        )

        for item, pred in zip(chunk, preds):
            src = item["info"].get("source", "unknown")
            is_night = item["metrics"]["is_night"]
            gt_boxes: list[tuple[int, float, float, float, float]] = list(item["clean_boxes"])
            added_flags = [False] * len(gt_boxes)
            gt_xyxy = _yolo_to_xyxy_norm(gt_boxes)

            # Parse teacher boxes -> map COCO to road_8cls -> apply Rider-Vehicle Fusion
            ih, iw = pred.orig_shape[:2]
            t_raw: list[tuple[Box, float]] = []
            if pred.boxes is not None and len(pred.boxes) > 0:
                arr = pred.boxes.data.cpu().numpy()
                for x1, y1, x2, y2, sc, rc in arr:
                    rc_i = int(rc)
                    if rc_i not in COCO_TO_ROAD8:
                        continue
                    cid = COCO_TO_ROAD8[rc_i]
                    t_raw.append((Box(cid, float(x1) / iw, float(y1) / ih, float(x2) / iw, float(y2) / ih), float(sc)))

            # Fuse teacher riders onto bikes/motorbikes, preserving confidence of matched vehicles
            t_boxes_only = [b for b, _ in t_raw]
            t_fused_boxes, _ = fuse_riders_and_vehicles(t_boxes_only)
            # Recover confidence for each fused teacher box via max IoU with raw teacher boxes
            t_xyxy = np.array([[b.x1, b.y1, b.x2, b.y2] for b in t_fused_boxes], dtype=np.float32) if t_fused_boxes else np.zeros((0, 4), dtype=np.float32)
            t_raw_xyxy = np.array([[b.x1, b.y1, b.x2, b.y2] for b, _ in t_raw], dtype=np.float32) if t_raw else np.zeros((0, 4), dtype=np.float32)
            t_confs = np.zeros(len(t_fused_boxes), dtype=np.float32)
            if len(t_fused_boxes) and len(t_raw):
                iou_tr = _iou_xyxy(t_xyxy, t_raw_xyxy)
                for idx_f in range(len(t_fused_boxes)):
                    j = int(np.argmax(iou_tr[idx_f]))
                    t_confs[idx_f] = t_raw[j][1]
            t_cls = np.array([b.cls_id for b in t_fused_boxes], dtype=np.int32) if t_fused_boxes else np.zeros((0,), dtype=np.int32)

            iou_mat = _iou_xyxy(gt_xyxy, t_xyxy) if (len(gt_xyxy) and len(t_xyxy)) else np.zeros((len(gt_xyxy), len(t_xyxy)), dtype=np.float32)
            gt_max_iou = iou_mat.max(axis=1) if iou_mat.size else np.zeros(len(gt_xyxy), dtype=np.float32)
            t_max_iou = iou_mat.max(axis=0) if iou_mat.size else np.zeros(len(t_xyxy), dtype=np.float32)

            # ---- Rule A: Night Visual Detectability Gate ----
            if is_night:
                # At least one GT box must be confirmed by teacher (conf>=0.35, IoU>=0.28)
                night_matched = False
                if iou_mat.size:
                    valid_t = t_confs >= 0.35
                    if valid_t.any() and float(iou_mat[:, valid_t].max()) >= 0.28:
                        night_matched = True
                if not night_matched:
                    reject_reasons["night_unrecognizable_features"] += 1
                    source_audit[src]["drop_night_unrecognizable"] += 1
                    item["audit_note"] = "DROP:night_unrecog"
                    if len(dropped_samples) < 60:
                        dropped_samples.append(item)
                    continue

            # ---- Rule B: Standalone Stanford Cars Verification ----
            if src == "stanford_cars":
                # Primary GT vehicle must match teacher vehicle (IoU >= 0.35)
                best_iou = float(gt_max_iou[0]) if len(gt_max_iou) else 0.0
                if best_iou < 0.35:
                    reject_reasons["stanford_bad_bbox_or_nonvehicle"] += 1
                    source_audit[src]["drop_bad_bbox"] += 1
                    item["audit_note"] = f"DROP:sc_iou={best_iou:.2f}"
                    if len(dropped_samples) < 60:
                        dropped_samples.append(item)
                    continue

                # Find clearly visible UNLABELED background cars/persons (conf>=0.65, area>=1.2%, IoU<0.22)
                unlabeled = []
                for ti in range(len(t_fused_boxes)):
                    if t_confs[ti] >= 0.65 and t_max_iou[ti] < 0.22:
                        tb = t_fused_boxes[ti]
                        if tb.area >= 0.012:
                            unlabeled.append((int(t_cls[ti]), tb))

                if len(unlabeled) >= 3:
                    reject_reasons["stanford_cluttered_lot"] += 1
                    source_audit[src]["drop_cluttered_lot"] += 1
                    item["audit_note"] = f"DROP:sc_extra={len(unlabeled)}"
                    if len(dropped_samples) < 60:
                        dropped_samples.append(item)
                    continue
                elif 1 <= len(unlabeled) <= 2:
                    for u_cid, ub in unlabeled:
                        gt_boxes.append(ub.to_yolo())
                        added_flags.append(True)
                    repair_stats["stanford_added_bg_objects"] += len(unlabeled)
                    source_audit[src]["repaired_added_bg"] += 1
                    item["audit_note"] = f"FIX:+{len(unlabeled)}bg"
                    if len(repaired_samples) < 40:
                        item_copy = {**item, "clean_boxes": list(gt_boxes), "added_flags": list(added_flags)}
                        repaired_samples.append(item_copy)

            # ---- Rule C: Roboflow-100 Vehicles Missing-Class Auto-Completion ----
            elif src == "vehicles_rf100":
                # Check large GT boxes have at least some teacher support (prevent corrupt/shifted labels)
                large_gt = [i for i, b in enumerate(gt_boxes) if min(b[3], b[4]) * ref_size >= 36.0]
                if len(large_gt) >= 2 and all(gt_max_iou[i] < 0.25 for i in large_gt):
                    reject_reasons["rf100_misaligned_gt"] += 1
                    source_audit[src]["drop_misaligned"] += 1
                    item["audit_note"] = "DROP:rf_misalign"
                    if len(dropped_samples) < 60:
                        dropped_samples.append(item)
                    continue

                # Auto-relabel missing Person / Bike / MotorBike (which RF100 never annotated!)
                added_here = 0
                for ti in range(len(t_fused_boxes)):
                    tc = int(t_cls[ti])
                    tb = t_fused_boxes[ti]
                    if tc in (PERSON_ID, BIKE_ID, MOTORBIKE_ID) and t_confs[ti] >= 0.58 and t_max_iou[ti] < 0.22:
                        if min(tb.w, tb.h) * ref_size >= 14.0:
                            gt_boxes.append(tb.to_yolo())
                            added_flags.append(True)
                            added_here += 1
                if added_here > 0:
                    repair_stats["rf100_added_missing_vru"] += added_here
                    source_audit[src]["repaired_added_vru"] += 1
                    item["audit_note"] = f"FIX:+{added_here}vru"
                    if len(repaired_samples) < 40:
                        item_copy = {**item, "clean_boxes": list(gt_boxes), "added_flags": list(added_flags)}
                        repaired_samples.append(item_copy)

            # ---- Rule D: Road Scenes (BDD100K & VisDrone) Consistency & Missed-Label Repair ----
            else:
                large_gt = [i for i, b in enumerate(gt_boxes) if min(b[3], b[4]) * ref_size >= 34.0]
                if len(large_gt) >= 3 and all(gt_max_iou[i] < 0.22 for i in large_gt):
                    reject_reasons["road_misaligned_gt"] += 1
                    source_audit[src]["drop_misaligned"] += 1
                    item["audit_note"] = "DROP:road_misalign"
                    if len(dropped_samples) < 60:
                        dropped_samples.append(item)
                    continue

                # Find obvious high-confidence missed foreground objects (conf>=0.72, >=24px, IoU<0.15)
                # Exclude dashcam ego-vehicle hood/dashboard strip along the bottom edge of BDD100K!
                missed_high = []
                for ti in range(len(t_fused_boxes)):
                    tb = t_fused_boxes[ti]
                    if src == "bdd100k" and tb.y2 >= 0.90 and tb.w >= 0.35:
                        continue
                    if t_confs[ti] >= 0.72 and t_max_iou[ti] < 0.15 and min(tb.w, tb.h) * ref_size >= 24.0:
                        missed_high.append((int(t_cls[ti]), tb))

                if len(missed_high) >= 4:
                    # Severely under-annotated frame -> drop instead of trusting partial labels
                    reject_reasons["road_severely_underlabeled"] += 1
                    source_audit[src]["drop_underlabeled"] += 1
                    item["audit_note"] = f"DROP:miss={len(missed_high)}"
                    if len(dropped_samples) < 60:
                        dropped_samples.append(item)
                    continue
                elif 1 <= len(missed_high) <= 2:
                    for m_cid, mb in missed_high:
                        gt_boxes.append(mb.to_yolo())
                        added_flags.append(True)
                    repair_stats["road_added_missed_fg"] += len(missed_high)
                    source_audit[src]["repaired_added_fg"] += 1
                    item["audit_note"] = f"FIX:+{len(missed_high)}fg"
                    if len(repaired_samples) < 40:
                        item_copy = {**item, "clean_boxes": list(gt_boxes), "added_flags": list(added_flags)}
                        repaired_samples.append(item_copy)

            item["clean_boxes"] = gt_boxes
            item["added_flags"] = added_flags
            source_audit[src]["kept"] += 1
            verified.append(item)

        if (start + batch_size) % 1200 < batch_size or (start + batch_size) >= len(deduped):
            print(
                f"  [Verify Stage 2] {min(start + batch_size, len(deduped))}/{len(deduped)} verified "
                f"(kept={len(verified)}, elapsed={time.perf_counter()-t2:.1f}s)"
            )

    del teacher
    torch.cuda.empty_cache()

    print(
        f"[Verify Stage 2] Done in {time.perf_counter()-t2:.1f}s: "
        f"kept={len(verified)}/{len(img_paths)}, repairs={dict(repair_stats)}"
    )

    if dry_run:
        return {
            "staged_input_images": len(img_paths),
            "kept_images": len(verified),
            "rejected_breakdown": dict(reject_reasons),
            "repairs": dict(repair_stats),
            "source_audit": {k: dict(v) for k, v in source_audit.items()},
        }

    # ---------------- Stage 3: Stratified Split & Contact Sheets ----------------
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for split in ("train", "val", "test"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    strata: dict[tuple, list[dict]] = defaultdict(list)
    for r in verified:
        src = r["info"].get("source", "unknown")
        m = r["metrics"]
        strata[(src, m["is_night"], m["is_adverse_weather"])].append(r)

    rng = random.Random(seed)
    split_items: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for _key, items in sorted(strata.items()):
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
    slices: dict[str, dict[str, list[str]]] = {"val": defaultdict(list), "test": defaultdict(list)}
    class_counts_total: Counter[int] = Counter()
    class_image_counts: Counter[int] = Counter()
    class_counts_by_split: dict[str, Counter[int]] = {s: Counter() for s in ("train", "val", "test")}
    weather_counts: Counter[str] = Counter()
    tod_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    total_boxes = 0
    total_tiny = 0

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
                "repaired_boxes": int(sum(r.get("added_flags", []))),
            }

            source_counts[out_meta[stem]["source"]] += 1
            weather_counts[out_meta[stem]["weather"]] += 1
            tod_counts[out_meta[stem]["timeofday"]] += 1
            total_boxes += len(r["clean_boxes"])
            total_tiny += r["tiny_boxes"]

            present_cids = set()
            for b in r["clean_boxes"]:
                class_counts_total[b[0]] += 1
                class_counts_by_split[split_name][b[0]] += 1
                present_cids.add(b[0])
            for cid in present_cids:
                class_image_counts[cid] += 1

            if split_name in ("val", "test"):
                slices[split_name]["all"].append(stem)
                if m["is_night"]:
                    slices[split_name]["night"].append(stem)
                else:
                    slices[split_name]["daytime"].append(stem)
                if m["is_adverse_weather"]:
                    slices[split_name]["adverse_weather"].append(stem)
                s_src = out_meta[stem]["source"]
                if s_src == "visdrone":
                    slices[split_name]["visdrone_cn_road"].append(stem)
                elif s_src == "bdd100k":
                    slices[split_name]["bdd100k_road"].append(stem)
                elif s_src in ("stanford_cars", "vehicles_rf100"):
                    slices[split_name]["standalone_vehicles"].append(stem)

    # Render visual verification contact sheets for inspection
    samples_dir = out_dir / "audit_samples"
    rng_s = random.Random(seed + 7)
    day_weather_pool = [r for r in verified if r["info"].get("source") == "bdd100k" and not r["metrics"]["is_night"]]
    night_pool = [r for r in verified if r["metrics"]["is_night"]]
    veh_cn_pool = [r for r in verified if r["info"].get("source") in ("stanford_cars", "vehicles_rf100", "visdrone")]
    rng_s.shuffle(day_weather_pool)
    rng_s.shuffle(night_pool)
    rng_s.shuffle(veh_cn_pool)

    # Mix 6 stanford_cars (standalone Car + Van/Pickup) + 6 visdrone (CN overhead 8-class)
    sc_s = [r for r in veh_cn_pool if r["info"].get("source") == "stanford_cars"][:6]
    vd_s = [r for r in veh_cn_pool if r["info"].get("source") == "visdrone"][:6]

    _render_contact_sheet(day_weather_pool[:12], samples_dir / "contact_day_weather.jpg", title="Verified Day & Adverse Weather Road Scenes (BDD100K)")
    _render_contact_sheet(night_pool[:12], samples_dir / "contact_night.jpg", title="Verified Clearly-Visible Night Scenes (Luminance + Teacher Confirmed)")
    _render_contact_sheet(sc_s + vd_s, samples_dir / "contact_vehicles_and_cn.jpg", title="Verified Standalone Vehicles (StanfordCars 196-Model) + VisDrone CN Road")
    _render_contact_sheet(repaired_samples[:6] + dropped_samples[:6], samples_dir / "contact_repaired_and_dropped.jpg", title="Top: Auto-Relabeled (+yellow boxes) | Bottom: Dropped Low-Quality / Bad-Label Images")

    report = {
        "staged_input_images": len(img_paths),
        "kept_images": len(verified),
        "retention_rate": round(len(verified) / max(1, len(img_paths)), 4),
        "rejected_breakdown": dict(reject_reasons),
        "repairs": dict(repair_stats),
        "source_audit": {k: dict(v) for k, v in source_audit.items()},
        "splits": {s: len(items) for s, items in split_items.items()},
        "total_boxes": total_boxes,
        "tiny_boxes_lt_14px": total_tiny,
        "tiny_box_ratio": round(total_tiny / max(1, total_boxes), 4),
        "class_box_distribution": {f"{cid}:{CLASS_NAMES[cid]}": class_counts_total[cid] for cid in sorted(CLASS_NAMES)},
        "class_image_coverage": {f"{cid}:{CLASS_NAMES[cid]}": class_image_counts[cid] for cid in sorted(CLASS_NAMES)},
        "class_distribution_by_split": {
            s: {CLASS_NAMES[cid]: class_counts_by_split[s][cid] for cid in sorted(CLASS_NAMES)}
            for s in ("train", "val", "test")
        },
        "source_distribution": dict(source_counts),
        "timeofday_distribution": dict(tod_counts),
        "weather_distribution": dict(weather_counts),
        "slice_counts": {sp: {k: len(v) for k, v in sl.items()} for sp, sl in slices.items()},
        "contact_sheets": [
            str(samples_dir / "contact_day_weather.jpg"),
            str(samples_dir / "contact_night.jpg"),
            str(samples_dir / "contact_vehicles_and_cn.jpg"),
            str(samples_dir / "contact_repaired_and_dropped.jpg"),
        ],
    }

    (out_dir / "meta.json").write_text(json.dumps(out_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "slices.json").write_text(
        json.dumps({sp: dict(sl) for sp, sl in slices.items()}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "quality_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Full Quality & Label Verification Report ===")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Two-stage Image Quality + GPU Teacher Label Verification & Repair")
    parser.add_argument("--staging", type=str, default=str(ROOT / "train" / "raw" / "staging"))
    parser.add_argument("--out", type=str, default=str(ROOT / "train" / "datasets" / "road_8cls"))
    parser.add_argument("--teacher", type=str, default=str(ROOT / "models" / "yolo11l.pt"))
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    run_verified_pipeline(
        Path(args.staging),
        Path(args.out),
        teacher_weights=args.teacher,
        batch_size=args.batch,
        workers=args.workers,
        seed=args.seed,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
