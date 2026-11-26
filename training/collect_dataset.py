"""Multi-Source 8-Class Road Traffic Dataset Collector.

Downloads, unifies, and applies holistic Rider-Vehicle Box Fusion across:
  1. BDD100K (`dgural/bdd100k`): Real road scenes with rich weather/lighting metadata
     (clear, overcast, partly cloudy, rainy, snowy, foggy; daytime, dawn/dusk, night).
  2. VisDrone2019-DET (`silveroupti/VisDrone`): Chinese overhead/roadside traffic covering
     all 8 classes including Van, Tricycle, MotorBike, Bike, Bus, Truck, Car, Person (day & night).

Outputs into a unified staging directory (default: `F:/20570/YoLoEx/train/raw/staging`):
  - `images/*.jpg`
  - `labels/*.txt` (8-class YOLO format with Rider+Vehicle fused)
  - `meta.json` (per-image source, weather, timeofday, original dimensions, fusion counters)

Next step: run `python training/quality_gate.py` to filter blur, pitch-black night frames,
deduplicate, and produce the stratified train/val/test split in `train/datasets/road_8cls`.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import sys
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.taxonomy import (
    BDD100K_TO_ROAD8,
    BIKE_ID,
    BUS_ID,
    MOTORBIKE_ID,
    PERSON_ID,
    TRICYCLE_ID,
    TRUCK_ID,
    VAN_ID,
    VISDRONE_TO_ROAD8,
    Box,
    format_yolo_lines,
    fuse_riders_and_vehicles,
)


def _bdd_priority_score(dets: list[dict]) -> float:
    """Prioritize frames containing rare/vulnerable road classes (bus, truck, bike, moto, person)."""
    labels = [d.get("label", "") for d in dets]
    score = 0.0
    for lb in labels:
        if lb in ("bicycle", "motorcycle", "rider"):
            score += 4.0
        elif lb in ("bus", "truck"):
            score += 2.5
        elif lb == "pedestrian":
            score += 1.0
        elif lb == "car":
            score += 0.1
    return score


def collect_bdd100k(
    staging_img_dir: Path,
    staging_lbl_dir: Path,
    meta: dict[str, dict],
    *,
    target_count: int = 2600,
    workers: int = 12,
    seed: int = 42,
) -> dict:
    """Stratified collection from `dgural/bdd100k` across weather and time-of-day."""
    print(f"[BDD100K] Loading samples.json (target={target_count})...")
    samples_json = hf_hub_download("dgural/bdd100k", "samples.json", repo_type="dataset")
    with open(samples_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    samples = data.get("samples", [])

    # Bucket samples by (timeofday, weather)
    buckets: dict[str, list[dict]] = defaultdict(list)
    for s in samples:
        dets = s.get("detections", {}).get("detections", []) if isinstance(s.get("detections"), dict) else []
        # Keep only frames with at least one relevant road object
        has_road = any(d.get("label") in BDD100K_TO_ROAD8 or d.get("label") == "rider" for d in dets)
        if not has_road:
            continue
        weather = (s.get("weather") or {}).get("label", "undefined") or "undefined"
        tod = (s.get("timeofday") or {}).get("label", "undefined") or "undefined"
        if weather == "foggy":
            buckets["foggy"].append(s)
        elif weather == "rainy" and tod == "night":
            buckets["rainy_night"].append(s)
        elif weather == "rainy":
            buckets["rainy_day"].append(s)
        elif weather == "snowy" and tod == "night":
            buckets["snowy_night"].append(s)
        elif weather == "snowy":
            buckets["snowy_day"].append(s)
        elif tod == "night":
            buckets["night_clear"].append(s)
        elif tod == "dawn/dusk":
            buckets["dawn_dusk"].append(s)
        else:
            buckets["day_normal"].append(s)

    # Stratified quotas tuned for rich weather + clearly-visible night + balanced daylight
    # Oversample night slightly because Quality Gate will drop pitch-black frames!
    quotas = {
        "foggy": min(len(buckets["foggy"]), 50),
        "rainy_day": int(target_count * 0.14),
        "rainy_night": int(target_count * 0.08),
        "snowy_day": int(target_count * 0.14),
        "snowy_night": int(target_count * 0.06),
        "night_clear": int(target_count * 0.26),
        "dawn_dusk": int(target_count * 0.10),
        "day_normal": int(target_count * 0.22),
    }

    rng = random.Random(seed)
    selected: list[dict] = []
    seen_ids: set[str] = set()

    for bname, q in quotas.items():
        pool = buckets.get(bname, [])
        if not pool or q <= 0:
            continue
        # Sort top half by rare-class priority + random jitter for visual diversity
        scored = sorted(
            pool,
            key=lambda s: _bdd_priority_score(s.get("detections", {}).get("detections", [])) + rng.uniform(0, 3.0),
            reverse=True,
        )
        for s in scored[:q]:
            fp = s.get("filepath", "")
            if fp and fp not in seen_ids:
                seen_ids.add(fp)
                selected.append(s)

    # Top up from remaining samples if quotas fell short of target_count
    if len(selected) < target_count:
        remaining = [s for s in samples if s.get("filepath", "") not in seen_ids]
        rng.shuffle(remaining)
        for s in remaining:
            dets = s.get("detections", {}).get("detections", []) if isinstance(s.get("detections"), dict) else []
            if any(d.get("label") in BDD100K_TO_ROAD8 for d in dets):
                selected.append(s)
                seen_ids.add(s["filepath"])
                if len(selected) >= target_count:
                    break

    print(f"[BDD100K] Selected {len(selected)} stratified samples. Downloading & converting...")

    fusion_totals: Counter[str] = Counter()
    weather_counts: Counter[str] = Counter()
    tod_counts: Counter[str] = Counter()
    ok_count = 0
    fail_count = 0

    def _process_one(sample: dict) -> tuple[bool, str, dict | None, dict[str, int]]:
        rel_fp = sample.get("filepath", "")
        stem = f"bdd_{Path(rel_fp).stem}"
        out_img = staging_img_dir / f"{stem}.jpg"
        out_lbl = staging_lbl_dir / f"{stem}.txt"

        # Parse & fuse labels first (fast CPU)
        raw_dets = sample.get("detections", {}).get("detections", [])
        boxes: list[Box] = []
        for d in raw_dets:
            lbl = d.get("label", "")
            bb = d.get("bounding_box")
            if not bb or len(bb) != 4:
                continue
            x, y, w, h = map(float, bb)
            if w <= 1e-5 or h <= 1e-5:
                continue
            x1, y1, x2, y2 = max(0.0, x), max(0.0, y), min(1.0, x + w), min(1.0, y + h)
            if lbl == "rider":
                boxes.append(Box(PERSON_ID, x1, y1, x2, y2, is_explicit_rider=True))
            elif lbl in BDD100K_TO_ROAD8:
                boxes.append(Box(BDD100K_TO_ROAD8[lbl], x1, y1, x2, y2, is_explicit_rider=False))

        fused, fstats = fuse_riders_and_vehicles(boxes)
        if not fused:
            return False, stem, None, fstats

        # Download image if not already staged
        if not out_img.exists() or out_img.stat().st_size < 1024:
            try:
                cached = hf_hub_download("dgural/bdd100k", rel_fp, repo_type="dataset")
                out_img.write_bytes(Path(cached).read_bytes())
            except Exception:
                return False, stem, None, fstats

        out_lbl.write_text(format_yolo_lines(fused), encoding="utf-8")
        weather = (sample.get("weather") or {}).get("label", "unknown") or "unknown"
        tod = (sample.get("timeofday") or {}).get("label", "unknown") or "unknown"
        scene = (sample.get("scene") or {}).get("label", "unknown") or "unknown"
        md = {
            "source": "bdd100k",
            "weather": weather,
            "timeofday": tod,
            "scene": scene,
            "raw_file": rel_fp,
            "box_count": len(fused),
        }
        return True, stem, md, fstats

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_process_one, s) for s in selected]
        for idx, fut in enumerate(as_completed(futs), 1):
            ok, stem, md, fstats = fut.result()
            if ok and md is not None:
                ok_count += 1
                meta[stem] = md
                weather_counts[md["weather"]] += 1
                tod_counts[md["timeofday"]] += 1
                for k, v in fstats.items():
                    fusion_totals[k] += v
            else:
                fail_count += 1
            if idx % 400 == 0 or idx == len(selected):
                dt = time.perf_counter() - t0
                print(f"  [BDD100K] {idx}/{len(selected)} done (ok={ok_count}, fail={fail_count}, {dt:.1f}s)")

    return {
        "ok": ok_count,
        "fail": fail_count,
        "weather": dict(weather_counts),
        "timeofday": dict(tod_counts),
        "fusion": dict(fusion_totals),
    }


def _visdrone_priority_score(boxes: list[Box]) -> float:
    """Prefer frames with Van/Bus/Truck/Tricycle/MotorBike/Bike and moderate roadside box sizes."""
    if not boxes:
        return -1e9
    # Penalize ultra-high-altitude aerial crowds (>75 tiny dots with median size < 1.8% of image)
    sizes = [min(b.w, b.h) for b in boxes]
    med_sz = float(np.median(sizes))
    if len(boxes) > 80 and med_sz < 0.018:
        return -100.0
    if med_sz < 0.012:
        return -50.0

    score = min(med_sz * 120.0, 6.0)
    cls_set = {b.cls_id for b in boxes}
    if VAN_ID in cls_set:
        score += 4.5
    if TRICYCLE_ID in cls_set:
        score += 5.0
    if BUS_ID in cls_set:
        score += 4.0
    if TRUCK_ID in cls_set:
        score += 3.5
    if BIKE_ID in cls_set:
        score += 3.0
    if MOTORBIKE_ID in cls_set:
        score += 2.0
    # Slight bonus for moderate traffic density (4..45 objects)
    if 4 <= len(boxes) <= 45:
        score += 2.0
    return score


def collect_visdrone(
    raw_dir: Path,
    staging_img_dir: Path,
    staging_lbl_dir: Path,
    meta: dict[str, dict],
    *,
    target_count: int = 2400,
    seed: int = 42,
) -> dict:
    """Download `silveroupti/VisDrone` zip and extract curated roadside-view 8-class images."""
    print(f"[VisDrone] Fetching VisDrone_Dataset.zip (target={target_count})...")
    zip_path = hf_hub_download("silveroupti/VisDrone", "VisDrone_Dataset.zip", repo_type="dataset")
    print(f"[VisDrone] Zip ready at {zip_path}. Scanning entries...")

    rng = random.Random(seed)
    candidates: list[tuple[float, str, str, list[Box], dict[str, int]]] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        # Locate train and val image/label pairs inside the archive
        img_map: dict[str, str] = {}
        lbl_map: dict[str, str] = {}
        for n in names:
            nl = n.lower()
            if "test-dev" in nl or "__macosx" in nl:
                continue
            if "/images/" in nl and (nl.endswith(".jpg") or nl.endswith(".jpeg") or nl.endswith(".png")):
                key = Path(n).parent.parent.name + "/" + Path(n).stem
                img_map[key] = n
            elif "/labels/" in nl and nl.endswith(".txt"):
                key = Path(n).parent.parent.name + "/" + Path(n).stem
                lbl_map[key] = n

        common_keys = sorted(set(img_map.keys()) & set(lbl_map.keys()))
        print(f"[VisDrone] Found {len(common_keys)} labeled train+val images in archive.")

        for key in common_keys:
            raw_txt = zf.read(lbl_map[key]).decode("utf-8", errors="ignore")
            boxes: list[Box] = []
            for ln in raw_txt.splitlines():
                parts = ln.strip().split()
                if len(parts) < 5:
                    continue
                try:
                    raw_cls = int(float(parts[0]))
                    xc, yc, bw, bh = map(float, parts[1:5])
                except ValueError:
                    continue
                if raw_cls not in VISDRONE_TO_ROAD8 or bw <= 1e-5 or bh <= 1e-5:
                    continue
                mapped = VISDRONE_TO_ROAD8[raw_cls]
                # VisDrone class 1 ('people') = seated/riding person; treat as explicit rider candidate
                boxes.append(Box.from_yolo(mapped, xc, yc, bw, bh, is_explicit_rider=(raw_cls == 1)))

            fused, fstats = fuse_riders_and_vehicles(boxes)
            if not fused:
                continue
            sc = _visdrone_priority_score(fused)
            if sc < 0:
                continue
            candidates.append((sc + rng.uniform(0.0, 2.5), key, img_map[key], fused, fstats))

        # Sort by roadside quality + rare-class diversity score and select target_count
        candidates.sort(key=lambda x: x[0], reverse=True)
        chosen = candidates[:target_count]
        print(f"[VisDrone] Extracting {len(chosen)} curated roadside images (from {len(candidates)} qualified)...")

        fusion_totals: Counter[str] = Counter()
        tod_counts: Counter[str] = Counter()
        ok_count = 0

        for idx, (_sc, key, img_member, fused, fstats) in enumerate(chosen, 1):
            safe_stem = "vd_" + key.replace("/", "_")
            out_img = staging_img_dir / f"{safe_stem}.jpg"
            out_lbl = staging_lbl_dir / f"{safe_stem}.txt"

            raw_bytes = zf.read(img_member)
            # Quick luminance check to tag day vs night for VisDrone (which has no weather/tod JSON)
            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                continue
            mean_luma = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())
            tod = "night" if mean_luma < 62.0 else ("dawn/dusk" if mean_luma < 85.0 else "daytime")

            out_img.write_bytes(raw_bytes)
            out_lbl.write_text(format_yolo_lines(fused), encoding="utf-8")

            meta[safe_stem] = {
                "source": "visdrone",
                "weather": "unknown",
                "timeofday": tod,
                "scene": "cn_overhead_road",
                "raw_file": img_member,
                "box_count": len(fused),
            }
            tod_counts[tod] += 1
            for k, v in fstats.items():
                fusion_totals[k] += v
            ok_count += 1

            if idx % 500 == 0 or idx == len(chosen):
                print(f"  [VisDrone] {idx}/{len(chosen)} extracted")

    return {
        "ok": ok_count,
        "qualified_pool": len(candidates),
        "timeofday": dict(tod_counts),
        "fusion": dict(fusion_totals),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect and unify 8-class road dataset (BDD100K + VisDrone)")
    parser.add_argument("--out", type=str, default=str(ROOT / "train" / "raw" / "staging"))
    parser.add_argument("--bdd-target", type=int, default=2600, help="Target BDD100K images (up to 10000)")
    parser.add_argument("--visdrone-target", type=int, default=2400, help="Target VisDrone images (up to ~7000)")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-bdd", action="store_true")
    parser.add_argument("--skip-visdrone", action="store_true")
    args = parser.parse_args()

    staging = Path(args.out)
    img_dir = staging / "images"
    lbl_dir = staging / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    meta_path = staging / "meta.json"
    meta: dict[str, dict] = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = {}

    summary: dict[str, object] = {}
    if not args.skip_bdd:
        summary["bdd100k"] = collect_bdd100k(
            img_dir, lbl_dir, meta, target_count=args.bdd_target, workers=args.workers, seed=args.seed
        )
    if not args.skip_visdrone:
        summary["visdrone"] = collect_visdrone(
            staging.parent, img_dir, lbl_dir, meta, target_count=args.visdrone_target, seed=args.seed
        )

    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    summary["total_staged_images"] = len(meta)
    (staging / "collect_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== Collection Summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
