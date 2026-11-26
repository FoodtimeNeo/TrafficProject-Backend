"""Standalone Multi-Model, Multi-Color & Multi-Structure Vehicle Dataset Collector.

Complements road-scene datasets (BDD100K + VisDrone) with high-clarity standalone vehicle images
so the backbone learns strong morphological invariance across colors, makes, models, angles, and
body structures (Sedan/SUV/Hatchback/Coupe/Minivan/Pickup/Box-Truck/Semi-Truck/City-Bus/Coach):

  1. Stanford Cars (`iharabukhouski/stanford_cars`):
     - 196 fine-grained vehicle makes/models/body-types with exact hand-labeled tight bboxes
     - Uniformly samples across ALL 196 models (~650 diverse Car + ~200 diverse Van/Pickup)
  2. Roboflow-100 Vehicles (`LibreYOLO/vehicles-q0x2v`):
     - 12 fine-grained Bus & Truck & Car structure subtypes (`small/mid/big/l/m/s/xl truck`,
       `small/big/l/s bus`, `car`) mapped cleanly to `Car (1)`, `Bus (3)`, `Truck (4)`.

Writes directly into `train/raw/staging/{images,labels}` and `train/raw/staging/meta_vehicles.json`
so `training/quality_gate.py` automatically merges road scenes + standalone vehicles together.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import scipy.io
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.taxonomy import BUS_ID, CAR_ID, TRUCK_ID, VAN_ID

# Word-boundary regex so 'Vantage' or 'Caravan' is classified accurately (Van/Minivan/Pickup -> VAN_ID)
_VAN_PATTERN = re.compile(
    r"\b(minivan|van|caravan|sprinter|savana|econoline|pickup|crew cab|quad cab|regular cab|supercab|extended cab|double cab|club cab)\b",
    re.IGNORECASE,
)

# LibreYOLO/vehicles-q0x2v 12-class -> road_8cls
RF100_VEHICLES_TO_ROAD8: dict[int, int] = {
    0: BUS_ID,    # big bus
    1: TRUCK_ID,  # big truck
    2: BUS_ID,    # bus-l-
    3: BUS_ID,    # bus-s-
    4: CAR_ID,    # car
    5: TRUCK_ID,  # mid truck
    6: BUS_ID,    # small bus
    7: TRUCK_ID,  # small truck
    8: TRUCK_ID,  # truck-l-
    9: TRUCK_ID,  # truck-m-
    10: TRUCK_ID, # truck-s-
    11: TRUCK_ID, # truck-xl-
}


def collect_stanford_cars(
    staging_img_dir: Path,
    staging_lbl_dir: Path,
    meta: dict[str, dict],
    *,
    car_target: int = 650,
    van_target: int = 200,
    workers: int = 12,
    seed: int = 42,
) -> dict:
    """Download balanced standalone single-vehicle images across all 196 Stanford Cars models."""
    print(f"[StanfordCars] Loading official devkit metadata (car_target={car_target}, van_target={van_target})...")
    meta_mat = hf_hub_download("iharabukhouski/stanford_cars", "devkit/cars_meta.mat", repo_type="dataset")
    annos_mat = hf_hub_download("iharabukhouski/stanford_cars", "devkit/cars_train_annos.mat", repo_type="dataset")

    class_names = [str(x[0]) for x in scipy.io.loadmat(meta_mat)["class_names"][0]]
    annos = scipy.io.loadmat(annos_mat)["annotations"][0]

    by_model_car: dict[int, list[dict]] = defaultdict(list)
    by_model_van: dict[int, list[dict]] = defaultdict(list)

    for rec in annos:
        x1 = int(rec[0][0][0])
        y1 = int(rec[1][0][0])
        x2 = int(rec[2][0][0])
        y2 = int(rec[3][0][0])
        cls_1idx = int(rec[4][0][0]) - 1
        fname = str(rec[5][0])
        cname = class_names[cls_1idx]
        is_van = bool(_VAN_PATTERN.search(cname))
        item = {
            "fname": fname,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "model_name": cname,
            "road8_cls": VAN_ID if is_van else CAR_ID,
        }
        if is_van:
            by_model_van[cls_1idx].append(item)
        else:
            by_model_car[cls_1idx].append(item)

    rng = random.Random(seed)

    def _round_robin_sample(groups: dict[int, list[dict]], target: int) -> list[dict]:
        """Round-robin across all vehicle models to maximize make/model/color/body diversity."""
        keys = sorted(groups.keys())
        for k in keys:
            rng.shuffle(groups[k])
        picked: list[dict] = []
        round_idx = 0
        while len(picked) < target:
            added_any = False
            for k in keys:
                if round_idx < len(groups[k]):
                    picked.append(groups[k][round_idx])
                    added_any = True
                    if len(picked) >= target:
                        break
            if not added_any:
                break
            round_idx += 1
        return picked

    selected = _round_robin_sample(by_model_car, car_target) + _round_robin_sample(by_model_van, van_target)
    print(
        f"[StanfordCars] Selected {len(selected)} images across {len(by_model_car)} Car models & "
        f"{len(by_model_van)} Van/Pickup models. Downloading..."
    )

    ok_count = 0
    fail_count = 0
    cls_counts: Counter[int] = Counter()

    def _process_one(item: dict) -> tuple[bool, str, dict | None]:
        fname = item["fname"]
        stem = f"sc_{Path(fname).stem}"
        out_img = staging_img_dir / f"{stem}.jpg"
        out_lbl = staging_lbl_dir / f"{stem}.txt"

        if not out_img.exists() or out_img.stat().st_size < 1024:
            try:
                cached = hf_hub_download("iharabukhouski/stanford_cars", f"cars_train/{fname}", repo_type="dataset")
                out_img.write_bytes(Path(cached).read_bytes())
            except Exception:
                return False, stem, None

        img = cv2.imread(str(out_img))
        if img is None:
            return False, stem, None
        h, w = img.shape[:2]
        if w < 100 or h < 100:
            return False, stem, None

        x1 = max(0.0, min(float(w), float(item["x1"]))) / w
        y1 = max(0.0, min(float(h), float(item["y1"]))) / h
        x2 = max(0.0, min(float(w), float(item["x2"]))) / w
        y2 = max(0.0, min(float(h), float(item["y2"]))) / h
        bw = x2 - x1
        bh = y2 - y1
        if bw <= 0.02 or bh <= 0.02:
            return False, stem, None

        cid = item["road8_cls"]
        out_lbl.write_text(f"{cid} {x1 + bw * 0.5:.6f} {y1 + bh * 0.5:.6f} {bw:.6f} {bh:.6f}", encoding="utf-8")

        mean_luma = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())
        tod = "night" if mean_luma < 62.0 else "daytime"
        md = {
            "source": "stanford_cars",
            "weather": "clear",
            "timeofday": tod,
            "scene": "standalone_vehicle",
            "model_name": item["model_name"],
            "raw_file": f"cars_train/{fname}",
            "box_count": 1,
        }
        return True, stem, md

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_process_one, it) for it in selected]
        for idx, fut in enumerate(as_completed(futs), 1):
            ok, stem, md = fut.result()
            if ok and md is not None:
                ok_count += 1
                meta[stem] = md
                cls_counts[int((staging_lbl_dir / f"{stem}.txt").read_text().split()[0])] += 1
            else:
                fail_count += 1
            if idx % 200 == 0 or idx == len(selected):
                print(f"  [StanfordCars] {idx}/{len(selected)} done (ok={ok_count}, fail={fail_count}, {time.perf_counter()-t0:.1f}s)")

    return {
        "ok": ok_count,
        "fail": fail_count,
        "car_models": len(by_model_car),
        "van_models": len(by_model_van),
        "class_counts": dict(cls_counts),
    }


def collect_rf100_vehicles(
    staging_img_dir: Path,
    staging_lbl_dir: Path,
    meta: dict[str, dict],
    *,
    target_count: int = 500,
    workers: int = 12,
    seed: int = 42,
) -> dict:
    """Download multi-structure Bus/Truck/Car frames from `LibreYOLO/vehicles-q0x2v`."""
    print(f"[VehiclesRF100] Listing train files in LibreYOLO/vehicles-q0x2v (target={target_count})...")
    api = HfApi()
    img_files = [
        f.path
        for f in api.list_repo_tree("LibreYOLO/vehicles-q0x2v", path_in_repo="train/images", repo_type="dataset")
        if f.path.lower().endswith((".jpg", ".jpeg", ".png"))
    ]
    rng = random.Random(seed)
    rng.shuffle(img_files)
    # Inspect a slightly larger sample of labels first so we can prioritize Bus & Truck diversity
    probe_pool = img_files[: min(len(img_files), int(target_count * 1.4))]
    print(f"[VehiclesRF100] Downloading {len(probe_pool)} candidate labels to prioritize Bus/Truck diversity...")

    def _fetch_label(img_rel: str) -> tuple[str, list[tuple[int, float, float, float, float]]] | None:
        stem = Path(img_rel).stem
        lbl_rel = f"train/labels/{stem}.txt"
        try:
            lp = hf_hub_download("LibreYOLO/vehicles-q0x2v", lbl_rel, repo_type="dataset")
            boxes = []
            for ln in Path(lp).read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = ln.strip().split()
                if len(parts) < 5:
                    continue
                rc = int(float(parts[0]))
                if rc not in RF100_VEHICLES_TO_ROAD8:
                    continue
                xc, yc, bw, bh = map(float, parts[1:5])
                if bw <= 1e-4 or bh <= 1e-4:
                    continue
                boxes.append((RF100_VEHICLES_TO_ROAD8[rc], xc, yc, bw, bh))
            return (img_rel, boxes) if boxes else None
        except Exception:
            return None

    scored: list[tuple[float, str, list[tuple[int, float, float, float, float]]]] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_fetch_label, probe_pool):
            if res is None:
                continue
            img_rel, boxes = res
            cset = {b[0] for b in boxes}
            sc = (4.0 if BUS_ID in cset else 0.0) + (3.0 if TRUCK_ID in cset else 0.0) + (0.5 if CAR_ID in cset else 0.0)
            scored.append((sc + rng.uniform(0.0, 1.5), img_rel, boxes))

    scored.sort(key=lambda x: x[0], reverse=True)
    chosen = scored[:target_count]
    print(f"[VehiclesRF100] Downloading {len(chosen)} prioritized Bus/Truck/Car images...")

    ok_count = 0
    fail_count = 0
    cls_counts: Counter[int] = Counter()

    def _download_img(entry) -> tuple[bool, str, dict | None, list[int]]:
        _sc, img_rel, boxes = entry
        safe_stem = f"rfv_{Path(img_rel).stem[:48]}"
        out_img = staging_img_dir / f"{safe_stem}.jpg"
        out_lbl = staging_lbl_dir / f"{safe_stem}.txt"

        if not out_img.exists() or out_img.stat().st_size < 1024:
            try:
                cached = hf_hub_download("LibreYOLO/vehicles-q0x2v", img_rel, repo_type="dataset")
                out_img.write_bytes(Path(cached).read_bytes())
            except Exception:
                return False, safe_stem, None, []

        img = cv2.imread(str(out_img))
        if img is None:
            return False, safe_stem, None, []
        mean_luma = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())
        tod = "night" if mean_luma < 62.0 else "daytime"

        lines = [f"{c} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}" for (c, xc, yc, bw, bh) in boxes]
        out_lbl.write_text("\n".join(lines), encoding="utf-8")
        md = {
            "source": "vehicles_rf100",
            "weather": "clear",
            "timeofday": tod,
            "scene": "standalone_vehicle",
            "raw_file": img_rel,
            "box_count": len(boxes),
        }
        return True, safe_stem, md, [b[0] for b in boxes]

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_download_img, e) for e in chosen]
        for idx, fut in enumerate(as_completed(futs), 1):
            ok, stem, md, cids = fut.result()
            if ok and md is not None:
                ok_count += 1
                meta[stem] = md
                for c in cids:
                    cls_counts[c] += 1
            else:
                fail_count += 1
            if idx % 150 == 0 or idx == len(chosen):
                print(f"  [VehiclesRF100] {idx}/{len(chosen)} done (ok={ok_count}, fail={fail_count}, {time.perf_counter()-t0:.1f}s)")

    return {"ok": ok_count, "fail": fail_count, "box_class_counts": dict(cls_counts)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect standalone multi-model/color/structure vehicle datasets")
    parser.add_argument("--out", type=str, default=str(ROOT / "train" / "raw" / "staging"))
    parser.add_argument("--car-target", type=int, default=650, help="Stanford Cars Car images (>500 across ~166 models)")
    parser.add_argument("--van-target", type=int, default=200, help="Stanford Cars Van/Pickup images (~30 models)")
    parser.add_argument("--rf-target", type=int, default=500, help="Roboflow-100 multi-structure Bus/Truck/Car images")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    staging = Path(args.out)
    img_dir = staging / "images"
    lbl_dir = staging / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    meta_path = staging / "meta_vehicles.json"
    meta: dict[str, dict] = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = {}

    summary = {
        "stanford_cars": collect_stanford_cars(
            img_dir, lbl_dir, meta, car_target=args.car_target, van_target=args.van_target, workers=args.workers, seed=args.seed
        ),
        "vehicles_rf100": collect_rf100_vehicles(
            img_dir, lbl_dir, meta, target_count=args.rf_target, workers=args.workers, seed=args.seed
        ),
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    summary["total_standalone_vehicle_images"] = len(meta)
    (staging / "collect_vehicles_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== Standalone Vehicle Collection Summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
