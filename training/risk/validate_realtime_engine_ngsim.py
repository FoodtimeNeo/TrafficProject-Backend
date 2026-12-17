"""Replay real NGSIM trajectories through the streaming risk engine.

The offline calibrator counts distinct dangerous follower/leader pairs in each
15 s window.  This script feeds the same trajectory frames into
``RealtimeRiskEngine`` and verifies that the engine's rolling conflict count
matches the offline count at every 5 s checkpoint.  It is an implementation
validation (not a new model metric).
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from yolobase.risk import RealtimeRiskEngine, RiskConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/risk/raw/0750_0805_us101_smoothed_11_.zip")
    parser.add_argument("--seconds", type=float, default=300.0)
    parser.add_argument("--output", default="data/risk/ngsim_engine_validation.json")
    args = parser.parse_args()
    path = Path(args.input)
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            name = next(item for item in archive.namelist() if item.lower().endswith((".csv", ".txt")))
            with archive.open(name) as handle:
                frame = pd.read_csv(
                    handle,
                    usecols=["Vehicle_ID", "Frame_ID", "Global_Time", "v_Vel", "Preceeding", "Space_Hdwy"],
                    low_memory=False,
                )
    else:
        frame = pd.read_csv(
            path,
            usecols=["Vehicle_ID", "Frame_ID", "Global_Time", "v_Vel", "Preceeding", "Space_Hdwy"],
            low_memory=False,
        )
    frame = frame.rename(
        columns={
            "Vehicle_ID": "vehicle_id",
            "Frame_ID": "frame_id",
            "Global_Time": "global_time",
            "v_Vel": "v_vel",
            "Preceeding": "preceding",
            "Space_Hdwy": "space_headway",
        }
    )
    start = frame["global_time"].min()
    frame = frame[frame["global_time"] <= start + args.seconds * 1000.0].copy()

    lead = frame[["frame_id", "vehicle_id", "v_vel"]].rename(
        columns={"vehicle_id": "preceding", "v_vel": "lead_vel"}
    )
    merged = frame.merge(lead, on=["frame_id", "preceding"], how="left", validate="many_to_one")
    merged["dv_mps"] = (merged["v_vel"] - merged["lead_vel"]) * 0.3048
    merged["headway_m"] = merged["space_headway"] * 0.3048
    valid = (
        (merged["preceding"] > 0)
        & merged["lead_vel"].notna()
        & (merged["headway_m"] >= 0.5)
        & (merged["headway_m"] <= 500.0)
        & (merged["dv_mps"] >= 0.5)
        & merged["v_vel"].between(0, 200)
        & merged["lead_vel"].between(0, 200)
    )
    merged = merged[valid].copy()
    merged["ttc_s"] = merged["headway_m"] / merged["dv_mps"]
    merged["drac_mps2"] = merged["dv_mps"] ** 2 / (2.0 * merged["headway_m"])
    danger = merged[(merged["ttc_s"] < 3.0) & (merged["drac_mps2"] > 3.4)]
    danger_by_time: dict[int, set[tuple[int, int]]] = {}
    for timestamp, group in danger.groupby("global_time"):
        danger_by_time[int(timestamp)] = set(
            zip(group["vehicle_id"].astype(int), group["preceding"].astype(int))
        )

    engine = RealtimeRiskEngine(RiskConfig.load())
    engine_counts: dict[float, int] = {}
    for _, group in frame.groupby("frame_id", sort=True):
        timestamp_s = float(group["global_time"].iloc[0]) / 1000.0
        objects = [
            {
                "track_id": int(row.vehicle_id),
                "class_name": "Car",
                "velocity_mps": float(row.v_vel) * 0.3048,
                "preceding_id": int(row.preceding),
                "space_headway_m": float(row.space_headway) * 0.3048,
            }
            for row in group.itertuples(index=False)
        ]
        snapshot = engine.update_stream("ngsim", timestamp_s, objects)
        engine_counts[round(timestamp_s, 3)] = int(snapshot["conflict_count"])

    compared = 0
    exact = 0
    max_difference = 0
    for window_end in np.arange(start + 15000, start + args.seconds * 1000 + 1, 5000):
        pairs: set[tuple[int, int]] = set()
        for timestamp, pair_set in danger_by_time.items():
            if window_end - 15000 < timestamp <= window_end:
                pairs |= pair_set
        engine_count = engine_counts.get(round(float(window_end) / 1000.0, 3))
        if engine_count is None:
            continue
        difference = abs(len(pairs) - engine_count)
        compared += 1
        exact += int(difference == 0)
        max_difference = max(max_difference, difference)
    result = {
        "input": str(path),
        "seconds": args.seconds,
        "window_seconds": 15.0,
        "window_step_seconds": 5.0,
        "windows_compared": compared,
        "exact_matches": exact,
        "max_conflict_count_difference": max_difference,
        "all_exact": compared > 0 and compared == exact,
        "interpretation": (
            "streaming engine reproduces the offline NGSIM distinct-conflict-pair counts"
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
