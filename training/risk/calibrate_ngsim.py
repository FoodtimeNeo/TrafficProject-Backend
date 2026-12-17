"""Calibrate the real-time surrogate-safety risk index on real NGSIM data.

Input: one or more NGSIM US-101 trajectory files (zip or csv/txt), in the
original NGSIM schema or the Savitzky-Golay smoothed mirror schema.  The script
computes TTC/DRAC conflict episodes, aggregates *distinct conflicting pairs*
over 15-second windows with a 5-second step, and emits a calibration JSON used
by ``yolobase.risk``.

Usage (from the repository root):

    python training/risk/calibrate_ngsim.py \
        --input data/risk/raw/0750_0805_us101_smoothed_11_.zip \
                data/risk/raw/0805_0820_us101_smoothed_11_.zip \
                data/risk/raw/0820_0835_us101_smoothed_11_.zip \
        --output configs/realtime_risk_calibration.json

The last input is used as a hold-out validation segment, unless
``--calibration-segments`` is given.  The calibration scale maps the q99 of
the reference window conflict-count distribution to 0.75.  The output is an
index, not a crash probability.
"""

from __future__ import annotations

import argparse
import json
import math
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

NO_PRECEDING = 0
TTC_THRESHOLD_S = 3.0
DRAC_THRESHOLD_MPS2 = 3.4
MIN_CLOSING_SPEED_MPS = 0.5
MIN_HEADWAY_M = 0.5
MAX_HEADWAY_M = 500.0
WINDOW_S = 15.0
STEP_S = 5.0
QUANTILE_RISK = 0.75


@dataclass
class SegmentStats:
    name: str
    rows: int
    vehicles: int
    frames: int
    duration_s: float
    danger_rows: int
    conflict_episodes: int
    window_counts: list[int]
    risk_values: list[float]

    def to_dict(self) -> dict:
        values = np.asarray(self.window_counts, dtype=float)
        return {
            "name": self.name,
            "rows": self.rows,
            "vehicles": self.vehicles,
            "frames": self.frames,
            "duration_s": round(self.duration_s, 1),
            "danger_rows": self.danger_rows,
            "conflict_episodes": self.conflict_episodes,
            "windows": int(len(values)),
            "window_conflict_count": {
                "mean": round(float(values.mean()), 4) if len(values) else 0.0,
                "std": round(float(values.std(ddof=0)), 4) if len(values) else 0.0,
                "p50": round(float(np.quantile(values, 0.50)), 4) if len(values) else 0.0,
                "p90": round(float(np.quantile(values, 0.90)), 4) if len(values) else 0.0,
                "p95": round(float(np.quantile(values, 0.95)), 4) if len(values) else 0.0,
                "p99": round(float(np.quantile(values, 0.99)), 4) if len(values) else 0.0,
                "max": int(values.max()) if len(values) else 0,
            },
            "window_risk": {
                "mean": round(float(np.mean(self.risk_values)), 4) if self.risk_values else 0.0,
                "p95": round(float(np.quantile(self.risk_values, 0.95)), 4) if self.risk_values else 0.0,
                "p99": round(float(np.quantile(self.risk_values, 0.99)), 4) if self.risk_values else 0.0,
                "max": round(float(max(self.risk_values)), 4) if self.risk_values else 0.0,
            },
        }


def _read_trajectory(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            names = [name for name in archive.namelist() if name.lower().endswith((".csv", ".txt"))]
            if not names:
                raise ValueError(f"no CSV/TXT inside {path}")
            with archive.open(names[0]) as handle:
                return pd.read_csv(handle, low_memory=False)
    return pd.read_csv(path, low_memory=False)


def _canonicalize(df: pd.DataFrame) -> pd.DataFrame:
    aliases = {
        "Vehicle_ID": "vehicle_id",
        "Frame_ID": "frame_id",
        "Global_Time": "global_time",
        "v_Vel": "v_vel",
        "v_Acc": "v_acc",
        "v_Length": "v_length",
        "Preceding": "preceding",
        "Preceeding": "preceding",
        "Space_Headway": "space_headway",
        "Space_Hdwy": "space_headway",
        "Time_Headway": "time_headway",
        "Time_Hdwy": "time_headway",
        "Lane_ID": "lane_id",
    }
    out = df.rename(columns={k: v for k, v in aliases.items() if k in df.columns})
    required = {"vehicle_id", "frame_id", "global_time", "v_vel", "preceding", "space_headway"}
    missing = required - set(out.columns)
    if missing:
        raise ValueError(f"missing NGSIM columns: {sorted(missing)}; available={list(df.columns)}")
    return out


def _time_to_ms(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    # Some NGSIM exports (Peachtree) store seconds instead of milliseconds.
    median = float(values.dropna().median()) if values.notna().any() else 0.0
    multiplier = 1000.0 if 0 < median < 1e11 else 1.0
    return values * multiplier


def _conflict_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Return rows with a dangerous follower/leader pair and their metrics."""

    lead = df[["frame_id", "vehicle_id", "v_vel"]].rename(
        columns={"vehicle_id": "preceding", "v_vel": "lead_vel"}
    )
    merged = df.merge(lead, on=["frame_id", "preceding"], how="left", validate="many_to_one")
    merged["dv_mps"] = (merged["v_vel"] - merged["lead_vel"]) * 0.3048
    merged["headway_m"] = merged["space_headway"] * 0.3048
    valid = (
        (merged["preceding"] != NO_PRECEDING)
        & merged["preceding"].notna()
        & merged["lead_vel"].notna()
        & (merged["headway_m"] >= MIN_HEADWAY_M)
        & (merged["headway_m"] <= MAX_HEADWAY_M)
        & (merged["dv_mps"] >= MIN_CLOSING_SPEED_MPS)
        & (merged["v_vel"].between(0, 200))
        & (merged["lead_vel"].between(0, 200))
    )
    merged = merged.loc[valid].copy()
    if merged.empty:
        return merged
    merged["ttc_s"] = merged["headway_m"] / merged["dv_mps"]
    merged["drac_mps2"] = (merged["dv_mps"] ** 2) / (2.0 * merged["headway_m"])
    danger = (
        merged["ttc_s"] < TTC_THRESHOLD_S
    ) & (merged["drac_mps2"] > DRAC_THRESHOLD_MPS2)
    return merged.loc[danger].copy()


def _window_counts(
    danger: pd.DataFrame,
    time_ms: pd.Series,
) -> tuple[list[int], list[float]]:
    start_ms = float(time_ms.min())
    stop_ms = float(time_ms.max())
    counts: list[int] = []
    risks: list[float] = []
    danger_times = danger["global_time"].to_numpy(dtype=np.int64)
    pair_codes = (
        danger["vehicle_id"].astype(np.int64).to_numpy() * 100000
        + danger["preceding"].astype(np.int64).to_numpy()
    ) if not danger.empty else np.empty(0, dtype=np.int64)
    for window_end in np.arange(start_ms + WINDOW_S * 1000.0, stop_ms + 1.0, STEP_S * 1000.0):
        mask = (danger_times > window_end - WINDOW_S * 1000.0) & (danger_times <= window_end)
        count = int(np.unique(pair_codes[mask]).size) if mask.any() else 0
        counts.append(count)
        risks.append(0.0 if count == 0 else float(1.0 - math.exp(-count / 1.0)))
    return counts, risks


def _episode_count(danger: pd.DataFrame, cooldown_ms: int = 2000) -> int:
    if danger.empty:
        return 0
    frame = danger[["vehicle_id", "preceding", "global_time"]].sort_values(
        ["vehicle_id", "preceding", "global_time"]
    ).copy()
    previous_time = frame.groupby(["vehicle_id", "preceding"])["global_time"].shift(1)
    new_episode = previous_time.isna() | ((frame["global_time"] - previous_time) > cooldown_ms)
    return int(new_episode.sum())


def analyse_segment(path: Path) -> SegmentStats:
    df = _canonicalize(_read_trajectory(path))
    df["global_time"] = _time_to_ms(df["global_time"])
    df = df.dropna(subset=["global_time", "vehicle_id", "frame_id", "preceding", "space_headway", "v_vel"])
    df = df.drop_duplicates(["vehicle_id", "frame_id"])
    danger = _conflict_rows(df)
    counts, risks = _window_counts(danger, df["global_time"])
    return SegmentStats(
        name=path.name,
        rows=int(len(df)),
        vehicles=int(df["vehicle_id"].nunique()),
        frames=int(df["frame_id"].nunique()),
        duration_s=float((df["global_time"].max() - df["global_time"].min()) / 1000.0),
        danger_rows=int(len(danger)),
        conflict_episodes=_episode_count(danger),
        window_counts=counts,
        risk_values=risks,
    )


def _apply_scale(counts: Iterable[int], scale: float) -> list[float]:
    return [0.0 if count <= 0 else float(1.0 - math.exp(-count / scale)) for count in counts]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", required=True, help="NGSIM trajectory zip/csv/txt files")
    parser.add_argument("--output", default="configs/realtime_risk_calibration.json")
    parser.add_argument("--calibration-segments", type=int, default=None,
                        help="Number of input files used for calibration; remaining files are holdout")
    parser.add_argument("--source-name", default="NGSIM US-101")
    parser.add_argument("--processed-output", default="", help="Optional CSV for per-window counts")
    args = parser.parse_args()

    paths = [Path(item) for item in args.input]
    stats = [analyse_segment(path) for path in paths]
    calib_n = args.calibration_segments if args.calibration_segments is not None else max(1, len(stats) - 1)
    calibration_stats = stats[:calib_n]
    validation_stats = stats[calib_n:]
    calibration_counts = [count for item in calibration_stats for count in item.window_counts]
    if not calibration_counts:
        raise SystemExit("no 15-second windows were produced")
    q99 = float(np.quantile(np.asarray(calibration_counts, dtype=float), 0.99))
    q95 = float(np.quantile(np.asarray(calibration_counts, dtype=float), 0.95))
    q50 = float(np.quantile(np.asarray(calibration_counts, dtype=float), 0.50))
    scale = q99 / math.log(1.0 / (1.0 - QUANTILE_RISK))
    if not math.isfinite(scale) or scale <= 0:
        scale = 1.0
    # Recompute risks for report using the calibrated scale.
    for item in stats:
        item.risk_values = _apply_scale(item.window_counts, scale)

    payload = {
        "version": "ngsim-us101-q99-0.75",
        "method": "surrogate_safety_conflict_episode_index",
        "thresholds": {
            "ttc_s": TTC_THRESHOLD_S,
            "drac_mps2": DRAC_THRESHOLD_MPS2,
            "min_closing_speed_mps": MIN_CLOSING_SPEED_MPS,
            "min_space_headway_m": MIN_HEADWAY_M,
            "max_space_headway_m": MAX_HEADWAY_M,
            "min_track_age_s": 0.2,
        },
        "window": {
            "duration_s": WINDOW_S,
            "step_s": STEP_S,
            "risk_scale": round(scale, 6),
            "quantile": "q99",
            "quantile_risk": QUANTILE_RISK,
            "conflict_definition": "distinct (follower, leader) pairs with TTC<3 s and DRAC>3.4 m/s^2",
        },
        "levels": {"normal": 0.25, "busy": 0.5, "risk": 0.75},
        "source": {
            "name": args.source_name,
            "official_url": "https://data.transportation.gov/Automobiles/Next-Generation-Simulation-NGSIM-Vehicle-Trajector/8ect-6jqj",
            "mirror": "https://github.com/Rim-El-Ballouli/NGSIM-US-101-trajectory-dataset-smoothing",
            "mirror_preprocessing": "Savitzky-Golay window 11 (public NGSIM US-101 derivative)",
            "license": "CC BY-SA 3.0 (official NGSIM data portal)",
            "segments": [path.name for path in paths],
            "note": (
                "Risk is a relative surrogate-conflict index calibrated on real NGSIM trajectories; "
                "it is not a calibrated probability of a crash. The NGSIM Space_Headway field is "
                "front-to-front spacing in feet; the script converts it and v_Vel to SI units."
            ),
        },
        "calibration": {
            "segments_used": [item.name for item in calibration_stats],
            "windows": int(len(calibration_counts)),
            "window_conflict_count": {
                "p50": round(q50, 4),
                "p95": round(q95, 4),
                "p99": round(q99, 4),
                "quantile_rule": f"q99 / ln(1/(1-{QUANTILE_RISK}))",
            },
            "scale": round(scale, 6),
            "per_segment": [item.to_dict() for item in calibration_stats],
        },
        "validation": {
            "segments": [item.name for item in validation_stats],
            "per_segment": [item.to_dict() for item in validation_stats],
        },
        "risk_definition": (
            "risk = 1 - exp(-N/scale), where N is the number of distinct conflicting "
            "follower/leader pairs in the trailing 15 s window."
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {output}; q95={q95:.3f}, q99={q99:.3f}, scale={scale:.3f}")
    if args.processed_output:
        rows = []
        for item in stats:
            for index, (count, risk) in enumerate(zip(item.window_counts, item.risk_values), 1):
                rows.append({"segment": item.name, "window_index": index, "conflict_count": count, "risk": risk})
        Path(args.processed_output).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(args.processed_output, index=False)
        print(f"Wrote {args.processed_output}")


if __name__ == "__main__":
    main()
