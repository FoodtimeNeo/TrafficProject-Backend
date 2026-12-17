"""Build a real-label NYC road crash-risk dataset from public open data.

Inputs
------
- NYC Street Centerline (CSCL): public road geometry/attributes.
- NYC Motor Vehicle Collisions (2024-01-01 .. 2024-06-30): real crash labels.
- Open-Meteo hourly weather for New York, Jan-Jun 2024.

Task
----
For a (road, 15-minute time bin), predict whether at least one reportable crash
occurs on that road in the *next* 15-minute bin.  The feature timestamp is the
bin immediately before the target bin, so this is a genuine 15-minute-ahead
prediction task.

The output is a case-control sample (all positive road-bins and K randomly
sampled negative road-bins) suitable for gradient-boosted classifiers.  This is the real-data
replacement for the simulated ``compact_risk_dataset_simulated.csv`` that
previously backed the live risk service.

Usage::

    python training/risk/prepare_nyc_road_risk.py
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

LAT0 = 40.7
M_PER_DEG_LAT = 111_320.0
M_PER_DEG_LON = M_PER_DEG_LAT * math.cos(math.radians(LAT0))
FEATURE_START = pd.Timestamp("2024-01-01 00:00:00")
FEATURE_END = pd.Timestamp("2024-06-30 23:45:00")
BIN = pd.Timedelta(minutes=15)


def _load_centerline(path: Path) -> pd.DataFrame:
    rows: list[dict] = []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            rows.append(json.loads(line))
    frame = pd.DataFrame(rows)
    for column in [
        "posted_speed",
        "segmentlength",
        "streetwidth",
        "number_travel_lanes",
        "number_park_lanes",
        "number_total_lanes",
    ]:
        frame[column] = pd.to_numeric(frame.get(column), errors="coerce")
    # Keep only drivable motor-vehicle roadbeds (Street, Highway, Bridge, Tunnel,
    # Ramp, Alley, U-turn) with at least one motor-vehicle travel lane.
    keep = (
        frame["rw_type"].astype(str).isin(["1", "2", "3", "4", "9", "10", "13"])
        & frame["trafdir"].isin(["TW", "FT", "TF"])
        & frame["number_travel_lanes"].notna()
        & (frame["number_travel_lanes"] > 0)
    )
    roads = frame.loc[keep].reset_index(drop=True)
    return roads


def _line_parts(geom: object) -> list[list[list[float]]]:
    if not isinstance(geom, dict):
        return []
    if geom.get("type") == "LineString":
        return [geom.get("coordinates") or []]
    if geom.get("type") == "MultiLineString":
        return geom.get("coordinates") or []
    return []


def _project(lon: float, lat: float) -> tuple[float, float]:
    return lon * M_PER_DEG_LON, lat * M_PER_DEG_LAT


def _road_endpoints(roads: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    endpoints: list[tuple[float, float]] = []
    endpoint_roads: list[int] = []
    for road_pos, geom in enumerate(roads["the_geom"]):
        for coords in _line_parts(geom):
            if len(coords) < 2:
                continue
            for lon, lat in (coords[0], coords[-1]):
                x, y = _project(lon, lat)
                endpoints.append((x, y))
                endpoint_roads.append(road_pos)
    return np.asarray(endpoints, dtype=np.float64), np.asarray(endpoint_roads, dtype=np.int64)


def _add_node_degrees(roads: pd.DataFrame, radius_m: float = 20.0) -> pd.DataFrame:
    """Approximate node degree from street-centerline endpoints.

    The centerline is split at blockfaces; endpoints within ``radius_m`` are
    treated as one intersection.  For each road we expose the maximum and mean
    degree of its endpoint nodes.  This gives a transferable junction feature
    that can also be computed from the sandbox's explicit road graph.
    """

    endpoints, endpoint_roads = _road_endpoints(roads)
    n = len(endpoints)
    if n == 0:
        roads["node_degree_max"] = 1.0
        roads["node_degree_mean"] = 1.0
        return roads
    tree = cKDTree(endpoints)
    pairs = tree.query_pairs(r=radius_m, output_type="ndarray")
    if len(pairs):
        rows = np.concatenate([pairs[:, 0], pairs[:, 1], np.arange(n)])
        cols = np.concatenate([pairs[:, 1], pairs[:, 0], np.arange(n)])
        adjacency = coo_matrix((np.ones(len(rows), dtype=np.uint8), (rows, cols)), shape=(n, n))
        _, components = connected_components(adjacency, directed=False)
    else:
        components = np.arange(n)
    endpoint_frame = pd.DataFrame({"component": components, "road_pos": endpoint_roads})
    component_degree = (
        endpoint_frame.drop_duplicates(["component", "road_pos"])
        .groupby("component")["road_pos"]
        .size()
    )
    endpoint_degrees = component_degree.reindex(components).to_numpy()
    road_degrees = pd.DataFrame({"road_pos": endpoint_roads, "degree": endpoint_degrees})
    summary = road_degrees.groupby("road_pos")["degree"].agg(["max", "mean"])
    roads["node_degree_max"] = roads.index.map(summary["max"]).astype(float).fillna(1.0)
    roads["node_degree_mean"] = roads.index.map(summary["mean"]).astype(float).fillna(1.0)
    return roads


def _add_static_features(roads: pd.DataFrame, density_step_m: float) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    lat0 = LAT0
    points: list[tuple[float, float]] = []
    point_roads: list[int] = []
    lengths: list[float] = []
    mids: list[tuple[float, float]] = []
    for road_pos, geom in enumerate(roads["the_geom"]):
        total_length = 0.0
        part_mid_lon, part_mid_lat = math.nan, math.nan
        for coords in _line_parts(geom):
            if len(coords) < 2:
                continue
            for (lon1, lat1), (lon2, lat2) in zip(coords[:-1], coords[1:]):
                x1, y1 = _project(lon1, lat1)
                x2, y2 = _project(lon2, lat2)
                length = math.hypot(x2 - x1, y2 - y1)
                if length < 1e-6:
                    continue
                total_length += length
                steps = max(1, int(math.ceil(length / density_step_m)))
                for step in range(steps):
                    fraction = step / steps
                    points.append((x1 + (x2 - x1) * fraction, y1 + (y2 - y1) * fraction))
                    point_roads.append(road_pos)
            # include the last vertex
            lon, lat = coords[-1]
            x, y = _project(lon, lat)
            points.append((x, y))
            point_roads.append(road_pos)
            part_mid_lon = (coords[0][0] + coords[-1][0]) / 2.0
            part_mid_lat = (coords[0][1] + coords[-1][1]) / 2.0
        lengths.append(total_length)
        mids.append((part_mid_lat, part_mid_lon))
    roads["length_m"] = np.asarray(lengths, dtype=float)
    roads[["mid_lat", "mid_lon"]] = pd.DataFrame(mids, index=roads.index)
    roads["posted_speed_mph"] = roads["posted_speed"].fillna(25.0).astype(float)
    roads["lanes"] = roads["number_travel_lanes"].fillna(1.0).astype(float)
    roads["lane_km"] = roads["lanes"] * roads["length_m"] / 1000.0
    roads["oneway"] = (roads["trafdir"] != "TW").astype(int)
    roads["bike_lane_any"] = roads["bike_lane"].notna().astype(int)
    roads["truck_route_any"] = roads["truck_route_type"].notna().astype(int)
    return roads, np.asarray(points, dtype=np.float64), np.asarray(point_roads, dtype=np.int64)


def _load_crashes(path: Path) -> pd.DataFrame:
    crashes = pd.read_csv(path)
    crashes = crashes.dropna(subset=["latitude", "longitude"]).copy()
    crashes = crashes[
        crashes["latitude"].between(40.4, 41.0) & crashes["longitude"].between(-74.3, -73.6)
    ].copy()
    crashes["crash_ts"] = pd.to_datetime(
        crashes["crash_date"].astype(str).str.slice(0, 10) + " " + crashes["crash_time"].fillna("00:00"),
        errors="coerce",
    )
    crashes = crashes[
        crashes["crash_ts"].notna()
        & (crashes["crash_ts"] >= pd.Timestamp("2024-01-01"))
        & (crashes["crash_ts"] < pd.Timestamp("2024-07-01"))
    ].copy()
    crashes["crash_bin"] = crashes["crash_ts"].dt.floor("15min")
    return crashes


def _sample_negative_keys(
    n_pos: int,
    k: int,
    road_count: int,
    feature_indices: np.ndarray,
    n_features: int,
    positive_target_keys: set[int],
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample unique (road, feature-bin) negatives with no crash in the target bin."""

    need = n_pos * k
    selected: list[int] = []
    seen: set[int] = set()
    feature_indices = np.asarray(feature_indices, dtype=np.int64)
    while len(seen) < need:
        batch = max(need * 3, 50_000)
        roads = rng.integers(0, road_count, size=batch, dtype=np.int64)
        features = feature_indices[rng.integers(0, len(feature_indices), size=batch)]
        keys = roads * n_features + features
        target_keys = roads * (n_features + 1) + features + 1
        ok = np.array(
            [(int(key) not in positive_target_keys) for key in target_keys],
            dtype=bool,
        )
        keys = keys[ok]
        for key in keys:
            key_int = int(key)
            if key_int in seen:
                continue
            seen.add(key_int)
            selected.append(key_int)
            if len(seen) >= need:
                break
    return np.asarray(selected, dtype=np.int64)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--centerline", default="data/risk/raw/nyc_street_centerline.jsonl.gz")
    parser.add_argument("--crashes", default="data/risk/raw/nyc_crashes_2024_01_06.csv")
    parser.add_argument("--weather", default="data/risk/raw/open_meteo_weather_2024_01_06.csv")
    parser.add_argument("--output-dir", default="data/risk/processed")
    parser.add_argument("--negatives-per-positive", type=int, default=5)
    parser.add_argument("--density-step", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=20240701)
    parser.add_argument("--min-snap-distance", type=float, default=50.0)
    args = parser.parse_args()
    start_time = time.time()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    roads = _load_centerline(Path(args.centerline))
    print(f"roads after drivable filter: {len(roads):,}", flush=True)
    roads = _add_node_degrees(roads)
    roads, points, point_roads = _add_static_features(roads, args.density_step)
    roads = roads[roads["length_m"] >= 5.0].reset_index(drop=True)
    print(f"roads after geometry filter: {len(roads):,}", flush=True)
    # Recompute the point-road mapping after the last reset (positions are stable
    # because only rows were removed; point_roads still point at the old positions).
    # We therefore rebuild points for the final frame cleanly.
    roads, points, point_roads = _add_static_features(roads, args.density_step)
    # Keep only the original observation keys; point_roads now matches 0..N-1.
    tree = cKDTree(points)

    crashes = _load_crashes(Path(args.crashes))
    crash_xy = np.column_stack(
        [crashes["longitude"].to_numpy() * M_PER_DEG_LON, crashes["latitude"].to_numpy() * M_PER_DEG_LAT]
    )
    distance, nearest = tree.query(crash_xy, k=1)
    crashes["road_pos"] = point_roads[nearest]
    crashes["snap_distance_m"] = distance
    crashes = crashes[crashes["snap_distance_m"] <= args.min_snap_distance].copy()
    print(f"crashes assigned within {args.min_snap_distance} m: {len(crashes):,}", flush=True)

    feature_bins = pd.date_range(FEATURE_START, FEATURE_END, freq="15min")
    target_bins = pd.date_range(FEATURE_START, FEATURE_END + BIN, freq="15min")
    n_features = len(feature_bins)
    crash_bin_index = {
        timestamp: index for index, timestamp in enumerate(target_bins)
    }
    crashes["target_bin_index"] = crashes["crash_bin"].map(crash_bin_index)
    crashes = crashes[crashes["target_bin_index"].notna()].copy()
    crashes["target_bin_index"] = crashes["target_bin_index"].astype(int)
    # A positive needs a preceding feature bin (target index >= 1).
    crashes = crashes[crashes["target_bin_index"] >= 1].copy()
    crash_counts = (
        crashes.groupby(["road_pos", "target_bin_index"])
        .size()
        .reset_index(name="crash_count")
    )
    crash_counts["feature_index"] = crash_counts["target_bin_index"] - 1
    crash_counts["feature_timestamp"] = feature_bins[crash_counts["feature_index"].to_numpy()]
    crash_counts["target_timestamp"] = target_bins[crash_counts["target_bin_index"].to_numpy()]
    crash_counts["label"] = 1
    crash_counts["split"] = np.select(
        [
            crash_counts["feature_timestamp"].dt.month <= 4,
            crash_counts["feature_timestamp"].dt.month == 5,
        ],
        ["train", "val"],
        default="test",
    )
    positive_target_keys = set(
        (crash_counts["road_pos"].astype(np.int64) * (n_features + 1) + crash_counts["target_bin_index"]).tolist()
    )
    rng = np.random.default_rng(args.seed)
    all_minus_last = np.arange(0, n_features - 1)
    month_of_feature = feature_bins.month
    masks = {
        "train": all_minus_last[month_of_feature[all_minus_last] <= 4],
        "val": all_minus_last[month_of_feature[all_minus_last] == 5],
        "test": all_minus_last[month_of_feature[all_minus_last] == 6],
    }
    negatives: list[pd.DataFrame] = []
    for split, feature_indices in masks.items():
        n_pos = int((crash_counts["split"] == split).sum())
        if n_pos == 0:
            continue
        keys = _sample_negative_keys(
            n_pos=n_pos,
            k=args.negatives_per_positive,
            road_count=len(roads),
            feature_indices=feature_indices,
            n_features=n_features,
            positive_target_keys=positive_target_keys,
            rng=rng,
        )
        roads_idx = (keys // n_features).astype(np.int64)
        feature_idx = (keys % n_features).astype(np.int64)
        negatives.append(
            pd.DataFrame(
                {
                    "road_pos": roads_idx,
                    "feature_index": feature_idx,
                    "feature_timestamp": feature_bins[feature_idx].to_numpy(),
                    "target_timestamp": target_bins[feature_idx + 1].to_numpy(),
                    "label": 0,
                    "split": split,
                }
            )
        )
    negative_frame = pd.concat(negatives, ignore_index=True)
    print(negative_frame.groupby("split").size().to_dict(), flush=True)

    cases = pd.concat(
        [
            crash_counts[
                ["road_pos", "feature_index", "feature_timestamp", "target_timestamp", "label", "split"]
            ],
            negative_frame,
        ],
        ignore_index=True,
    )
    cases["weather_timestamp"] = cases["feature_timestamp"].dt.floor("h")
    weather = pd.read_csv(args.weather)
    weather["timestamp"] = pd.to_datetime(weather["time"])
    weather_columns = [
        "temperature_2m",
        "relative_humidity_2m",
        "precipitation",
        "rain",
        "snowfall",
        "wind_speed_10m",
    ]
    cases = cases.merge(
        weather[["timestamp"] + weather_columns],
        left_on="weather_timestamp",
        right_on="timestamp",
        how="left",
    ).drop(columns=["timestamp"])
    cases["minute_of_day"] = (
        cases["feature_timestamp"].dt.hour * 60 + cases["feature_timestamp"].dt.minute
    ).astype(float)
    cases["hour_sin"] = np.sin(2 * np.pi * cases["minute_of_day"] / 1440.0)
    cases["hour_cos"] = np.cos(2 * np.pi * cases["minute_of_day"] / 1440.0)
    dow = cases["feature_timestamp"].dt.dayofweek.astype(float)
    cases["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    cases["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    cases["is_weekend"] = (dow >= 5).astype(int)

    roads_output = roads[
        [
            "physicalid",
            "full_street_name",
            "boroughcode",
            "rw_type",
            "length_m",
            "lanes",
            "posted_speed_mph",
            "lane_km",
            "oneway",
            "bike_lane_any",
            "truck_route_any",
            "node_degree_max",
            "node_degree_mean",
            "mid_lat",
            "mid_lon",
        ]
    ].copy()
    roads_output.insert(0, "road_pos", np.arange(len(roads_output), dtype=np.int64))
    roads_output.to_csv(output_dir / "nyc_road_features.csv.gz", index=False, compression="gzip")
    cases.to_csv(output_dir / "nyc_road_risk_cases.csv.gz", index=False, compression="gzip")
    crashes[
        [
            "collision_id",
            "crash_ts",
            "crash_bin",
            "road_pos",
            "snap_distance_m",
            "borough",
            "latitude",
            "longitude",
        ]
    ].to_csv(output_dir / "nyc_crash_assignments.csv.gz", index=False, compression="gzip")
    meta = {
        "task": "predict whether >=1 crash occurs on a road in the next 15-minute bin",
        "feature_time_policy": "feature timestamp = target bin - 15 minutes",
        "feature_bins": int(n_features),
        "roads": int(len(roads)),
        "crashes_within_snap_distance": int(len(crashes)),
        "positive_road_bins": int(len(crash_counts)),
        "case_control_ratio": f"1:{args.negatives_per_positive}",
        "splits": {
            split: {
                "rows": int((cases["split"] == split).sum()),
                "positives": int(((cases["split"] == split) & (cases["label"] == 1)).sum()),
            }
            for split in ["train", "val", "test"]
        },
        "source_centerline": "NYC OpenData Centerline (CSCL), dataset inkn-q76z",
        "source_crashes": "NYC OpenData Motor Vehicle Collisions h9gi-nx95, 2024-01-01..2024-06-30",
        "source_weather": "Open-Meteo historical weather, New York, Jan-Jun 2024",
        "seed": args.seed,
        "runtime_s": round(time.time() - start_time, 2),
    }
    (output_dir / "nyc_road_risk_dataset_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
