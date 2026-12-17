"""Train the real-data NYC 15-minute road crash-risk model.

The label is whether a reportable NYC crash occurs on the road in the next
15-minute bin.  We train an XGBoost classifier on a real case-control sample
(all positive road-bins plus K sampled negative road-bins per positive) and
evaluate with a strict chronological split: feature times Jan-Apr = train,
May = validation, June = test.

The script also trains a logistic baseline on the same features, writes
deployment metadata (feature order, case-control sampling rate, metrics) and
exports the final XGBoost model for the live road-risk service.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

BASE_FEATURES = [
    "lanes",
    "posted_speed_mph",
    "length_m",
    "lane_km",
    "oneway",
    "node_degree_max",
    "node_degree_mean",
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "rain",
    "snowfall",
    "wind_speed_10m",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
]
CONTEXT_FEATURES = ["bike_lane_any", "truck_route_any"]
RW_CATEGORIES = ["1", "10", "13", "2", "3", "4", "9"]


def _prepare(
    roads_path: Path,
    cases_path: Path,
    feature_names: list[str],
) -> tuple[pd.DataFrame, list[str]]:
    roads = pd.read_csv(roads_path, dtype={"physicalid": str, "rw_type": str})
    cases = pd.read_csv(cases_path, parse_dates=["feature_timestamp", "target_timestamp"])
    frame = cases.merge(
        roads[
            [
                "road_pos",
                "lanes",
                "posted_speed_mph",
                "length_m",
                "lane_km",
                "oneway",
                "node_degree_max",
                "node_degree_mean",
                "bike_lane_any",
                "truck_route_any",
                "rw_type",
            ]
        ],
        on="road_pos",
        how="left",
        validate="many_to_one",
    )
    for category in RW_CATEGORIES:
        frame[f"rw_{category}"] = (frame["rw_type"].astype(str) == category).astype(int)
    frame["rw_other"] = (~frame["rw_type"].astype(str).isin(RW_CATEGORIES)).astype(int)
    feature_names = list(feature_names) + [f"rw_{category}" for category in RW_CATEGORIES] + ["rw_other"]
    return frame, feature_names


def _evaluate(y_true: np.ndarray, score: np.ndarray, label: str) -> dict:
    top_fraction = 0.10
    cutoff = float(np.quantile(score, 1.0 - top_fraction))
    top_mask = score >= cutoff
    base = float(np.mean(y_true))
    return {
        "split": label,
        "rows": int(len(y_true)),
        "positives": int(np.sum(y_true)),
        "auc": round(float(roc_auc_score(y_true, score)), 5),
        "average_precision": round(float(average_precision_score(y_true, score)), 5),
        "top_10pct_precision": round(float(np.mean(y_true[top_mask])), 5),
        "top_10pct_lift": round(float(np.mean(y_true[top_mask]) / base), 5) if base > 0 else None,
        "base_precision": round(base, 5),
    }


def _case_control_q(frame: pd.DataFrame, negatives_per_positive: int) -> float:
    """Negative sampling fraction used to generate the case-control sample."""

    positives = int(frame["label"].sum())
    negatives = int(len(frame) - positives)
    # Total possible road-bins in the feature period; this is an approximation of
    # the negative pool because the data span a fixed calendar period.
    total_bins = int((frame["feature_timestamp"].max() - frame["feature_timestamp"].min()).total_seconds() // 900 + 1)
    # The frame has one row per road-bin only for positives/negatives; use the
    # separately stored road count to recover the negative-pool size.
    return negatives / max(1.0, float(frame["road_count"].iloc[0]) * total_bins - positives)


def _fit_logistic(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, features: list[str]) -> dict:
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced", solver="lbfgs"),
    )
    model.fit(train[features], train["label"])
    result = {}
    for split, frame in [("val", val), ("test", test)]:
        score = model.predict_proba(frame[features])[:, 1]
        result[split] = _evaluate(frame["label"].to_numpy(), score, f"logistic_{split}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roads", default="data/risk/processed/nyc_road_features.csv.gz")
    parser.add_argument("--cases", default="data/risk/processed/nyc_road_risk_cases.csv.gz")
    parser.add_argument("--artifact-dir", default="models/road_risk")
    parser.add_argument("--config-output", default="configs/nyc_road_risk_model.json")
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--min-child-weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--feature-set",
        choices=["transferable", "with_context"],
        default="transferable",
        help="with_context adds NYC-only bike/truck presence fields",
    )
    args = parser.parse_args()

    roads = pd.read_csv(args.roads)
    cases = pd.read_csv(args.cases, parse_dates=["feature_timestamp", "target_timestamp"])
    road_count = len(roads)
    cases["road_count"] = road_count
    requested = BASE_FEATURES + (CONTEXT_FEATURES if args.feature_set == "with_context" else [])
    frame, features = _prepare(Path(args.roads), Path(args.cases), requested)
    frame["road_count"] = road_count
    print("feature count", len(features), "rows", len(frame))
    print(frame.groupby("split")["label"].agg(["count", "sum", "mean"]).to_string())
    train = frame[frame["split"] == "train"].copy()
    val = frame[frame["split"] == "val"].copy()
    test = frame[frame["split"] == "test"].copy()

    X_train = train[features].to_numpy(dtype=np.float32)
    X_val = val[features].to_numpy(dtype=np.float32)
    X_test = test[features].to_numpy(dtype=np.float32)
    y_train = train["label"].to_numpy()
    y_val = val["label"].to_numpy()

    xgb_params = {
        "n_estimators": args.iterations,
        "learning_rate": args.learning_rate,
        "max_depth": args.depth,
        "min_child_weight": args.min_child_weight,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "tree_method": "hist",
        "eval_metric": "auc",
        "early_stopping_rounds": 100,
        "n_jobs": -1,
        "random_state": args.seed,
        "verbosity": 0,
    }
    model = xgb.XGBClassifier(**xgb_params)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    best_iteration = getattr(model, "best_iteration", None)
    if best_iteration is None:
        best_iteration = getattr(model, "best_iteration_", None)
    best_iteration = int(best_iteration) if best_iteration is not None else args.iterations - 1
    metrics: dict = {"feature_set": args.feature_set, "features": features, "xgboost": {}}
    for split, data in [("val", val), ("test", test)]:
        score = model.predict_proba(data[features].to_numpy(dtype=np.float32))[:, 1]
        metrics["xgboost"][split] = _evaluate(data["label"].to_numpy(), score, f"xgboost_{split}")
    metrics["logistic"] = _fit_logistic(train, val, test, features)
    importance = pd.DataFrame(
        {"feature": features, "importance": model.feature_importances_}
    ).sort_values("importance", ascending=False)
    metrics["feature_importance"] = importance.to_dict("records")
    metrics["best_iteration"] = best_iteration
    metrics["case_control_rate"] = float(
        _case_control_q(frame.assign(road_count=road_count), int(5))
    )

    # Refit on the full Jan-Jun sample for deployment.  The independent June
    # metrics above come from the model trained on Jan-Apr with May early stopping.
    final_params = dict(xgb_params)
    final_params["n_estimators"] = best_iteration + 1
    final_params.pop("early_stopping_rounds", None)
    final_model = xgb.XGBClassifier(**final_params)
    final_model.fit(frame[features].to_numpy(dtype=np.float32), frame["label"])
    artifact_dir = Path(args.artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifact_dir / "nyc_road_risk_15min.ubj"
    final_model.save_model(str(model_path))

    metadata = {
        "model": "XGBoost binary classifier",
        "task": "whether a reportable crash occurs on the road in the next 15-minute bin",
        "target_definition": (
            "crash_bin = floor(crash_ts, 15min); feature timestamp = crash_bin - 15min; "
            "all crashes snapped to the nearest NYC Street Centerline segment within 50 m"
        ),
        "feature_timestamp_policy": "predict target bin from the immediately preceding 15-minute bin",
        "sampling": "case-control: all positive road-bins + 5 negative road-bins per positive",
        "data": {
            "centerline": "NYC OpenData Centerline (CSCL), resource inkn-q76z",
            "crashes": "NYC OpenData Motor Vehicle Collisions h9gi-nx95, 2024-01-01..2024-06-30",
            "weather": "Open-Meteo historical hourly weather, New York, Jan-Jun 2024",
            "roads": int(road_count),
            "train": "feature months Jan-Apr 2024",
            "validation": "feature month May 2024",
            "test": "feature month June 2024",
        },
        "features": features,
        "rw_categories": RW_CATEGORIES,
        "metric_note": (
            "AUC/AP/precision are measured on the 1:5 case-control test sample; "
            "they are not calibrated crash probabilities for the full road population. "
            "The exported risk index is a relative ranking; calibrated probability requires "
            "the sampling-rate adjustment stored as case_control_rate."
        ),
        "metrics": metrics,
        "xgboost_params": final_params,
        "deployment": {
            "model_path": str(model_path).replace("\\", "/"),
            "features": features,
            "rw_categories": RW_CATEGORIES,
            "case_control_rate": metrics["case_control_rate"],
            "risk_index_definition": "empirical percentile of model score among the candidate road network at a given forecast time",
        },
    }
    config_path = Path(args.config_output)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: metrics[k] for k in ["xgboost", "logistic", "best_iteration", "case_control_rate"]}, indent=2))
    print(f"Wrote {model_path} and {config_path}")


if __name__ == "__main__":
    main()
