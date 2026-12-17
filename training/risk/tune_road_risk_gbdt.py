"""Light hyperparameter sweep for the practical GBDT models.

Model selection uses validation AUC (May 2024); June 2024 is reported as a
held-out test.  Hyperparameters are deliberately modest in number because the
purpose is a fair practical comparison, not an exhaustive AutoML search.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from compare_road_risk_models import load_frame, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roads", default="data/risk/processed/nyc_road_features.csv.gz")
    parser.add_argument("--cases", default="data/risk/processed/nyc_road_risk_cases.csv.gz")
    parser.add_argument("--metadata", default="configs/nyc_road_risk_model.json")
    parser.add_argument("--output", default="data/risk/model_tuning_gbdt.json")
    args = parser.parse_args()
    frame, features = load_frame(Path(args.roads), Path(args.cases), Path(args.metadata))
    train = frame[frame["split"] == "train"]
    val = frame[frame["split"] == "val"]
    test = frame[frame["split"] == "test"]
    X_train, y_train = train[features].to_numpy(dtype=np.float32), train["label"].to_numpy()
    X_val, y_val = val[features].to_numpy(dtype=np.float32), val["label"].to_numpy()
    X_test, y_test = test[features].to_numpy(dtype=np.float32), test["label"].to_numpy()

    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier, early_stopping
    import xgboost as xgb

    catboost_configs = [
        {"depth": 6, "learning_rate": 0.05, "l2_leaf_reg": 3.0},
        {"depth": 8, "learning_rate": 0.03, "l2_leaf_reg": 3.0},
        {"depth": 8, "learning_rate": 0.05, "l2_leaf_reg": 3.0},
        {"depth": 6, "learning_rate": 0.03, "l2_leaf_reg": 10.0},
    ]
    xgb_configs = [
        {"max_depth": 6, "learning_rate": 0.05, "min_child_weight": 1.0},
        {"max_depth": 8, "learning_rate": 0.03, "min_child_weight": 1.0},
        {"max_depth": 8, "learning_rate": 0.05, "min_child_weight": 1.0},
        {"max_depth": 6, "learning_rate": 0.03, "min_child_weight": 5.0},
    ]
    lgb_configs = [
        {"num_leaves": 63, "learning_rate": 0.05, "min_child_samples": 20},
        {"num_leaves": 127, "learning_rate": 0.03, "min_child_samples": 20},
        {"num_leaves": 31, "learning_rate": 0.05, "min_child_samples": 20},
        {"num_leaves": 63, "learning_rate": 0.03, "min_child_samples": 50},
    ]
    results: dict[str, dict] = {"CatBoost": {}, "XGBoost": {}, "LightGBM": {}}

    def run(name: str, params: dict) -> None:
        key = json.dumps(params, sort_keys=True)
        print(f"=== {name} {key} ===", flush=True)
        if name == "CatBoost":
            model = CatBoostClassifier(
                iterations=2000,
                random_seed=42,
                eval_metric="AUC",
                use_best_model=True,
                od_type="Iter",
                od_wait=100,
                verbose=False,
                allow_writing_files=False,
                **params,
            )
            fit_kwargs = {"eval_set": [(X_val, y_val)]}
        elif name == "XGBoost":
            model = xgb.XGBClassifier(
                n_estimators=2000,
                subsample=0.9,
                colsample_bytree=0.9,
                tree_method="hist",
                eval_metric="auc",
                early_stopping_rounds=100,
                n_jobs=-1,
                random_state=42,
                verbosity=0,
                **params,
            )
            fit_kwargs = {"eval_set": [(X_val, y_val)]}
        else:
            model = LGBMClassifier(
                n_estimators=2000,
                subsample=0.9,
                colsample_bytree=0.9,
                n_jobs=-1,
                random_state=42,
                verbose=-1,
                **params,
            )
            fit_kwargs = {
                "eval_set": [(X_val, y_val)],
                "callbacks": [early_stopping(100, verbose=False)],
            }
        started = time.perf_counter()
        model.fit(X_train, y_train, **fit_kwargs)
        fit_seconds = time.perf_counter() - started
        val_score = model.predict_proba(X_val)[:, 1]
        test_score = model.predict_proba(X_test)[:, 1]
        best_iteration = getattr(model, "best_iteration_", None)
        if best_iteration is None:
            best_iteration = getattr(model, "best_iteration", None)
        results[name][key] = {
            "params": params,
            "fit_seconds": round(fit_seconds, 3),
            "best_iteration": int(best_iteration) if best_iteration is not None else None,
            "val": metrics(y_val, val_score),
            "test": metrics(y_test, test_score),
        }
        print(
            json.dumps(
                {
                    "name": name,
                    "params": params,
                    "val_auc": results[name][key]["val"]["auc"],
                    "test_auc": results[name][key]["test"]["auc"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    for params in catboost_configs:
        run("CatBoost", params)
    for params in xgb_configs:
        run("XGBoost", params)
    for params in lgb_configs:
        run("LightGBM", params)

    best = {}
    for name, trials in results.items():
        best[name] = max(trials.values(), key=lambda item: item["val"]["auc"])
    payload = {
        "task": "next-15-min road crash occurrence, tuned GBDT comparison",
        "selection_metric": "validation AUC (May 2024)",
        "results": results,
        "best_by_validation": best,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {output}", flush=True)
    for name, item in best.items():
        print(name, json.dumps({"params": item["params"], "val_auc": item["val"]["auc"], "test": item["test"]}))


if __name__ == "__main__":
    main()
