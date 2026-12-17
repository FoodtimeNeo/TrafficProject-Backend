"""Small-sample comparison including TabICLv2 and TabM.

The full NYC task has 164k training road-bins.  TabICL performs in-context
learning; its CPU inference cost grows with context and the full 164k context
is not practical on this CPU-only environment.  This script therefore runs a
clearly labelled 10k-train / 2k-val / 2k-test comparison, keeping the same
feature schema and chronological splits, and compares frontier foundation /
deep tabular models with the GBDTs and baselines on exactly the same subset.
"""

from __future__ import annotations

import os

os.environ.pop("NO_PROXY", None)
os.environ.pop("no_proxy", None)

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from compare_road_risk_models import (
    TabMClassifier,
    load_frame,
    metrics,
    timed_fit,
    timed_predict,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roads", default="data/risk/processed/nyc_road_features.csv.gz")
    parser.add_argument("--cases", default="data/risk/processed/nyc_road_risk_cases.csv.gz")
    parser.add_argument("--metadata", default="configs/nyc_road_risk_model.json")
    parser.add_argument("--n-train", type=int, default=10000)
    parser.add_argument("--n-val", type=int, default=2000)
    parser.add_argument("--n-test", type=int, default=2000)
    parser.add_argument("--tabicl-estimators", type=int, default=8)
    parser.add_argument("--tabm-epochs", type=int, default=25)
    parser.add_argument("--output", default="data/risk/model_comparison_frontier_small.json")
    parser.add_argument("--plot", default="docs/figures/road_risk_frontier_small_comparison.png")
    args = parser.parse_args()

    frame, features = load_frame(Path(args.roads), Path(args.cases), Path(args.metadata))
    train_pool = frame[frame["split"] == "train"]
    val_pool = frame[frame["split"] == "val"]
    test_pool = frame[frame["split"] == "test"]
    train = train_pool.sample(n=min(args.n_train, len(train_pool)), random_state=42)
    val = val_pool.sample(n=min(args.n_val, len(val_pool)), random_state=42)
    test = test_pool.sample(n=min(args.n_test, len(test_pool)), random_state=42)
    X_train, y_train = train[features].to_numpy(dtype=np.float32), train["label"].to_numpy()
    X_val, y_val = val[features].to_numpy(dtype=np.float32), val["label"].to_numpy()
    X_test, y_test = test[features].to_numpy(dtype=np.float32), test["label"].to_numpy()
    print(
        f"subset: train={len(train)} positive={int(y_train.sum())}; "
        f"val={len(val)} positive={int(y_val.sum())}; test={len(test)} positive={int(y_test.sum())}",
        flush=True,
    )

    print("=== TabICLv2 ===", flush=True)
    from tabicl import TabICLClassifier

    tabicl = TabICLClassifier(
        n_estimators=args.tabicl_estimators,
        random_state=42,
        device="cpu",
        verbose=False,
    )
    fit_start = time.perf_counter()
    tabicl.fit(X_train, y_train)
    fit_s = time.perf_counter() - fit_start
    test_start = time.perf_counter()
    tabicl_score = tabicl.predict_proba(X_test)[:, 1]
    predict_s = time.perf_counter() - test_start
    results = {
        "TabICLv2": {
            "train_seconds": round(fit_s, 3),
            "test_inference_seconds": round(predict_s, 3),
            "n_estimators": args.tabicl_estimators,
            "test": metrics(y_test, tabicl_score),
        }
    }
    print(json.dumps({"TabICLv2": results["TabICLv2"]["test"]}, ensure_ascii=False), flush=True)

    # Same-subset baselines.
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier, early_stopping
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    import xgboost as xgb

    models = {
        "XGBoost": xgb.XGBClassifier(
            n_estimators=600,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.9,
            colsample_bytree=0.9,
            tree_method="hist",
            eval_metric="auc",
            early_stopping_rounds=60,
            n_jobs=-1,
            random_state=42,
            verbosity=0,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=600,
            learning_rate=0.05,
            num_leaves=63,
            subsample=0.9,
            colsample_bytree=0.9,
            n_jobs=-1,
            random_state=42,
            verbose=-1,
        ),
        "CatBoost": CatBoostClassifier(
            iterations=600,
            learning_rate=0.05,
            depth=6,
            random_seed=42,
            eval_metric="AUC",
            verbose=False,
            allow_writing_files=False,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=400,
            learning_rate=0.05,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=30,
            random_state=42,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            max_depth=16,
            min_samples_leaf=4,
            n_jobs=-1,
            random_state=42,
        ),
        "LogisticRegression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=3000, class_weight="balanced", solver="lbfgs"),
        ),
        "TabM": TabMClassifier(n_features=len(features), epochs=args.tabm_epochs),
    }
    for name, model in models.items():
        print(f"=== {name} ===", flush=True)
        fit_kwargs = {}
        if name in {"XGBoost", "LightGBM", "CatBoost"}:
            fit_kwargs["eval_set"] = [(X_val, y_val)]
            if name == "LightGBM":
                fit_kwargs["callbacks"] = [early_stopping(60, verbose=False)]
        if name == "TabM":
            fit_kwargs["X_val"] = X_val
            fit_kwargs["y_val"] = y_val
        model, fit_s = timed_fit(model, X_train, y_train, **fit_kwargs)
        score, predict_s = timed_predict(model, X_test)
        results[name] = {
            "train_seconds": round(fit_s, 3),
            "test_inference_seconds": round(predict_s, 3),
            "test": metrics(y_test, score),
        }
        print(json.dumps({name: results[name]["test"]}, ensure_ascii=False), flush=True)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "task": "next-15-min road crash occurrence, small-sample comparison subset",
        "subset": {
            "train": len(train),
            "validation": len(val),
            "test": len(test),
            "train_positives": int(y_train.sum()),
            "test_positives": int(y_test.sum()),
        },
        "features": features,
        "results": results,
        "note": (
            "TabICLv2 ran with CPU-only in-context inference on a reduced context; "
            "the full 164k-row context is not practical on this CPU-only environment. "
            "All models are evaluated on the same chronologically split subset."
        ),
    }
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {output}", flush=True)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        names = list(results)
        aucs = [results[n]["test"]["auc"] for n in names]
        aps = [results[n]["test"]["average_precision"] for n in names]
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for ax, values, title in zip(axes, [aucs, aps], ["Test AUC", "Test AP"]):
            ax.barh(names, values, color="#4472c4")
            ax.set_title(title)
            ax.grid(axis="x", alpha=0.25)
            for index, value in enumerate(values):
                ax.text(value, index, f" {value:.4f}", va="center", fontsize=9)
        fig.suptitle("Small-sample comparison (10k train / 2k test): frontier vs classical models")
        fig.tight_layout()
        plot = Path(args.plot)
        plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(plot, dpi=160)
        plt.close(fig)
        print(f"Wrote {plot}", flush=True)
    except Exception as exc:
        print(f"Plot skipped: {exc}", flush=True)


if __name__ == "__main__":
    main()
