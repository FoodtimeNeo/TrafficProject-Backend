"""Benchmark CPU inference speed for classical and deep road-risk models.

All measurements use the same 26-feature schema, the same CPU, and 8 worker
threads.  The timing excludes HTTP, JSON serialization, and road-feature
construction; it includes only each model's prediction path, including the
scaler/tensor conversion required by PyTorch models.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from compare_road_risk_models import TabMClassifier, load_frame
from deep_tabular_models import load_torch_tabular_model


def time_predict(fn, X: np.ndarray, repeats: int, warmup: int) -> dict:
    for _ in range(warmup):
        fn(X)
    timings = []
    for _ in range(repeats):
        started = time.perf_counter()
        fn(X)
        timings.append(time.perf_counter() - started)
    array = np.asarray(timings)
    return {
        "rows": int(len(X)),
        "repeats": repeats,
        "median_ms": round(float(np.median(array) * 1000.0), 3),
        "p95_ms": round(float(np.percentile(array, 95) * 1000.0), 3),
        "rows_per_second": round(float(len(X) / np.median(array)), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roads", default="data/risk/processed/nyc_road_features.csv.gz")
    parser.add_argument("--cases", default="data/risk/processed/nyc_road_risk_cases.csv.gz")
    parser.add_argument("--metadata", default="configs/nyc_road_risk_model.json")
    parser.add_argument("--output", default="data/risk/inference_speed_benchmark.json")
    parser.add_argument("--large-size", type=int, default=10000)
    parser.add_argument("--small-size", type=int, default=33)
    parser.add_argument("--repeats-large", type=int, default=5)
    parser.add_argument("--repeats-small", type=int, default=30)
    args = parser.parse_args()
    torch.set_num_threads(8)

    metadata = json.loads(Path(args.metadata).read_text(encoding="utf-8"))
    features = list(metadata["features"])
    frame, _ = load_frame(Path(args.roads), Path(args.cases), Path(args.metadata))
    test = frame[frame["split"] == "test"]
    X_test, y_test = test[features].to_numpy(dtype=np.float32), test["label"].to_numpy()
    rng = np.random.default_rng(42)
    large_idx = rng.choice(len(X_test), size=min(args.large_size, len(X_test)), replace=False)
    small_idx = rng.choice(len(X_test), size=min(args.small_size, len(X_test)), replace=False)
    X_large, X_small = X_test[large_idx], X_test[small_idx]
    print(f"train-size test={len(X_test)} large={len(X_large)} small={len(X_small)}", flush=True)

    predictors: dict[str, callable] = {}
    model_paths: dict[str, str] = {}
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier, early_stopping
    from catboost import CatBoostClassifier

    xgb = XGBClassifier()
    production_model_path = Path(metadata["deployment"]["model_path"])
    xgb.load_model(str(production_model_path))
    xgb.set_params(n_jobs=8)
    predictors["XGBoost (deployed)"] = lambda X: xgb.predict_proba(X)[:, 1]
    model_paths["XGBoost (deployed)"] = str(production_model_path)

    # Train the comparison models on the training split only.
    train = frame[frame["split"] == "train"]
    val = frame[frame["split"] == "val"]
    X_train, y_train = train[features].to_numpy(dtype=np.float32), train["label"].to_numpy()
    X_val, y_val = val[features].to_numpy(dtype=np.float32), val["label"].to_numpy()
    lightgbm = LGBMClassifier(
        n_estimators=2000,
        learning_rate=0.03,
        num_leaves=127,
        min_child_samples=20,
        subsample=0.9,
        colsample_bytree=0.9,
        n_jobs=8,
        random_state=42,
        verbose=-1,
    )
    lightgbm.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[early_stopping(100, verbose=False)],
    )
    predictors["LightGBM"] = lambda X: lightgbm.predict_proba(X)[:, 1]

    catboost = CatBoostClassifier(
        iterations=2000,
        learning_rate=0.03,
        depth=6,
        l2_leaf_reg=10.0,
        random_seed=42,
        eval_metric="AUC",
        use_best_model=True,
        od_type="Iter",
        od_wait=100,
        verbose=False,
        allow_writing_files=False,
        thread_count=8,
    )
    catboost.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
    )
    predictors["CatBoost"] = lambda X: catboost.predict_proba(X)[:, 1]

    histgb = HistGradientBoostingClassifier(
        max_iter=600,
        learning_rate=0.05,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=30,
        random_state=42,
    )
    histgb.fit(X_train, y_train)
    predictors["HistGradientBoosting"] = lambda X: histgb.predict_proba(X)[:, 1]

    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=16,
        min_samples_leaf=4,
        n_jobs=8,
        random_state=42,
    )
    rf.fit(X_train, y_train)
    predictors["RandomForest"] = lambda X: rf.predict_proba(X)[:, 1]

    logistic = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=3000, class_weight="balanced", solver="lbfgs"),
    )
    logistic.fit(X_train, y_train)
    predictors["LogisticRegression"] = lambda X: logistic.predict_proba(X)[:, 1]

    deep_dir = Path("models/road_risk/deep")
    mlp = load_torch_tabular_model(deep_dir / "mlp.pt")
    predictors["MLP"] = lambda X: mlp.predict_proba(X)[:, 1]
    ftt = load_torch_tabular_model(deep_dir / "ftt.pt")
    predictors["FTTransformer"] = lambda X: ftt.predict_proba(X)[:, 1]
    tabm = TabMClassifier.load(deep_dir / "tabm.pt")
    predictors["TabM"] = lambda X: tabm.predict_proba(X)[:, 1]

    tabnet_model_path = deep_dir / "tabnet.zip"
    tabnet_scaler_path = deep_dir / "tabnet_scaler.joblib"
    if tabnet_model_path.exists():
        from pytorch_tabnet.tab_model import TabNetClassifier

        tabnet = TabNetClassifier(
            input_dim=len(features),
            output_dim=2,
            n_d=16,
            n_a=16,
            n_steps=3,
            gamma=1.3,
            lambda_sparse=1e-3,
            seed=42,
            verbose=0,
            device_name="cpu",
        )
        tabnet.load_model(str(tabnet_model_path))
        tabnet_scaler = joblib.load(tabnet_scaler_path)
        predictors["TabNet"] = lambda X: tabnet.predict_proba(
            tabnet_scaler.transform(X).astype(np.float32)
        )[:, 1]
    else:
        print("TabNet artifact not found; skipping TabNet", flush=True)

    results: dict[str, dict] = {}
    for name, predict in predictors.items():
        print(f"=== {name} ===", flush=True)
        if name == "XGBoost (deployed)":
            held_out = metadata["metrics"]["xgboost"]["test"]
            test_auc = held_out["auc"]
            test_ap = held_out["average_precision"]
            accuracy_source = (
                "held-out June metric recorded in the model card; "
                "the deployed artifact is refit on Jan-Jun and is not re-evaluated on June"
            )
        else:
            test_score = predict(X_test)
            test_auc = round(float(roc_auc_score(y_test, test_score)), 5)
            test_ap = round(float(average_precision_score(y_test, test_score)), 5)
            accuracy_source = "train-only model evaluated on June 2024"
        results[name] = {
            "test_auc": test_auc,
            "test_ap": test_ap,
            "accuracy_source": accuracy_source,
            "large_batch": time_predict(
                predict, X_large, repeats=args.repeats_large, warmup=2
            ),
            "small_batch": time_predict(
                predict, X_small, repeats=args.repeats_small, warmup=5
            ),
        }
        if name in model_paths:
            results[name]["artifact"] = model_paths[name]
        print(json.dumps({name: results[name]}, ensure_ascii=False), flush=True)

    payload = {
        "hardware": {
            "cpu": "AMD Ryzen 9 7945HX",
            "logical_threads": 32,
            "pytorch_threads": 8,
            "gbdt_threads": 8,
            "device": "CPU",
        },
        "protocol": {
            "large_batch_rows": len(X_large),
            "large_batch_repeats": args.repeats_large,
            "small_batch_rows": len(X_small),
            "small_batch_repeats": args.repeats_small,
            "warmup": "2 large-batch / 5 small-batch calls",
            "includes": "model prediction path; PyTorch models include scaler and tensor conversion",
            "excludes": "HTTP, JSON serialization, road-feature construction, model loading",
        },
        "results": results,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {output}", flush=True)


if __name__ == "__main__":
    main()
