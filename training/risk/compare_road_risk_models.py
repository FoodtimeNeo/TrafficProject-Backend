"""Compare tabular models on the real NYC 15-minute road-risk task.

All models use exactly the deployed feature schema and the same chronological
split: Jan-Apr train, May validation, June test.  The test month is never used
for fitting or early stopping.  Results are saved as JSON and a PNG summary.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    import catboost as cb
except ImportError:  # pragma: no cover
    cb = None
try:
    import lightgbm as lgb
except ImportError:  # pragma: no cover
    lgb = None
try:
    import xgboost as xgb
except ImportError:  # pragma: no cover
    xgb = None


def load_frame(roads_path: Path, cases_path: Path, metadata_path: Path) -> tuple[pd.DataFrame, list[str]]:
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    features = list(metadata["features"])
    roads = pd.read_csv(roads_path)
    cases = pd.read_csv(cases_path, parse_dates=["feature_timestamp", "target_timestamp"])
    road_cols = [
        c
        for c in [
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
        if c in roads.columns
    ]
    frame = cases.merge(roads[road_cols], on="road_pos", how="left", validate="many_to_one")
    for category in metadata.get("rw_categories", []):
        frame[f"rw_{category}"] = (frame["rw_type"].astype(str) == str(category)).astype(int)
    frame["rw_other"] = (~frame["rw_type"].astype(str).isin(metadata.get("rw_categories", []))).astype(int)
    return frame, features


def metrics(y_true: np.ndarray, score: np.ndarray) -> dict:
    top_fraction = 0.10
    cutoff = float(np.quantile(score, 1.0 - top_fraction))
    top = y_true[score >= cutoff]
    base = float(np.mean(y_true))
    return {
        "rows": int(len(y_true)),
        "positives": int(y_true.sum()),
        "auc": round(float(roc_auc_score(y_true, score)), 5),
        "average_precision": round(float(average_precision_score(y_true, score)), 5),
        "top_10pct_precision": round(float(np.mean(top)), 5),
        "top_10pct_lift": round(float(np.mean(top) / base), 5) if base else None,
        "base_precision": round(base, 5),
    }


def timed_fit(model, X_train, y_train, **fit_kwargs) -> tuple[object, float]:
    started = time.perf_counter()
    model.fit(X_train, y_train, **fit_kwargs)
    return model, time.perf_counter() - started


def timed_predict(model, X) -> tuple[np.ndarray, float]:
    started = time.perf_counter()
    if hasattr(model, "predict_proba"):
        score = model.predict_proba(X)[:, 1]
    else:
        score = model.predict(X)
    return score, time.perf_counter() - started


class TabMClassifier:
    """Small CPU-friendly TabM wrapper for the comparison experiment."""

    def __init__(
        self,
        n_features: int,
        epochs: int = 25,
        batch_size: int = 1024,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        k: int = 16,
        n_blocks: int = 2,
        d_block: int = 128,
        dropout: float = 0.1,
        seed: int = 42,
    ) -> None:
        self.n_features = n_features
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.k = k
        self.n_blocks = n_blocks
        self.d_block = d_block
        self.dropout = dropout
        self.seed = seed
        self.model = None
        self.scaler = None
        self.best_epoch = 0

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        import torch
        import torch.nn as nn
        from tabm import TabM

        torch.set_num_threads(min(8, os.cpu_count() or 1))
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.scaler = StandardScaler().fit(X_train)
        x_train = torch.tensor(self.scaler.transform(X_train), dtype=torch.float32)
        y_train_t = torch.tensor(np.asarray(y_train), dtype=torch.long)
        model = TabM.make(
            n_num_features=self.n_features,
            d_out=2,
            k=self.k,
            n_blocks=self.n_blocks,
            d_block=self.d_block,
            dropout=self.dropout,
        )
        self.model = model
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        criterion = nn.CrossEntropyLoss()
        best_state = None
        best_auc = -1.0
        best_epoch = 0
        n = len(x_train)
        indices = np.arange(n)
        for epoch in range(1, self.epochs + 1):
            model.train()
            np.random.shuffle(indices)
            for start in range(0, n, self.batch_size):
                batch_idx = indices[start : start + self.batch_size]
                xb = x_train[batch_idx]
                yb = y_train_t[batch_idx]
                logits = model(xb)  # (B, k, 2)
                loss = criterion(
                    logits.reshape(-1, 2),
                    yb.unsqueeze(1).expand(-1, self.k).reshape(-1),
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            if X_val is not None:
                val_score = self._predict_array(X_val)
                auc = float(roc_auc_score(y_val, val_score))
                if auc > best_auc:
                    best_auc = auc
                    best_epoch = epoch
                    best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
            print(f"TabM epoch {epoch}/{self.epochs} val_auc={best_auc:.5f}", flush=True)
        if best_state is not None:
            model.load_state_dict(best_state)
        self.model = model
        self.best_epoch = best_epoch
        return self

    def _predict_array(self, X) -> np.ndarray:
        import torch

        x = torch.tensor(self.scaler.transform(X), dtype=torch.float32)
        self.model.eval()
        with torch.no_grad():
            logits = self.model(x)
            probability = torch.softmax(logits, dim=-1)[:, :, 1].mean(dim=1)
        return probability.cpu().numpy()

    def predict_proba(self, X):
        score = self._predict_array(X)
        return np.column_stack([1.0 - score, score])

    def save(self, path) -> None:
        import torch

        torch.save(
            {
                "kind": "tabm",
                "n_features": self.n_features,
                "k": self.k,
                "n_blocks": self.n_blocks,
                "d_block": self.d_block,
                "dropout": self.dropout,
                "scaler": self.scaler,
                "state_dict": self.model.state_dict(),
            },
            path,
        )

    @classmethod
    def load(cls, path):
        import torch
        from tabm import TabM

        bundle = torch.load(path, map_location="cpu", weights_only=False)
        instance = cls(
            n_features=bundle["n_features"],
            epochs=1,
            k=bundle["k"],
            n_blocks=bundle["n_blocks"],
            d_block=bundle["d_block"],
            dropout=bundle["dropout"],
        )
        instance.scaler = bundle["scaler"]
        instance.model = TabM.make(
            n_num_features=instance.n_features,
            d_out=2,
            k=instance.k,
            n_blocks=instance.n_blocks,
            d_block=instance.d_block,
            dropout=instance.dropout,
        )
        instance.model.load_state_dict(bundle["state_dict"])
        instance.model.eval()
        return instance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roads", default="data/risk/processed/nyc_road_features.csv.gz")
    parser.add_argument("--cases", default="data/risk/processed/nyc_road_risk_cases.csv.gz")
    parser.add_argument("--metadata", default="configs/nyc_road_risk_model.json")
    parser.add_argument("--output", default="data/risk/model_comparison_full.json")
    parser.add_argument("--plot", default="docs/figures/road_risk_model_comparison.png")
    parser.add_argument("--skip-tabm", action="store_true")
    parser.add_argument(
        "--models",
        default="",
        help="Optional comma-separated subset of model names to run",
    )
    args = parser.parse_args()
    frame, features = load_frame(Path(args.roads), Path(args.cases), Path(args.metadata))
    train = frame[frame["split"] == "train"]
    val = frame[frame["split"] == "val"]
    test = frame[frame["split"] == "test"]
    X_train, y_train = train[features].to_numpy(dtype=np.float32), train["label"].to_numpy()
    X_val, y_val = val[features].to_numpy(dtype=np.float32), val["label"].to_numpy()
    X_test, y_test = test[features].to_numpy(dtype=np.float32), test["label"].to_numpy()

    models: dict[str, object] = {}
    if xgb is not None:
        models["XGBoost"] = xgb.XGBClassifier(
            n_estimators=1500,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.9,
            colsample_bytree=0.9,
            tree_method="hist",
            eval_metric="auc",
            early_stopping_rounds=100,
            n_jobs=-1,
            random_state=42,
        )
    if lgb is not None:
        models["LightGBM"] = lgb.LGBMClassifier(
            n_estimators=1500,
            learning_rate=0.05,
            num_leaves=63,
            subsample=0.9,
            colsample_bytree=0.9,
            n_jobs=-1,
            random_state=42,
            verbose=-1,
        )
    if cb is not None:
        models["CatBoost"] = cb.CatBoostClassifier(
            iterations=1500,
            learning_rate=0.05,
            depth=6,
            random_seed=42,
            eval_metric="AUC",
            verbose=False,
            allow_writing_files=False,
        )
    models["HistGradientBoosting"] = HistGradientBoostingClassifier(
        max_iter=600,
        learning_rate=0.05,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=30,
        random_state=42,
    )
    models["RandomForest"] = RandomForestClassifier(
        n_estimators=300,
        max_depth=16,
        min_samples_leaf=4,
        n_jobs=-1,
        random_state=42,
    )
    models["LogisticRegression"] = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=3000, class_weight="balanced", solver="lbfgs"),
    )
    if not args.skip_tabm:
        models["TabM"] = TabMClassifier(n_features=len(features), epochs=25)
    if args.models:
        wanted = {item.strip().lower() for item in args.models.split(",") if item.strip()}
        models = {name: model for name, model in models.items() if name.lower() in wanted}

    results: dict[str, dict] = {}
    for name, model in models.items():
        print(f"=== fitting {name} ===", flush=True)
        kwargs = {}
        if name in {"XGBoost", "LightGBM", "CatBoost"}:
            kwargs["eval_set"] = [(X_val, y_val)]
            if name == "LightGBM":
                kwargs["callbacks"] = [lgb.early_stopping(100, verbose=False)]
        if name == "TabM":
            kwargs["X_val"] = X_val
            kwargs["y_val"] = y_val
        model, fit_s = timed_fit(model, X_train, y_train, **kwargs)
        val_score, val_predict_s = timed_predict(model, X_val)
        test_score, test_predict_s = timed_predict(model, X_test)
        extra = {}
        for attr in ["best_iteration_", "best_iteration", "best_epoch"]:
            if hasattr(model, attr):
                try:
                    extra["best_iteration"] = int(getattr(model, attr))
                except (TypeError, ValueError):
                    pass
        results[name] = {
            "train_seconds": round(fit_s, 3),
            "val_inference_seconds": round(val_predict_s, 3),
            "test_inference_seconds": round(test_predict_s, 3),
            "test_inference_ms_per_1000": round(test_predict_s / len(X_test) * 1000.0 * 1000.0, 3),
            **extra,
            "val": metrics(y_val, val_score),
            "test": metrics(y_test, test_score),
        }
        print(json.dumps({name: results[name]["test"]}, ensure_ascii=False), flush=True)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "task": "next-15-min crash occurrence on a road segment",
                "dataset": "NYC 2024 real labels, 1:5 case-control, Jan-Apr train / May val / June test",
                "features": features,
                "results": results,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {output}", flush=True)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        names = list(results)
        aucs = [results[n]["test"]["auc"] for n in names]
        aps = [results[n]["test"]["average_precision"] for n in names]
        lifts = [results[n]["test"]["top_10pct_lift"] for n in names]
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        for ax, values, title in zip(axes, [aucs, aps, lifts], ["Test AUC", "Test AP", "Top-10% lift"]):
            ax.barh(names, values, color="#4472c4")
            ax.set_title(title)
            ax.grid(axis="x", alpha=0.25)
            for index, value in enumerate(values):
                ax.text(value, index, f" {value:.4f}", va="center", fontsize=9)
        fig.suptitle("Street-level 15-min NYC road crash risk: model comparison (June test)")
        fig.tight_layout()
        plot = Path(args.plot)
        plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(plot, dpi=160)
        plt.close(fig)
        print(f"Wrote {plot}", flush=True)
    except Exception as exc:  # plotting is optional
        print(f"Plot skipped: {exc}", flush=True)


if __name__ == "__main__":
    main()
