"""Train deep tabular models on the full NYC road-risk task and save artifacts.

Models:
  * MLP baseline (3 layers)
  * FT-Transformer-style model (feature tokenizer + CLS token)
  * TabM (ICLR 2025, parameter-efficient MLP ensemble)
  * TabNet (attentive tabular network)

All models use the same 26 transferable features and chronological split as
the production XGBoost model.  Artifacts are written to
``models/road_risk/deep`` and results to ``data/risk/deep_model_results.json``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from compare_road_risk_models import TabMClassifier, load_frame, metrics
from deep_tabular_models import FTTransformerClassifier, MLPClassifier


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roads", default="data/risk/processed/nyc_road_features.csv.gz")
    parser.add_argument("--cases", default="data/risk/processed/nyc_road_risk_cases.csv.gz")
    parser.add_argument("--metadata", default="configs/nyc_road_risk_model.json")
    parser.add_argument("--artifact-dir", default="models/road_risk/deep")
    parser.add_argument("--output", default="data/risk/deep_model_results.json")
    parser.add_argument("--models", default="mlp,ftt,tabm,tabnet")
    parser.add_argument("--mlp-epochs", type=int, default=30)
    parser.add_argument("--ftt-epochs", type=int, default=15)
    parser.add_argument("--ftt-layers", type=int, default=2)
    parser.add_argument("--tabm-epochs", type=int, default=25)
    parser.add_argument("--tabnet-epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    frame, features = load_frame(Path(args.roads), Path(args.cases), Path(args.metadata))
    train = frame[frame["split"] == "train"]
    val = frame[frame["split"] == "val"]
    test = frame[frame["split"] == "test"]
    X_train, y_train = train[features].to_numpy(dtype=np.float32), train["label"].to_numpy()
    X_val, y_val = val[features].to_numpy(dtype=np.float32), val["label"].to_numpy()
    X_test, y_test = test[features].to_numpy(dtype=np.float32), test["label"].to_numpy()
    print(f"train={len(train)} val={len(val)} test={len(test)} features={len(features)}", flush=True)

    artifact_dir = Path(args.artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(output.read_text(encoding="utf-8")) if output.exists() else {}
    results: dict = existing.get("results", {})
    requested = [item.strip().lower() for item in args.models.split(",") if item.strip()]

    def score_model(name: str, model, fit_seconds: float, extra: dict | None = None) -> None:
        val_score = model.predict_proba(X_val)[:, 1]
        test_score = model.predict_proba(X_test)[:, 1]
        results[name] = {
            "fit_seconds": round(fit_seconds, 3),
            "val": metrics(y_val, val_score),
            "test": metrics(y_test, test_score),
            "artifact": extra.pop("artifact") if extra and "artifact" in extra else None,
            **(extra or {}),
        }
        print(json.dumps({name: results[name]["test"]}, ensure_ascii=False), flush=True)

    if "mlp" in requested:
        print("=== MLP ===", flush=True)
        model = MLPClassifier(
            n_features=len(features),
            hidden_sizes=(256, 128),
            dropout=0.1,
            epochs=args.mlp_epochs,
            batch_size=1024,
            learning_rate=1e-3,
            patience=5,
            seed=args.seed,
        )
        started = time.perf_counter()
        model.fit(X_train, y_train, X_val=X_val, y_val=y_val)
        fit_seconds = time.perf_counter() - started
        path = artifact_dir / "mlp.pt"
        model.save(path)
        score_model("MLP", model, fit_seconds, {"artifact": str(path).replace("\\", "/"), "params": model.params})

    if "ftt" in requested:
        print("=== FT-Transformer ===", flush=True)
        model = FTTransformerClassifier(
            n_features=len(features),
            d_model=64,
            n_heads=4,
            n_layers=args.ftt_layers,
            d_ff=128,
            dropout=0.1,
            epochs=args.ftt_epochs,
            batch_size=1024,
            learning_rate=1e-3,
            patience=4,
            seed=args.seed,
        )
        started = time.perf_counter()
        model.fit(X_train, y_train, X_val=X_val, y_val=y_val)
        fit_seconds = time.perf_counter() - started
        path = artifact_dir / "ftt.pt"
        model.save(path)
        score_model("FTTransformer", model, fit_seconds, {"artifact": str(path).replace("\\", "/"), "params": model.params})

    if "tabm" in requested:
        print("=== TabM ===", flush=True)
        model = TabMClassifier(
            n_features=len(features),
            epochs=args.tabm_epochs,
            batch_size=1024,
            learning_rate=1e-3,
            weight_decay=1e-4,
            k=16,
            n_blocks=2,
            d_block=128,
            dropout=0.1,
            seed=args.seed,
        )
        started = time.perf_counter()
        model.fit(X_train, y_train, X_val=X_val, y_val=y_val)
        fit_seconds = time.perf_counter() - started
        path = artifact_dir / "tabm.pt"
        model.save(path)
        score_model(
            "TabM",
            model,
            fit_seconds,
            {
                "artifact": str(path).replace("\\", "/"),
                "params": {"k": model.k, "n_blocks": model.n_blocks, "d_block": model.d_block, "dropout": model.dropout},
                "best_epoch": model.best_epoch,
            },
        )

    if "tabnet" in requested:
        print("=== TabNet ===", flush=True)
        from pytorch_tabnet.tab_model import TabNetClassifier

        torch.set_num_threads(16)
        scaler = StandardScaler().fit(X_train)
        X_train_s = scaler.transform(X_train).astype(np.float32)
        X_val_s = scaler.transform(X_val).astype(np.float32)
        X_test_s = scaler.transform(X_test).astype(np.float32)
        model = TabNetClassifier(
            input_dim=len(features),
            output_dim=2,
            n_d=16,
            n_a=16,
            n_steps=3,
            gamma=1.3,
            lambda_sparse=1e-3,
            seed=args.seed,
            verbose=0,
            device_name="cpu",
        )
        started = time.perf_counter()
        model.fit(
            X_train_s,
            y_train,
            eval_set=[(X_val_s, y_val)],
            eval_name=["val"],
            eval_metric=["auc"],
            max_epochs=args.tabnet_epochs,
            patience=5,
            batch_size=2048,
            virtual_batch_size=128,
            num_workers=0,
            drop_last=False,
        )
        fit_seconds = time.perf_counter() - started
        model_path = artifact_dir / "tabnet"
        model.save_model(str(model_path))
        scaler_path = artifact_dir / "tabnet_scaler.joblib"
        joblib.dump(scaler, scaler_path)
        val_score = model.predict_proba(X_val_s)[:, 1]
        test_score = model.predict_proba(X_test_s)[:, 1]
        results["TabNet"] = {
            "fit_seconds": round(fit_seconds, 3),
            "val": metrics(y_val, val_score),
            "test": metrics(y_test, test_score),
            "artifact": str(artifact_dir / "tabnet.zip").replace("\\", "/"),
            "scaler_artifact": str(scaler_path).replace("\\", "/"),
            "params": {"n_d": 16, "n_a": 16, "n_steps": 3},
        }
        print(json.dumps({"TabNet": results["TabNet"]["test"]}, ensure_ascii=False), flush=True)

    payload = {
        "task": "next-15-min road crash occurrence; deep tabular models",
        "features": features,
        "models": requested,
        "results": results,
    }
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {output}", flush=True)


if __name__ == "__main__":
    main()
