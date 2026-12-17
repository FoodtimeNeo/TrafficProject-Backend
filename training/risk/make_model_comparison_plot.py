"""Build the full-data model-comparison figure from saved experiment JSON files."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    tuning = json.loads(Path("data/risk/model_tuning_gbdt.json").read_text(encoding="utf-8"))
    full = json.loads(Path("data/risk/model_comparison_full_no_tabm.json").read_text(encoding="utf-8"))
    deep = json.loads(Path("data/risk/deep_model_results.json").read_text(encoding="utf-8"))

    chosen: dict[str, dict] = {}
    for name in ["CatBoost", "XGBoost", "LightGBM"]:
        chosen[name] = tuning["best_by_validation"][name]
    for name in ["HistGradientBoosting", "RandomForest", "LogisticRegression"]:
        chosen[name] = full["results"][name]
    for name in ["MLP", "FTTransformer", "TabM", "TabNet"]:
        chosen[name] = deep["results"][name]

    ordered = sorted(chosen, key=lambda name: chosen[name]["test"]["auc"])
    aucs = [chosen[name]["test"]["auc"] for name in ordered]
    aps = [chosen[name]["test"]["average_precision"] for name in ordered]
    colors = ["#d7191c" if name == "XGBoost" else "#4472c4" for name in ordered]
    labels = [name.replace("FTTransformer", "FT-Transformer") for name in ordered]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.6))
    for ax, values, title in zip(axes, [aucs, aps], ["June test AUC", "June test average precision"]):
        ax.barh(labels, values, color=colors)
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.25)
        for index, value in enumerate(values):
            ax.text(value, index, f" {value:.4f}", va="center", fontsize=9)
    fig.suptitle("Street-level 15-min NYC crash risk: full-data model comparison")
    fig.tight_layout()
    output = Path("docs/figures/road_risk_model_comparison.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
