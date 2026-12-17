"""Plot the CPU inference-speed benchmark results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    payload = json.loads(Path("data/risk/inference_speed_benchmark.json").read_text(encoding="utf-8"))
    results = payload["results"]
    ordered = sorted(results, key=lambda name: results[name]["large_batch"]["median_ms"])
    labels = [name.replace("FTTransformer", "FT-Transformer") for name in ordered]
    large = [results[name]["large_batch"]["median_ms"] for name in ordered]
    small = [results[name]["small_batch"]["median_ms"] for name in ordered]
    colors = ["#d7191c" if name == "XGBoost (deployed)" else "#4472c4" for name in ordered]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.5), sharey=True)
    for ax, values, title in zip(
        axes,
        [large, small],
        ["10,000-row batch latency (ms, log scale)", "33-row batch latency (ms, log scale)"],
    ):
        ax.barh(labels, values, color=colors)
        ax.set_xscale("log")
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.25, which="both")
        for index, value in enumerate(values):
            ax.text(value * 1.08, index, f"{value:.3f}", va="center", fontsize=8)
    fig.suptitle("CPU inference latency: 8 threads, AMD Ryzen 9 7945HX")
    fig.tight_layout()
    output = Path("docs/figures/road_risk_inference_speed.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
