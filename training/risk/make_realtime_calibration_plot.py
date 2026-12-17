"""Plot the NGSIM calibration of the real-time surrogate-safety risk index."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main() -> None:
    config = json.loads(Path("configs/realtime_risk_calibration.json").read_text(encoding="utf-8"))
    windows = pd.read_csv("data/risk/ngsim_risk_windows.csv")
    scale = float(config["window"]["risk_scale"])
    segments = list(windows["segment"].drop_duplicates())

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))

    max_conflicts = int(windows["conflict_count"].max())
    counts = np.arange(0, max_conflicts + 1)
    width = 0.26
    for offset, segment in enumerate(segments):
        values = windows.loc[windows["segment"] == segment, "conflict_count"]
        frequency = np.array([(values == count).mean() for count in counts])
        axes[0].bar(
            counts + (offset - 1) * width,
            frequency,
            width=width,
            label=segment.replace("_us101_smoothed_11_.zip", "").replace("_", "-"),
        )
    axes[0].set_xlabel("Distinct conflicting follower/leader pairs in 15 s window")
    axes[0].set_ylabel("Share of windows")
    axes[0].set_title("NGSIM US-101 window conflict-count distributions")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    n = np.arange(0, 16)
    risk = 1.0 - np.exp(-n / scale)
    axes[1].plot(n, risk, color="#1f77b4", marker="o", markersize=4, label=r"$1-e^{-N/6.492}$")
    for threshold, label in [(0.25, "normal/busy"), (0.5, "busy/risk"), (0.75, "risk/danger")]:
        axes[1].axhline(threshold, color="gray", linestyle="--", linewidth=0.9)
        axes[1].text(15.1, threshold, label, va="center", fontsize=8, color="#555555")
    axes[1].axvline(9, color="#d62728", linestyle=":", linewidth=1.2)
    axes[1].text(8.7, 0.1, "q99 = 9", color="#d62728", fontsize=9, ha="right")
    axes[1].scatter([9], [0.75], color="#d62728", zorder=5)
    axes[1].set_xlim(0, 15)
    axes[1].set_ylim(0, 1.0)
    axes[1].set_xlabel("Conflict count N in trailing 15 s")
    axes[1].set_ylabel("Risk index")
    axes[1].set_title("Calibrated risk mapping")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8, loc="upper left")

    fig.suptitle("Real-time surrogate-safety risk calibration on NGSIM US-101")
    fig.tight_layout()
    output = Path("docs/figures/realtime_risk_calibration.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=170)
    plt.close(fig)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
