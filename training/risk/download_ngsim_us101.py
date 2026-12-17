"""Download the three public NGSIM US-101 trajectory segments used for calibration.

The files are the Savitzky-Golay window-11 derivative copies published by
``Rim-El-Ballouli/NGSIM-US-101-trajectory-dataset-smoothing``.  The original
source is the U.S. DOT/FHWA NGSIM dataset (8ect-6jqj, DOI 10.21949/1504477).
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

BASE_URL = (
    "https://raw.githubusercontent.com/Rim-El-Ballouli/"
    "NGSIM-US-101-trajectory-dataset-smoothing/master/"
    "smoothed-dataset/window-11"
)
FILES = [
    "0750_0805_us101_smoothed_11_.zip",
    "0805_0820_us101_smoothed_11_.zip",
    "0820_0835_us101_smoothed_11_.zip",
]


def download(url: str, destination: Path, retries: int = 3) -> None:
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=180) as response:
                payload = response.read()
            destination.write_bytes(payload)
            return
        except Exception as exc:  # noqa: BLE001
            print(f"attempt {attempt} failed for {url}: {exc}", flush=True)
            if attempt == retries:
                raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="data/risk/raw")
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename in FILES:
        target = output_dir / filename
        if target.exists() and target.stat().st_size > 1_000_000:
            print(f"exists: {target}")
            continue
        download(f"{BASE_URL}/{filename}", target)
        print(f"downloaded: {target} ({target.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
