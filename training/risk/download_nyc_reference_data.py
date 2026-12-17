"""Download the NYC 2024 crash records and hourly weather used by the risk model.

Sources:
- NYC OpenData Motor Vehicle Collisions: resource h9gi-nx95
- Open-Meteo Historical Weather API (New York)

The Street Centerline is downloaded separately by
``download_nyc_centerline.py``.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import urllib.parse
import urllib.request
from pathlib import Path

CRASH_URL = "https://data.cityofnewyork.us/resource/h9gi-nx95.csv"
WEATHER_FIELDS = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "rain",
    "snowfall",
    "snow_depth",
    "weather_code",
    "wind_speed_10m",
    "wind_gusts_10m",
]


def download_crashes(output: Path) -> None:
    offset = 0
    limit = 50000
    header: list[str] | None = None
    rows_written = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        while True:
            params = {
                "$limit": str(limit),
                "$offset": str(offset),
                "$where": (
                    "crash_date >= '2024-01-01T00:00:00' "
                    "AND crash_date < '2024-07-01T00:00:00'"
                ),
            }
            url = CRASH_URL + "?" + urllib.parse.urlencode(params)
            request = urllib.request.Request(url, headers={"User-Agent": "TrafficProject-RiskResearch/1.0"})
            with urllib.request.urlopen(request, timeout=180) as response:
                text = response.read().decode("utf-8-sig")
            reader = csv.reader(io.StringIO(text))
            page_header = next(reader, None)
            if page_header is None:
                break
            if header is None:
                header = page_header
                writer.writerow(header)
            page_rows = list(reader)
            writer.writerows(page_rows)
            rows_written += len(page_rows)
            print(f"crash rows: {rows_written}", flush=True)
            if len(page_rows) < limit:
                break
            offset += len(page_rows)


def download_weather(output: Path) -> None:
    params = {
        "latitude": "40.7128",
        "longitude": "-74.0060",
        "start_date": "2024-01-01",
        "end_date": "2024-06-30",
        "hourly": ",".join(WEATHER_FIELDS),
        "timezone": "America/New_York",
    }
    url = "https://archive-api.open-meteo.com/v1/archive?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(url, headers={"User-Agent": "TrafficProject-RiskResearch/1.0"})
    with urllib.request.urlopen(request, timeout=180) as response:
        payload = json.loads(response.read().decode("utf-8"))
    hourly = payload.get("hourly") or {}
    times = hourly.get("time") or []
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time"] + WEATHER_FIELDS)
        for index, timestamp in enumerate(times):
            writer.writerow([timestamp] + [hourly.get(field, [None] * len(times))[index] for field in WEATHER_FIELDS])
    print(f"weather rows: {len(times)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="data/risk/raw")
    parser.add_argument("--crashes-name", default="nyc_crashes_2024_01_06.csv")
    parser.add_argument("--weather-name", default="open_meteo_weather_2024_01_06.csv")
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    download_crashes(output_dir / args.crashes_name)
    download_weather(output_dir / args.weather_name)


if __name__ == "__main__":
    main()
