"""Download the public NYC Street Centerline (CSCL) dataset.

Source: https://data.cityofnewyork.us/City-Government/Centerline/inkn-q76z
The dataset is used only as real road-context features (length, lanes, posted
speed, roadway type, etc.) for the road-level risk model.  Geometry is kept so
crashes can be assigned to the nearest street segment.
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

RESOURCE = "https://data.cityofnewyork.us/resource/inkn-q76z.json"
FIELDS = [
    "physicalid",
    "rw_type",
    "posted_speed",
    "segmentlength",
    "streetwidth",
    "number_travel_lanes",
    "number_park_lanes",
    "number_total_lanes",
    "bike_lane",
    "truck_route_type",
    "boroughcode",
    "segment_type",
    "full_street_name",
    "trafdir",
    "the_geom",
]


def fetch_page(offset: int, limit: int, retries: int = 4) -> list[dict]:
    params = {
        "$limit": str(limit),
        "$offset": str(offset),
        "$order": ":id",
        "$select": ",".join(FIELDS),
    }
    url = RESOURCE + "?" + urllib.parse.urlencode(params)
    for attempt in range(1, retries + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "TrafficProject-RiskResearch/1.0"})
            with urllib.request.urlopen(request, timeout=120) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if not isinstance(payload, list):
                raise ValueError(f"unexpected payload: {str(payload)[:300]}")
            return payload
        except Exception as exc:  # noqa: BLE001 - network diagnostics are intentionally reported
            print(f"page offset={offset} attempt={attempt} failed: {exc}", flush=True)
            if attempt == retries:
                raise
            time.sleep(2.0 * attempt)
    return []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/risk/raw/nyc_street_centerline.jsonl.gz")
    parser.add_argument("--limit", type=int, default=50000)
    parser.add_argument("--max-rows", type=int, default=0, help="0 = download all rows")
    args = parser.parse_args()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    offset = 0
    rows = 0
    with gzip.open(output, "wt", encoding="utf-8") as handle:
        while True:
            page = fetch_page(offset, args.limit)
            if not page:
                break
            for item in page:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
            rows += len(page)
            offset += len(page)
            print(f"downloaded rows={rows}", flush=True)
            if args.max_rows and rows >= args.max_rows:
                break
            if len(page) < args.limit:
                break
    meta = {
        "source": "NYC OpenData Centerline (CSCL)",
        "dataset_id": "inkn-q76z",
        "url": "https://data.cityofnewyork.us/City-Government/Centerline/inkn-q76z",
        "rows_downloaded": rows,
        "fields": FIELDS,
        "output": str(output),
    }
    output.with_suffix(output.suffix + ".meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Wrote {rows} rows to {output}")


if __name__ == "__main__":
    main()
