"""Apply the real-data NYC road crash-risk model to the TRAFFIC sandbox network.

The sandbox has no Beijing accident labels, so this demo deliberately labels
the output as a *relative, feature-transfer* risk prior.  Static sandbox road
attributes (type, lanes, speed limit, length, junction degree) and the current
time/weather are passed through the exact deployment feature schema of the
model trained on real NYC 2024 crash labels.

It writes a ranked CSV and a self-contained SVG/HTML preview.  It does not
pretend that the sandbox's scripted events are an accident dataset.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from yolobase.risk import RoadRiskModel
from yolobase.risk.road import WEATHER_DEFAULTS


def load_sandbox_segments(network_path: Path) -> tuple[list[dict], dict]:
    network = json.loads(network_path.read_text(encoding="utf-8"))
    nodes = {node["id"]: node for node in network.get("nodes", [])}
    degrees: dict[str, int] = {}
    for road in network.get("roads", []):
        for node_id in (road.get("from_node"), road.get("to_node")):
            if node_id:
                degrees[node_id] = degrees.get(node_id, 0) + 1
    segments: list[dict] = []
    for road in network.get("roads", []):
        endpoints = [degrees.get(road.get("from_node"), 1), degrees.get(road.get("to_node"), 1)]
        segments.append(
            {
                "segment_id": str(road["id"]),
                "name": road.get("name") or str(road["id"]),
                "road_type": str(road.get("type") or "unknown"),
                "lane_count": int(road.get("lanes_per_dir") or 2),
                "speed_limit": float(road.get("speed_limit_kmh") or 50.0),
                "length_m": float(road.get("length_m") or 100.0),
                "bidirectional": bool(road.get("bidirectional", True)),
                "node_degree_max": float(max(endpoints)),
                "node_degree_mean": float(sum(endpoints) / 2.0),
                "points": road.get("points") or [],
                "from_node": road.get("from_node"),
                "to_node": road.get("to_node"),
            }
        )
    # Keep only features the model accepts for prediction, but retain geometry in a
    # separate lookup for the preview renderer.
    geometry = {item["segment_id"]: item.pop("points") for item in segments}
    return segments, {"network": network, "nodes": nodes, "geometry": geometry}


def write_preview(path: Path, predictions: list[dict], context: dict) -> None:
    geometry = context["geometry"]
    nodes = context["nodes"]
    points = [point for coords in geometry.values() for point in coords]
    if not points:
        return
    xs = [float(point[0]) for point in points]
    zs = [float(point[2]) for point in points]
    min_x, max_x = min(xs), max(xs)
    min_z, max_z = min(zs), max(zs)
    width, height, pad = 1200, 800, 60
    scale = min((width - 2 * pad) / max(max_x - min_x, 1.0), (height - 2 * pad) / max(max_z - min_z, 1.0))

    def project(point: list[float]) -> tuple[float, float]:
        return (
            pad + (float(point[0]) - min_x) * scale,
            pad + (float(point[2]) - min_z) * scale,
        )

    colors = {"normal": "#2c7bb6", "busy": "#fdae61", "risk": "#f46d43", "danger": "#d7191c"}
    by_id = {item["segment_id"]: item for item in predictions}
    lines = []
    for segment_id, coords in geometry.items():
        if len(coords) < 2:
            continue
        projected = " ".join(f"{x:.1f},{y:.1f}" for x, y in (project(point) for point in coords))
        prediction = by_id.get(segment_id, {})
        color = colors.get(prediction.get("risk_level"), "#9e9e9e")
        lines.append(
            f'<polyline points="{projected}" fill="none" stroke="{color}" '
            f'stroke-width="{3 + 8 * prediction.get("risk_score", 0):.1f}" '
            f'stroke-linecap="round" stroke-linejoin="round" opacity="0.9">'
            f"<title>{html.escape(prediction.get('name', segment_id))}: "
            f"{prediction.get('risk_score', 0):.1%} </title></polyline>"
        )
    top = sorted(predictions, key=lambda item: item["risk_score"], reverse=True)[:8]
    top_html = "".join(
        f"<li>{html.escape(item['name'])} — {item['risk_level']} ({item['risk_score']:.1%})</li>"
        for item in top
    )
    page = f"""<!doctype html>
<html lang="zh"><meta charset="utf-8"><title>Sandbox road risk prior</title>
<style>body{{margin:0;background:#0e1726;color:#e6edf7;font-family:system-ui,sans-serif}}
main{{display:grid;grid-template-columns:1fr 330px;min-height:100vh}}
svg{{background:#111c2e;width:100%;height:100vh}} aside{{padding:20px;background:#17243a}}
h1{{font-size:18px}} li{{margin:8px 0;line-height:1.35}} small{{color:#a9bad1}}</style>
<main><svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">{''.join(lines)}</svg>
<aside><h1>Road crash-risk prior</h1>
<p><small>Real NYC 2024+weather model → transferable road features applied to the sandbox network.
This is a relative risk rank, not a Beijing accident probability.</small></p>
<p><small>{html.escape(context['context_line'])}</small></p>
<h2>Top 8</h2><ol>{top_html}</ol></aside></main></html>"""
    path.write_text(page, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--network",
        default=str(REPO_ROOT.parent / "TrafficProject-Sandbox" / "data" / "road_network.json"),
        help="Path to TrafficProject-Sandbox road_network.json",
    )
    parser.add_argument("--timestamp", default="")
    parser.add_argument("--output-dir", default="data/risk/sandbox_demo")
    args = parser.parse_args()
    network_path = Path(args.network).resolve()
    segments, context = load_sandbox_segments(network_path)
    timestamp = datetime.fromisoformat(args.timestamp) if args.timestamp else datetime.now()
    weather = dict(WEATHER_DEFAULTS)
    result = RoadRiskModel().predict(segments, timestamp=timestamp, weather=weather)
    predictions = sorted(result["predictions"], key=lambda item: item["risk_score"], reverse=True)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "sandbox_road_risk.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "segment_id",
                "name",
                "risk_score",
                "risk_level",
                "model_sample_score",
                "prior_adjusted_probability_15min",
                "horizon_minutes",
                "forecast_time",
                "reason",
            ],
        )
        writer.writeheader()
        for item in predictions:
            writer.writerow({**item, "reason": "；".join(item["reason"])})
    context["context_line"] = (
        f"forecast {timestamp.isoformat(timespec='seconds')}; model={result['model']}; "
        f"weather default={weather}"
    )
    write_preview(output_dir / "sandbox_road_risk.html", predictions, context)
    summary = {
        "network": str(network_path),
        "timestamp": timestamp.isoformat(timespec="seconds"),
        "model": result["model"],
        "model_card": result["forecast"],
        "risk_index_definition": result["risk_index_definition"],
        "top_roads": predictions[:10],
        "risk_level_counts": {
            level: sum(1 for item in predictions if item["risk_level"] == level)
            for level in ["normal", "busy", "risk", "danger"]
        },
        "outputs": {"csv": str(csv_path), "html": str(output_dir / "sandbox_road_risk.html")},
    }
    (output_dir / "sandbox_road_risk_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
