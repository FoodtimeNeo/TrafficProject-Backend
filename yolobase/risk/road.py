"""Real-data road crash-risk prediction (next 15 minutes).

The model is trained by ``training/risk/train_nyc_road_risk.py`` on real New
York City crash labels, Street Centerline attributes, and Open-Meteo weather.
It is intentionally **not** a Beijing/Shanghai-specific accident probability:
for a new city the input road attributes and weather are fed through the same
transferable feature schema, and the returned score is a relative risk index.
"""

from __future__ import annotations

import json
import math
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from .core import BASE_DIR

DEFAULT_MODEL_PATH = BASE_DIR / "models" / "road_risk" / "nyc_road_risk_15min.ubj"
DEFAULT_METADATA_PATH = BASE_DIR / "configs" / "nyc_road_risk_model.json"
WEATHER_FIELDS = (
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "rain",
    "snowfall",
    "wind_speed_10m",
)
WEATHER_DEFAULTS = {
    "temperature_2m": 20.0,
    "relative_humidity_2m": 60.0,
    "precipitation": 0.0,
    "rain": 0.0,
    "snowfall": 0.0,
    "wind_speed_10m": 8.0,
}

# NYC CSCL RW_TYPE codes -> sandbox / application road types.
_ROAD_TYPE_TO_RW = {
    "expressway": "2",
    "highway": "2",
    "motorway": "2",
    "trunk": "2",
    "overpass": "2",
    "bridge": "3",
    "tunnel": "4",
    "ramp": "9",
    "alley": "10",
    "street": "1",
    "urban": "1",
    "roundabout": "1",
    "arterial": "1",
    "collector": "1",
    "local": "1",
    "residential": "1",
    "main": "1",
    "secondary": "1",
    "branch": "1",
}


def percentile_rank(values: list[float] | np.ndarray) -> np.ndarray:
    """Return average-rank percentiles in (0, 1), with ties sharing a rank."""

    scores = np.asarray(values, dtype=float)
    n = len(scores)
    if n == 0:
        return np.empty(0, dtype=float)
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        average_rank = (i + 1 + j) / 2.0  # 1-based average rank
        ranks[order[i:j]] = average_rank
        i = j
    return (ranks - 0.5) / n


def _road_rw_code(segment: dict[str, Any]) -> str:
    rw = segment.get("rw_type")
    if rw is not None:
        text = str(rw).strip()
        if text in {"1", "2", "3", "4", "9", "10", "13"}:
            return text
    road_type = str(segment.get("road_type") or segment.get("type") or "unknown").strip().lower()
    return _ROAD_TYPE_TO_RW.get(road_type, "1")


def _default_weather(weather: dict[str, Any] | None) -> dict[str, float]:
    merged = dict(WEATHER_DEFAULTS)
    if weather:
        for key in WEATHER_FIELDS:
            if weather.get(key) is not None:
                try:
                    merged[key] = float(weather[key])
                except (TypeError, ValueError):
                    pass
    return merged


def fetch_current_weather(latitude: float, longitude: float, timeout_s: float = 5.0) -> dict[str, float] | None:
    """Fetch current weather from Open-Meteo; returns None on any failure."""

    params = urllib.parse.urlencode(
        {
            "latitude": f"{latitude:.4f}",
            "longitude": f"{longitude:.4f}",
            "current": ",".join(WEATHER_FIELDS),
            "timezone": "auto",
        }
    )
    try:
        with urllib.request.urlopen(
            f"https://api.open-meteo.com/v1/forecast?{params}",
            timeout=timeout_s,
        ) as response:
            payload = json.loads(response.read().decode("utf-8"))
        current = payload.get("current") or {}
        values = {key: float(current.get(key, WEATHER_DEFAULTS[key])) for key in WEATHER_FIELDS}
        return values
    except Exception:  # noqa: BLE001 - network is an optional enrichment, never a hard dependency
        return None


class RoadRiskModel:
    """Load and score the real-data NYC next-15-minute crash-risk model."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        metadata_path: str | Path | None = None,
    ) -> None:
        self.model_path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
        self.metadata_path = Path(metadata_path) if metadata_path is not None else DEFAULT_METADATA_PATH
        if not self.metadata_path.exists():
            raise FileNotFoundError(f"road-risk metadata not found: {self.metadata_path}")
        self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        self.features: list[str] = list(self.metadata["features"])
        self.rw_categories: list[str] = list(self.metadata.get("rw_categories") or [])
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            try:
                from xgboost import XGBClassifier
            except ImportError as exc:  # pragma: no cover - depends on optional runtime dependency
                raise RuntimeError(
                    "road crash-risk prediction requires the optional 'xgboost' package; "
                    "install requirements-base.txt"
                ) from exc
            if not self.model_path.exists():
                raise FileNotFoundError(f"road-risk model not found: {self.model_path}")
            model = XGBClassifier()
            model.load_model(str(self.model_path))
            self._model = model
        return self._model

    def _feature_vector(
        self,
        segment: dict[str, Any],
        timestamp: datetime,
        weather: dict[str, float],
    ) -> dict[str, float]:
        lanes = float(segment.get("lane_count") or segment.get("lanes") or 2.0)
        speed_limit_kmh = float(segment.get("speed_limit") or 40.0)
        speed_mph = speed_limit_kmh / 1.609344
        length_m = float(segment.get("length_m") or 200.0)
        lane_km = lanes * length_m / 1000.0
        if segment.get("oneway") is not None:
            oneway = 1.0 if segment.get("oneway") else 0.0
        elif segment.get("bidirectional") is not None:
            oneway = 0.0 if segment.get("bidirectional") else 1.0
        else:
            oneway = 0.0
        node_degree_max = float(segment.get("node_degree_max") or 2.0)
        node_degree_mean = float(segment.get("node_degree_mean") or node_degree_max)
        minute = timestamp.hour * 60 + timestamp.minute + timestamp.second / 60.0
        day_of_week = float(timestamp.weekday())
        rw_code = _road_rw_code(segment)
        row: dict[str, float] = {
            "lanes": lanes,
            "posted_speed_mph": speed_mph,
            "length_m": length_m,
            "lane_km": lane_km,
            "oneway": oneway,
            "node_degree_max": node_degree_max,
            "node_degree_mean": node_degree_mean,
            "temperature_2m": weather["temperature_2m"],
            "relative_humidity_2m": weather["relative_humidity_2m"],
            "precipitation": weather["precipitation"],
            "rain": weather["rain"],
            "snowfall": weather["snowfall"],
            "wind_speed_10m": weather["wind_speed_10m"],
            "hour_sin": math.sin(2.0 * math.pi * minute / 1440.0),
            "hour_cos": math.cos(2.0 * math.pi * minute / 1440.0),
            "dow_sin": math.sin(2.0 * math.pi * day_of_week / 7.0),
            "dow_cos": math.cos(2.0 * math.pi * day_of_week / 7.0),
            "is_weekend": 1.0 if day_of_week >= 5.0 else 0.0,
        }
        for category in self.rw_categories:
            row[f"rw_{category}"] = 1.0 if rw_code == category else 0.0
        row["rw_other"] = 1.0 if rw_code not in self.rw_categories else 0.0
        return row

    def predict(
        self,
        segments: list[dict[str, Any]],
        timestamp: datetime | str | None = None,
        weather: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not segments:
            return {
                "model": "nyc_road_risk_15min",
                "predictions": [],
                "risk_index_definition": "relative rank within the supplied candidate road network",
            }
        if isinstance(timestamp, str):
            timestamp = datetime.fromisoformat(timestamp)
        timestamp = timestamp or datetime.now()
        if timestamp.tzinfo is not None:
            timestamp = timestamp.replace(tzinfo=None)
        used_weather = _default_weather(weather)
        rows = [self._feature_vector(segment, timestamp, used_weather) for segment in segments]
        matrix = np.asarray([[row.get(name, 0.0) for name in self.features] for row in rows], dtype=np.float64)
        sample_probability = self._get_model().predict_proba(matrix)[:, 1]
        relative = percentile_rank(sample_probability)
        q = float(self.metadata.get("deployment", {}).get("case_control_rate", 0.0))
        calibrated = np.empty(len(sample_probability), dtype=float)
        for index, probability in enumerate(sample_probability.astype(float)):
            clipped = min(max(probability, 1e-9), 1.0 - 1e-9)
            logit = math.log(clipped / (1.0 - clipped))
            if q > 0:
                logit += math.log(q)
            calibrated[index] = 1.0 / (1.0 + math.exp(-logit))
        forecast_metadata = {
            "model_task": self.metadata.get("task"),
            "training_data": self.metadata.get("data"),
            "language": "case-control model scores are not crash probabilities; "
            "risk_score is a within-network relative percentile",
            "timestamp": timestamp.isoformat(timespec="seconds"),
            "weather": used_weather,
        }
        predictions: list[dict[str, Any]] = []
        for index, segment in enumerate(segments):
            score = float(relative[index])
            if score >= 0.90:
                level = "danger"
            elif score >= 0.75:
                level = "risk"
            elif score >= 0.50:
                level = "busy"
            else:
                level = "normal"
            predictions.append(
                {
                    "segment_id": str(segment.get("segment_id") or segment.get("id") or index),
                    "name": segment.get("name") or "",
                    "risk_score": round(score, 4),
                    "risk_level": level,
                    "model_sample_score": round(float(sample_probability[index]), 6),
                    "prior_adjusted_probability_15min": float(calibrated[index]),
                    "horizon_minutes": 15,
                    "forecast_time": timestamp.isoformat(timespec="seconds"),
                    "reason": self._reason(segment, score, used_weather),
                }
            )
        return {
            "model": "nyc_road_risk_15min",
            "forecast": forecast_metadata,
            "predictions": predictions,
            "risk_index_definition": (
                "percentile (0..1) of the model's crash odds among the supplied road segments; "
                "higher means relatively riskier, not a probability"
            ),
        }

    @staticmethod
    def _reason(segment: dict[str, Any], score: float, weather: dict[str, float]) -> list[str]:
        reasons: list[str] = []
        road_type = str(segment.get("road_type") or segment.get("type") or "").lower()
        if road_type in {"expressway", "highway", "bridge", "overpass", "tunnel", "ramp"}:
            reasons.append(f"{road_type} road geometry")
        lanes = int(segment.get("lane_count") or segment.get("lanes") or 0)
        if lanes >= 4:
            reasons.append(f"{lanes} lanes")
        if (weather.get("rain", 0) > 0) or (weather.get("precipitation", 0) > 0):
            reasons.append("rain/wet weather")
        if weather.get("snowfall", 0) > 0:
            reasons.append("snow")
        reasons.append(f"relative risk rank {score:.0%} in this road network")
        return reasons

    def describe(self) -> dict[str, Any]:
        return {
            "model_path": str(self.model_path),
            "metadata_path": str(self.metadata_path),
            "metadata": self.metadata,
        }
