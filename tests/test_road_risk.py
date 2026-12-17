"""Tests for the real-data NYC 15-minute road crash-risk model."""

from __future__ import annotations

import math
from datetime import datetime

import pytest

from yolobase.risk import RoadRiskModel, percentile_rank
from yolobase.risk.road import WEATHER_DEFAULTS


def test_percentile_rank_handles_ties_and_single_segment():
    values = percentile_rank([1.0, 2.0, 3.0])
    assert values.tolist() == pytest.approx([1 / 6, 0.5, 5 / 6])
    tied = percentile_rank([1.0, 1.0, 2.0])
    assert tied[0] == tied[1]
    assert tied[0] < tied[2]
    assert percentile_rank([42.0]).tolist() == [0.5]


def test_road_risk_model_predicts_and_ranks_supplied_segments():
    pytest.importorskip("xgboost")
    model = RoadRiskModel()
    segments = [
        {
            "segment_id": "expressway_1",
            "name": "expressway",
            "road_type": "expressway",
            "lane_count": 3,
            "speed_limit": 80.0,
            "length_m": 400.0,
            "node_degree_max": 3.0,
            "node_degree_mean": 2.5,
        },
        {
            "segment_id": "urban_1",
            "name": "urban street",
            "road_type": "urban",
            "lane_count": 2,
            "speed_limit": 40.0,
            "length_m": 200.0,
            "node_degree_max": 4.0,
            "node_degree_mean": 3.0,
        },
        {
            "segment_id": "bridge_1",
            "name": "bridge",
            "road_type": "bridge",
            "lane_count": 2,
            "speed_limit": 50.0,
            "length_m": 180.0,
            "node_degree_max": 2.0,
            "node_degree_mean": 2.0,
        },
    ]
    result = model.predict(
        segments,
        timestamp="2024-06-15 17:30:00",
        weather={
            "temperature_2m": 22.0,
            "relative_humidity_2m": 65.0,
            "precipitation": 0.0,
            "rain": 0.0,
            "snowfall": 0.0,
            "wind_speed_10m": 10.0,
        },
    )
    predictions = result["predictions"]
    assert len(predictions) == 3
    assert result["forecast"]["language"].startswith("case-control")
    for item in predictions:
        assert 0.0 < item["risk_score"] < 1.0
        assert item["risk_level"] in {"normal", "busy", "risk", "danger"}
        assert item["horizon_minutes"] == 15
        assert 0.0 <= item["model_sample_score"] <= 1.0
        assert math.isfinite(item["prior_adjusted_probability_15min"])
    assert len({item["risk_score"] for item in predictions}) == 3


def test_feature_schema_matches_metadata_and_sandbox_mapping():
    model = RoadRiskModel()
    row = model._feature_vector(
        {
            "road_type": "tunnel",
            "lane_count": 2,
            "speed_limit": 60.0,
            "length_m": 100.0,
            "bidirectional": True,
            "node_degree_max": 2.0,
        },
        timestamp=datetime(2024, 6, 15, 8, 30),
        weather=dict(WEATHER_DEFAULTS),
    )
    assert set(model.features) <= set(row)
    assert row["rw_4"] == 1.0
    assert row["rw_1"] == 0.0
