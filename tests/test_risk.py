"""Unit tests for the NGSIM-calibrated surrogate-safety risk engine."""

from __future__ import annotations

import math

from yolobase.plugins.base import StreamFrameResult, TrackedObject
from yolobase.risk import (
    RealtimeRiskEngine,
    RiskAssessmentPlugin,
    RiskConfig,
    RiskThresholds,
    RiskWindow,
    is_dangerous,
    risk_level,
    risk_score_from_conflicts,
    surrogate_metrics,
)


def _vehicle(track_id: int, velocity_mps: float, preceding_id: int = -1, headway_m: float = 0.0) -> TrackedObject:
    return TrackedObject(
        track_id=track_id,
        class_id=1,
        class_name="Car",
        bbox=[0.0, 0.0, 10.0, 10.0],
        confidence=0.9,
        velocity_mps=velocity_mps,
        preceding_id=preceding_id,
        space_headway_m=headway_m,
    )


def test_ttc_and_drac_are_computed_in_si_units():
    thresholds = RiskThresholds()
    metrics = surrogate_metrics(2, 1, follower_speed_mps=30.0, leader_speed_mps=20.0, space_headway_m=14.0, thresholds=thresholds)
    assert metrics is not None
    assert metrics.closing_speed_mps == 10.0
    assert metrics.ttc_s == 1.4
    assert math.isclose(metrics.drac_mps2, 100.0 / 28.0)
    assert is_dangerous(metrics, thresholds)

    safe = surrogate_metrics(2, 1, follower_speed_mps=21.0, leader_speed_mps=20.0, space_headway_m=40.0, thresholds=thresholds)
    assert safe is not None
    assert not is_dangerous(safe, thresholds)


def test_non_closing_pair_has_no_surrogate_risk():
    thresholds = RiskThresholds()
    assert surrogate_metrics(2, 1, 20.0, 20.0, 10.0, thresholds) is None
    assert surrogate_metrics(2, 1, 20.0, 30.0, 10.0, thresholds) is None
    assert surrogate_metrics(2, 1, 30.0, 20.0, 0.0, thresholds) is None


def test_risk_scale_maps_zero_to_zero_and_calibration_point_to_quantile_risk():
    window = RiskWindow(risk_scale=5.0)
    assert risk_score_from_conflicts(0, window) == 0.0
    assert math.isclose(risk_score_from_conflicts(5, window), 1.0 - math.exp(-1.0))
    cfg = RiskConfig()
    assert risk_level(None, cfg) == "warming_up"
    assert risk_level(0.1, cfg) == "normal"
    assert risk_level(0.4, cfg) == "busy"
    assert risk_level(0.6, cfg) == "risk"
    assert risk_level(0.9, cfg) == "danger"


def test_engine_counts_a_persistent_conflict_once_and_decays_after_window():
    cfg = RiskConfig(window=RiskWindow(duration_s=15.0, step_s=5.0, risk_scale=5.0))
    engine = RealtimeRiskEngine(cfg)
    snap = {}
    # Two vehicles, constant 10 m/s closing speed and 14 m headway -> TTC=1.4s, DRAC=3.57m/s^2.
    for frame in range(60):  # 6 seconds at 10 Hz
        ts = frame / 10.0
        snap = engine.update_stream(
            "cam01",
            ts,
            [_vehicle(1, 20.0), _vehicle(2, 30.0, preceding_id=1, headway_m=14.0)],
        )
    assert snap["conflict_count"] == 1
    assert snap["risk_score"] > 0.0
    assert snap["risk_level"] in {"normal", "busy", "risk", "danger"}
    assert snap["conflicts"][0]["follower_id"] == 2

    # Make the pair non-closing.  The conflict must age out of the 15 s window.
    for frame in range(160, 320):  # 16 seconds after the conflict ends
        ts = frame / 10.0
        snap = engine.update_stream(
            "cam01",
            ts,
            [_vehicle(1, 20.0), _vehicle(2, 20.0, preceding_id=1, headway_m=14.0)],
        )
    assert snap["conflict_count"] == 0
    assert snap["risk_score"] == 0.0


def test_engine_ignores_single_frame_detector_glitches_until_track_is_mature():
    cfg = RiskConfig(thresholds=RiskThresholds(min_track_age_s=0.2), window=RiskWindow(risk_scale=5.0))
    engine = RealtimeRiskEngine(cfg)
    snap = engine.update_stream(
        "cam01",
        0.0,
        [_vehicle(1, 20.0), _vehicle(2, 30.0, preceding_id=1, headway_m=14.0)],
    )
    assert snap["risk_score"] == 0.0
    assert snap["conflict_count"] == 0


def test_calibration_file_is_real_ngsim_artifact():
    cfg = RiskConfig.load()
    assert cfg.version.startswith("ngsim")
    assert cfg.window.risk_scale > 0
    assert cfg.source.get("official_url")
    assert cfg.window.quantile == "q99"
    assert cfg.thresholds.ttc_s == 3.0
    assert cfg.thresholds.drac_mps2 == 3.4


def test_pipeline_plugin_updates_stream_risk():
    plugin = RiskAssessmentPlugin(sample_interval_s=0.1)
    plugin.on_start(["cam01"])
    result = StreamFrameResult(
        slot_idx=0,
        stream_id="cam01",
        frame_id=1,
        timestamp_s=1.0,
        timestamp_ms=1000,
        objects=[_vehicle(1, 20.0), _vehicle(2, 30.0, preceding_id=1, headway_m=14.0)],
        vehicle_count=2,
        entry_count=0,
        exit_count=0,
        flow_per_min=0.0,
        avg_speed_kmh=90.0,
        max_speed_kmh=108.0,
    )
    plugin.on_batch_results([result])
    risk = plugin.get_stream_risk("cam01")
    assert risk is not None
    assert risk["calibration_version"].startswith("ngsim")
    assert risk["track_count"] == 2
