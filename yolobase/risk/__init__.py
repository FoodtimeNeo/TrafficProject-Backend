"""Real-time road-safety risk assessment.

This package intentionally replaces probability-shaped black boxes that were
never calibrated against real traffic.  The operational risk score is a
surrogate-safety conflict index: it is computed from the tracker's physical
state (speed, preceding vehicle, space headway) and from TTC/DRAC conflict
episodes, then mapped to 0..1 with a reference distribution measured on real
NGSIM trajectories.

The exported API is small enough to be reused by other ingestion/tracking
backends:

    from yolobase.risk import RealtimeRiskEngine, RiskConfig
    engine = RealtimeRiskEngine(RiskConfig.load())
    engine.update_stream(stream_id, timestamp_s, objects)
    print(engine.get_stream_risk(stream_id))
"""

from .core import (
    ConflictMetrics,
    RiskConfig,
    RiskThresholds,
    RiskWindow,
    is_dangerous,
    load_risk_config,
    risk_level,
    risk_score_from_conflicts,
    surrogate_metrics,
)
from .engine import RealtimeRiskEngine, StreamRiskState
from .plugin import RiskAssessmentPlugin
from .road import RoadRiskModel, fetch_current_weather, percentile_rank

__all__ = [
    "ConflictMetrics",
    "RealtimeRiskEngine",
    "RiskAssessmentPlugin",
    "RiskConfig",
    "RiskThresholds",
    "RiskWindow",
    "RoadRiskModel",
    "StreamRiskState",
    "fetch_current_weather",
    "is_dangerous",
    "load_risk_config",
    "percentile_rank",
    "risk_level",
    "risk_score_from_conflicts",
    "surrogate_metrics",
]
