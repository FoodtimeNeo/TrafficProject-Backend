"""Physics and calibration primitives for the surrogate-safety risk index."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CALIBRATION_PATH = BASE_DIR / "configs" / "realtime_risk_calibration.json"


@dataclass(frozen=True, slots=True)
class RiskThresholds:
    """Thresholds of the surrogate safety measures.

    TTC and DRAC are two classic surrogate safety measures (SSMs).  A conflict
    is counted only when both are exceeded, which is deliberately conservative
    and matches the definition used in the project's traffic-safety design.
    """

    ttc_s: float = 3.0
    drac_mps2: float = 3.4
    min_closing_speed_mps: float = 0.5
    min_space_headway_m: float = 0.5
    max_space_headway_m: float = 500.0
    min_track_age_s: float = 0.2


@dataclass(frozen=True, slots=True)
class RiskWindow:
    """Sliding window used to aggregate conflicts into a risk index."""

    duration_s: float = 15.0
    step_s: float = 5.0
    risk_scale: float = 5.0
    quantile: str = "q99"
    quantile_risk: float = 0.75


@dataclass(slots=True)
class RiskConfig:
    thresholds: RiskThresholds = field(default_factory=RiskThresholds)
    window: RiskWindow = field(default_factory=RiskWindow)
    normal_max: float = 0.25
    busy_max: float = 0.5
    risk_max: float = 0.75
    version: str = "uncalibrated"
    source: dict[str, Any] = field(default_factory=dict)
    calibration: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "RiskConfig":
        """Load a calibration file, falling back to conservative thresholds."""

        file_path = Path(path) if path is not None else DEFAULT_CALIBRATION_PATH
        if not file_path.exists():
            return cls()
        data = json.loads(file_path.read_text(encoding="utf-8"))
        threshold_data = data.get("thresholds") or {}
        window_data = data.get("window") or {}
        thresholds = RiskThresholds(
            **{f.name: threshold_data[f.name] for f in fields(RiskThresholds) if f.name in threshold_data}
        )
        window = RiskWindow(
            **{f.name: window_data[f.name] for f in fields(RiskWindow) if f.name in window_data}
        )
        levels = data.get("levels") or {}
        return cls(
            thresholds=thresholds,
            window=window,
            normal_max=float(levels.get("normal", 0.25)),
            busy_max=float(levels.get("busy", 0.5)),
            risk_max=float(levels.get("risk", 0.75)),
            version=str(data.get("version", "unknown")),
            source=dict(data.get("source") or {}),
            calibration=dict(data.get("calibration") or {}),
        )


@dataclass(frozen=True, slots=True)
class ConflictMetrics:
    """Instantaneous TTC/DRAC for one follower/leader pair."""

    follower_id: int
    leader_id: int
    closing_speed_mps: float
    space_headway_m: float
    ttc_s: float
    drac_mps2: float


def surrogate_metrics(
    follower_id: int,
    leader_id: int,
    follower_speed_mps: float,
    leader_speed_mps: float,
    space_headway_m: float,
    thresholds: RiskThresholds,
) -> ConflictMetrics | None:
    """Compute physical surrogate metrics for a same-lane leader/follower pair.

    Returns ``None`` when the pair is physically invalid (non-closing, no
    measured headway, or implausible headway).  Speeds and distances are in SI
    units.  The space headway convention is the tracker's front-to-front
    spacing, which is also the NGSIM ``Space_Headway`` field.
    """

    if not math.isfinite(follower_speed_mps) or not math.isfinite(leader_speed_mps):
        return None
    if not math.isfinite(space_headway_m):
        return None
    if space_headway_m < thresholds.min_space_headway_m:
        return None
    if space_headway_m > thresholds.max_space_headway_m:
        return None
    closing = float(follower_speed_mps) - float(leader_speed_mps)
    if closing < thresholds.min_closing_speed_mps:
        return None
    ttc = space_headway_m / closing
    drac = (closing * closing) / (2.0 * space_headway_m)
    return ConflictMetrics(
        follower_id=int(follower_id),
        leader_id=int(leader_id),
        closing_speed_mps=closing,
        space_headway_m=float(space_headway_m),
        ttc_s=float(ttc),
        drac_mps2=float(drac),
    )


def is_dangerous(metrics: ConflictMetrics, thresholds: RiskThresholds) -> bool:
    return metrics.ttc_s < thresholds.ttc_s and metrics.drac_mps2 > thresholds.drac_mps2


def risk_score_from_conflicts(conflict_count: int, window: RiskWindow) -> float:
    """Map a distinct-conflict count in a window to a bounded risk index.

    The mapping is a Poisson-like saturation:

        risk = 1 - exp(-count / scale)

    ``scale`` is calibrated on NGSIM so that the q99 of the reference window
    conflict-count distribution maps to ``quantile_risk``.  No learned accident
    probability is claimed; the result is an interpretable relative conflict
    risk index in [0, 1].
    """

    if conflict_count <= 0:
        return 0.0
    scale = max(float(window.risk_scale), 1e-6)
    return float(1.0 - math.exp(-float(conflict_count) / scale))


def risk_level(score: float | None, config: RiskConfig) -> str:
    if score is None:
        return "warming_up"
    if score <= config.normal_max:
        return "normal"
    if score <= config.busy_max:
        return "busy"
    if score <= config.risk_max:
        return "risk"
    return "danger"


def load_risk_config(path: str | Path | None = None) -> RiskConfig:
    return RiskConfig.load(path)
