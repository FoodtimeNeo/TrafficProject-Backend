"""Pipeline plugin exposing the real-time surrogate-safety risk engine."""

from __future__ import annotations

from typing import Any

from yolobase.plugins.base import BasePlugin, StreamFrameResult

from .core import RiskConfig
from .engine import RealtimeRiskEngine


class RiskAssessmentPlugin(BasePlugin):
    """Consume tracker outputs and maintain per-stream real-time risk.

    The previous year's LSTM was fed by unverified placeholder weights and a
    scaler whose own JSON asked to be replaced.  This plugin instead computes
    an auditable physical risk index from TTC/DRAC conflict episodes and uses
    a real NGSIM-derived calibration; it has no learned accident probability.
    """

    name = "risk_assessment"

    def __init__(self, config: RiskConfig | None = None, sample_interval_s: float = 0.1) -> None:
        self.engine = RealtimeRiskEngine(config or RiskConfig.load())
        # Risk does not need every inference frame: 10 Hz matches the NGSIM
        # calibration cadence and keeps the plugin off the hot path at 30+ FPS.
        self.sample_interval_s = max(0.0, float(sample_interval_s))
        self._last_processed: dict[str, float] = {}

    def on_start(self, stream_ids: list[str]) -> None:
        self.engine.reset(stream_ids)
        self._last_processed.clear()

    def on_batch_results(self, results: list[StreamFrameResult]) -> None:
        for result in results:
            previous = self._last_processed.get(result.stream_id)
            if (
                previous is not None
                and 0.0 <= result.timestamp_s - previous < self.sample_interval_s
            ):
                continue
            self._last_processed[result.stream_id] = result.timestamp_s
            self.engine.update_stream(result.stream_id, result.timestamp_s, result.objects)

    def get_stream_risk(self, stream_id: str) -> dict[str, Any] | None:
        return self.engine.get_stream_risk(stream_id)

    def get_all_risks(self) -> dict[str, dict[str, Any]]:
        return self.engine.get_all_risks()

    def get_reference(self) -> dict[str, Any]:
        return self.engine.get_reference()

    def get_snapshot(self) -> dict[str, Any]:
        return self.engine.get_snapshot()
