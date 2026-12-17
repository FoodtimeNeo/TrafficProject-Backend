"""FastAPI control plane, WebSocket telemetry stream, and on-demand MJPEG/JPEG preview."""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from yolobase.config import BASE_DIR, AppConfig, load_config
from yolobase.pipeline import YoloPipeline

logger = logging.getLogger(__name__)

_pipeline: Optional[YoloPipeline] = None
_road_risk_model: Any = None


def get_pipeline() -> YoloPipeline:
    if _pipeline is None:
        raise RuntimeError("Pipeline not initialized")
    return _pipeline


def get_road_risk_model() -> Any:
    global _road_risk_model
    if _road_risk_model is None:
        from yolobase.risk.road import RoadRiskModel

        _road_risk_model = RoadRiskModel()
    return _road_risk_model


class RoadSegmentInput(BaseModel):
    segment_id: str
    name: str = ""
    road_type: str = "unknown"
    lane_count: int = Field(default=2, ge=1, le=20)
    speed_limit: float = Field(default=40.0, ge=0, le=200)
    length_m: float = Field(default=200.0, gt=0)
    oneway: Optional[bool] = None
    bidirectional: Optional[bool] = None
    node_degree_max: Optional[float] = None
    node_degree_mean: Optional[float] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    rw_type: Optional[str] = None


class RoadRiskRequest(BaseModel):
    segments: list[RoadSegmentInput]
    timestamp: Optional[str] = None
    weather: Optional[dict[str, float]] = None
    fetch_weather: bool = False


class ReconfigureRequest(BaseModel):
    backend: Optional[str] = None
    precision: Optional[str] = None
    use_cuda_graph: Optional[bool] = None
    detect_stride: Optional[int] = None
    adaptive_stride: Optional[bool] = None
    idle_detect_stride: Optional[int] = None
    roi: Optional[list[float]] = None
    model_path: Optional[str] = None
    imgsz: Optional[int] = None
    batch_size: Optional[int] = None
    batch_collect_ms: Optional[float] = None
    conf_threshold: Optional[float] = None
    num_streams: Optional[int] = None
    source_fps: Optional[int] = None
    use_native: Optional[bool] = None


def create_app(config: Optional[AppConfig] = None) -> FastAPI:
    cfg = config or load_config()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        global _pipeline
        _pipeline = YoloPipeline(cfg)
        await asyncio.to_thread(_pipeline.start)
        yield
        if _pipeline is not None:
            await asyncio.to_thread(_pipeline.stop)
            _pipeline = None

    app = FastAPI(title="YoLoEx Backend Foundation", version="1.0.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.server.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    frontend_index = BASE_DIR / "frontend" / "index.html"

    @app.get("/")
    async def serve_dashboard():
        if frontend_index.exists():
            return FileResponse(str(frontend_index))
        return {"status": "ok", "message": "YoLoEx API running"}

    @app.get("/health")
    async def health():
        p = get_pipeline()
        m = p.get_metrics()
        return {"status": "ok", "running": m.running, "total_fps": m.total_fps, "per_stream_fps": m.per_stream_fps}

    @app.get("/api/v1/models")
    async def list_models():
        models_dir = BASE_DIR / "models"
        pts = sorted(str(p.relative_to(BASE_DIR)).replace("\\", "/") for p in models_dir.glob("*.pt")) if models_dir.exists() else []
        return {"models": pts}

    @app.get("/api/v1/metrics")
    async def get_metrics():
        p = get_pipeline()
        return {
            "metrics": p.get_metrics().__dict__,
            "streams": p.get_streams_summary(),
            "history": p.get_fps_history(),
        }

    @app.post("/api/v1/config")
    async def reconfigure(req: ReconfigureRequest):
        p = get_pipeline()
        updates = {k: v for k, v in req.model_dump().items() if v is not None}
        try:
            res = await asyncio.to_thread(p.reconfigure, updates)
            return {"status": "ok", "metrics": res}
        except Exception as exc:
            logger.exception("Reconfigure failed")
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/v1/streams/{stream_id}/boxes")
    async def get_stream_boxes(stream_id: str):
        p = get_pipeline()
        if p.traffic_plugin is None:
            return {"stream_id": stream_id, "boxes": []}
        data = p.traffic_plugin.get_stream_boxes(stream_id)
        if data is None:
            raise HTTPException(status_code=404, detail=f"Stream {stream_id} not found")
        return {
            **data,
            "prediction_window": p.traffic_plugin.get_prediction_window(stream_id),
        }

    @app.get("/api/v1/streams/{stream_id}/lstm_features")
    async def get_lstm_features(stream_id: str):
        """Return 8-field enriched records kept for downstream contract compatibility."""
        p = get_pipeline()
        if p.traffic_plugin is None:
            return {"stream_id": stream_id, "enriched": []}
        return {
            "stream_id": stream_id,
            "enriched": p.traffic_plugin.get_enriched_for_lstm(stream_id),
        }

    @app.get("/api/v1/streams/{stream_id}/risk")
    async def get_stream_risk(stream_id: str):
        """Real-time surrogate-safety risk index for one stream.

        The value is derived from physical TTC/DRAC conflict episodes and a
        NGSIM-calibrated saturation scale.  It is deliberately not a learned
        crash probability and never depends on placeholder LSTM weights.
        """
        p = get_pipeline()
        if p.risk_plugin is None:
            raise HTTPException(status_code=503, detail="Risk assessment plugin is not enabled")
        risk = p.risk_plugin.get_stream_risk(stream_id)
        if risk is None:
            raise HTTPException(status_code=404, detail=f"No risk data yet for stream {stream_id}")
        return risk

    @app.get("/api/v1/risks")
    async def get_all_risks():
        """Return the latest risk index for every observed stream and calibration metadata."""
        p = get_pipeline()
        if p.risk_plugin is None:
            return {"streams": {}, "reference": None}
        return p.risk_plugin.get_snapshot()

    @app.get("/api/v1/risks/reference")
    async def get_risk_reference():
        """Return thresholds, calibration provenance, and risk-level bounds."""
        p = get_pipeline()
        if p.risk_plugin is None:
            raise HTTPException(status_code=503, detail="Risk assessment plugin is not enabled")
        return p.risk_plugin.get_reference()

    @app.get("/api/v1/risk/roads/model")
    async def get_road_risk_model_info():
        """Return the real-data road crash-risk model card and feature schema."""
        try:
            return get_road_risk_model().describe()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/api/v1/risk/roads/predict")
    async def predict_road_risk(request: RoadRiskRequest):
        """Predict relative next-15-minute crash risk for a road network.

        The score is trained on real NYC crash/road/weather open data and
        returned as a within-network percentile.  It is a relative risk index,
        not a Beijing-calibrated crash probability.
        """
        try:
            model = get_road_risk_model()
            weather = dict(request.weather) if request.weather else None
            if request.fetch_weather and weather is None:
                located = next(
                    (
                        item
                        for item in request.segments
                        if item.latitude is not None and item.longitude is not None
                    ),
                    None,
                )
                if located is not None:
                    from yolobase.risk.road import fetch_current_weather

                    weather = await asyncio.to_thread(
                        fetch_current_weather,
                        float(located.latitude),
                        float(located.longitude),
                    )
            return await asyncio.to_thread(
                model.predict,
                [item.model_dump() for item in request.segments],
                request.timestamp,
                weather,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/v1/streams/{stream_id}/frame.jpg")
    async def get_frame_jpeg(
        stream_id: str,
        overlay: bool = Query(default=False),
        style: str = Query(default="3d"),
    ):
        p = get_pipeline()
        jpg = await asyncio.to_thread(p.get_preview_jpeg, stream_id, overlay=overlay, style=style)
        if jpg is None:
            raise HTTPException(status_code=404, detail=f"No frame available for {stream_id}")
        return Response(content=jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/v1/streams/{stream_id}/mjpeg")
    async def stream_mjpeg(
        stream_id: str,
        fps: int = Query(default=15, ge=1, le=30),
        overlay: bool = Query(default=False),
        style: str = Query(default="3d"),
    ):
        """On-demand MJPEG preview for a single camera (only encodes while viewer is connected)."""
        p = get_pipeline()
        interval = 1.0 / fps

        async def gen():
            while True:
                jpg = await asyncio.to_thread(p.get_preview_jpeg, stream_id, overlay=overlay, style=style)
                if jpg is not None:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Content-Length: " + str(len(jpg)).encode() + b"\r\n\r\n"
                        + jpg
                        + b"\r\n"
                    )
                await asyncio.sleep(interval)

        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.websocket("/ws/telemetry")
    async def ws_telemetry(ws: WebSocket):
        """Real-time WebSocket pushing metrics, 30-stream status, and boxes for subscribed streams."""
        await ws.accept()
        subscribed: Optional[list[str]] = None

        async def receiver():
            nonlocal subscribed
            try:
                while True:
                    msg = await ws.receive_json()
                    if isinstance(msg, dict) and "subscribe" in msg:
                        subscribed = [str(x) for x in msg["subscribe"][:9]]
            except Exception:
                pass

        recv_task = asyncio.create_task(receiver())
        try:
            while True:
                p = get_pipeline()
                active_ids = subscribed if subscribed is not None else p.stream_ids[:4]
                boxes_map: dict[str, Any] = {}
                if p.traffic_plugin is not None:
                    for cid in active_ids:
                        b = p.traffic_plugin.get_stream_boxes(cid)
                        if b is not None:
                            boxes_map[cid] = b
                payload = {
                    "metrics": p.get_metrics().__dict__,
                    "streams": p.get_streams_summary(),
                    "history": p.get_fps_history(),
                    "boxes": boxes_map,
                    "risks": (
                        {cid: p.risk_plugin.get_stream_risk(cid) for cid in active_ids}
                        if p.risk_plugin is not None
                        else {}
                    ),
                }
                await ws.send_text(json.dumps(payload))
                await asyncio.sleep(0.1)  # 10Hz telemetry + box overlay push
        except WebSocketDisconnect:
            pass
        except Exception:
            pass
        finally:
            recv_task.cancel()

    return app
