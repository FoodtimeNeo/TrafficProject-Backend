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
from pydantic import BaseModel

from yolobase.config import BASE_DIR, AppConfig, load_config
from yolobase.pipeline import YoloPipeline

logger = logging.getLogger(__name__)

_pipeline: Optional[YoloPipeline] = None


def get_pipeline() -> YoloPipeline:
    if _pipeline is None:
        raise RuntimeError("Pipeline not initialized")
    return _pipeline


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
        """Returns 8-field enriched detection records compatible with downstream LSTM models."""
        p = get_pipeline()
        if p.traffic_plugin is None:
            return {"stream_id": stream_id, "enriched": []}
        return {
            "stream_id": stream_id,
            "enriched": p.traffic_plugin.get_enriched_for_lstm(stream_id),
        }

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
