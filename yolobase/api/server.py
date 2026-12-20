"""FastAPI control plane, auth, work-order workflow, VLM analyst lifecycle, and WebSocket telemetry."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal, Optional
from uuid import uuid4

from fastapi import (
    Depends,
    FastAPI,
    File,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from yolobase.config import BASE_DIR, AppConfig, load_config
from yolobase.db import (
    DEFAULT_PASSWORD,
    MAX_ORDER_IMAGES,
    Database,
    DuplicateUserError,
    InvalidTransitionError,
    LastAdminError,
    PermissionDeniedError,
    UserNotFoundError,
    WorkOrderNotFoundError,
)
from yolobase.pipeline import YoloPipeline
from yolobase.vlm import VlmIncidentAnalyst

logger = logging.getLogger(__name__)

SESSION_COOKIE_NAME = "traffic_session"
_ALLOWED_IMAGE_TYPES: dict[str, str] = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "image/gif": ".gif",
}
_MAX_IMAGE_SIZE = 10 * 1024 * 1024

_pipeline: Optional[YoloPipeline] = None
_road_risk_model: Any = None
_db: Optional[Database] = None


def get_pipeline() -> YoloPipeline:
    if _pipeline is None:
        raise RuntimeError("Pipeline not initialized")
    return _pipeline


def get_db(request: Request) -> Database:
    db: Optional[Database] = getattr(request.app.state, "db", None) or _db
    if db is None:
        raise RuntimeError("Database not initialized")
    return db


def get_order_img_dir(request: Request) -> Path:
    img_dir: Path = request.app.state.order_img_dir
    img_dir.mkdir(parents=True, exist_ok=True)
    return img_dir


def _extract_token(headers: Any, cookies: Any) -> Optional[str]:
    auth_header = headers.get("authorization") if headers is not None else None
    if auth_header:
        parts = auth_header.strip().split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
            return parts[1].strip()
    if cookies is not None:
        cookie_tok = cookies.get(SESSION_COOKIE_NAME)
        if cookie_tok and str(cookie_tok).strip():
            return str(cookie_tok).strip()
    return None


def require_user(request: Request) -> dict[str, Any]:
    db = get_db(request)
    token = _extract_token(request.headers, request.cookies)
    if not token:
        raise HTTPException(status_code=401, detail="未登录或会话已过期")
    user = db.get_session_user(token)
    if user is None:
        raise HTTPException(status_code=401, detail="未登录或会话已过期")
    return user


def require_admin(user: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="权限不足，仅管理员（admin）可执行此操作")
    return user


def require_mobile_user(user: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:
    if user["role"] != "user":
        raise HTTPException(status_code=403, detail="仅工作人员（user）账号可使用移动端处理接口")
    return user


def get_road_risk_model() -> Any:
    global _road_risk_model
    if _road_risk_model is None:
        from yolobase.risk.road import RoadRiskModel

        _road_risk_model = RoadRiskModel()
    return _road_risk_model


async def _save_uploaded_images(
    files: list[UploadFile],
    dest_dir: Path,
    *,
    prefix: str,
    max_count: int = MAX_ORDER_IMAGES,
) -> list[str]:
    if not files:
        raise HTTPException(status_code=400, detail="请至少选择一张图片")
    if len(files) > max_count:
        raise HTTPException(status_code=400, detail=f"单次最多上传 {max_count} 张图片")

    saved_paths: list[Path] = []
    urls: list[str] = []
    try:
        for upload in files:
            ext = _ALLOWED_IMAGE_TYPES.get((upload.content_type or "").lower())
            if ext is None:
                raise HTTPException(status_code=415, detail="仅支持 JPG、PNG、WebP 或 GIF 图片")
            filename = f"{prefix}-{uuid4().hex}{ext}"
            destination = dest_dir / filename
            size = 0
            try:
                with destination.open("wb") as out:
                    while chunk := await upload.read(1024 * 1024):
                        size += len(chunk)
                        if size > _MAX_IMAGE_SIZE:
                            raise HTTPException(status_code=413, detail="单张图片不能超过 10 MB")
                        out.write(chunk)
                if size == 0:
                    raise HTTPException(status_code=400, detail="上传的图片为空")
                saved_paths.append(destination)
                urls.append(f"/api/v1/order-images/{filename}")
            except Exception:
                destination.unlink(missing_ok=True)
                raise
            finally:
                await upload.close()
        return urls
    except Exception:
        for p in saved_paths:
            p.unlink(missing_ok=True)
        raise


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


class LoginRequest(BaseModel):
    account: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=128)


class CreateUserRequest(BaseModel):
    account: str = Field(..., min_length=1, max_length=64)
    name: str = Field(..., min_length=1, max_length=64)
    role: Literal["admin", "user"] = "user"
    password: str = Field(default=DEFAULT_PASSWORD, min_length=4, max_length=128)


class UpdateUserRequest(BaseModel):
    account: Optional[str] = None
    name: Optional[str] = Field(default=None, min_length=1, max_length=64)
    role: Optional[Literal["admin", "user"]] = None
    password: Optional[str] = Field(default=None, min_length=4, max_length=128)


class CreateWorkOrderRequest(BaseModel):
    type: str = Field(default="manual", min_length=1, max_length=64)
    level: Literal["low", "medium", "high"] = "medium"
    title: str = Field(..., min_length=1, max_length=120)
    description: str = Field(default="", max_length=2000)
    camera_id: Optional[str] = Field(default=None, max_length=64)
    road_id: Optional[str] = Field(default=None, max_length=64)
    scene_images: list[str] = Field(default_factory=list, max_length=MAX_ORDER_IMAGES)
    assignee_user_id: Optional[int] = None


class DispatchWorkOrderRequest(BaseModel):
    assignee_user_id: int
    note: str = Field(default="", max_length=500)


class WorkOrderNoteRequest(BaseModel):
    note: str = Field(default="", max_length=500)


class RejectWorkOrderRequest(BaseModel):
    note: str = Field(default="", max_length=500)
    assignee_user_id: Optional[int] = None


class MobileCompleteRequest(BaseModel):
    process_message: str = Field(..., min_length=1, max_length=2000)
    process_images: list[str] = Field(default_factory=list, max_length=MAX_ORDER_IMAGES)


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
    env_db_path = os.environ.get("YOLOEX_DB_PATH", "").strip()
    db_path = env_db_path or str(cfg.resolve_path(cfg.database.path))
    env_img_dir = os.environ.get("YOLOEX_ORDER_IMG_DIR", "").strip()
    order_img_dir = Path(env_img_dir) if env_img_dir else cfg.resolve_path(cfg.database.order_img_dir)

    road_network_cache: dict[str, Any] = {"mtime": None, "data": None}

    def _load_static_road_network() -> Optional[dict[str, Any]]:
        raw_path = (cfg.analytics.road_network_file or "").strip()
        if not raw_path:
            return None
        net_path = cfg.resolve_path(raw_path)
        if not net_path.is_file():
            return None
        mtime = net_path.stat().st_mtime
        if road_network_cache["mtime"] != mtime or road_network_cache["data"] is None:
            data = json.loads(net_path.read_text(encoding="utf-8"))
            if isinstance(data.get("cameras"), list):
                data = {
                    **data,
                    "cameras": [
                        {k: v for k, v in cam.items() if k not in ("rtsp_url", "webrtc_url")}
                        for cam in data["cameras"]
                        if isinstance(cam, dict)
                    ],
                }
            road_network_cache["mtime"] = mtime
            road_network_cache["data"] = data
        return road_network_cache["data"]

    def _resolve_camera_meta(stream_id: str) -> tuple[str, Optional[str], str]:
        net = _load_static_road_network()
        if not net:
            return stream_id, None, ""
        norm = stream_id.strip().lower().replace("-", "")
        cam = next(
            (
                c
                for c in (net.get("cameras") or ())
                if str(c.get("id", "")).strip().lower().replace("-", "") == norm
            ),
            None,
        )
        if not cam:
            return stream_id, None, ""
        road_id = cam.get("primary_road")
        road = next(
            (r for r in (net.get("roads") or ()) if str(r.get("id", "")) == str(road_id or "")),
            None,
        )
        return str(cam.get("name") or stream_id), road_id, str(road.get("name") or "") if road else ""

    @asynccontextmanager
    async def lifespan(app_inst: FastAPI):
        global _pipeline, _db
        db = Database(db_path)
        order_img_dir.mkdir(parents=True, exist_ok=True)
        _db = db
        app_inst.state.db = db
        app_inst.state.order_img_dir = order_img_dir

        _pipeline = YoloPipeline(cfg)
        analyst = VlmIncidentAnalyst(
            cfg.vlm,
            db,
            order_img_dir,
            stream_ids_getter=lambda: _pipeline.stream_ids if _pipeline is not None else [],
            raw_frame_getter=lambda sid: _pipeline.get_raw_frame(sid) if _pipeline is not None else (None, -1, 0.0),
            camera_meta_getter=_resolve_camera_meta,
        )
        app_inst.state.vlm_analyst = analyst
        try:
            await asyncio.to_thread(_pipeline.start)
            await analyst.start()
            yield
        finally:
            await analyst.stop()
            app_inst.state.vlm_analyst = None
            if _pipeline is not None:
                await asyncio.to_thread(_pipeline.stop)
                _pipeline = None
            db.close()
            app_inst.state.db = None
            if _db is db:
                _db = None

    app = FastAPI(title="YoLoEx Backend Foundation", version="2.0.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.server.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Frame-Id", "X-Frame-Timestamp-Ms"],
    )

    # -------------------- Public Health --------------------

    @app.get("/")
    async def root():
        return {"status": "ok", "service": "YoLoEx"}

    @app.get("/health")
    async def health():
        p = get_pipeline()
        m = p.get_metrics()
        return {"status": "ok", "running": m.running, "total_fps": m.total_fps, "per_stream_fps": m.per_stream_fps}

    # -------------------- Web Admin Auth & Users --------------------

    @app.post("/api/v1/auth/login")
    async def login(req: LoginRequest, request: Request):
        db = get_db(request)
        user = db.authenticate(req.account, req.password)
        if user is None:
            raise HTTPException(status_code=401, detail="账号或密码错误")
        if user["role"] != "admin":
            raise HTTPException(status_code=403, detail="权限不足，仅管理员（admin）可登录进入系统")
        ttl = int(cfg.database.session_ttl_seconds)
        token, expires_at = db.create_session(user["id"], ttl_seconds=ttl)
        resp = JSONResponse({"token": token, "expires_at": expires_at, "user": user})
        resp.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=token,
            max_age=ttl,
            httponly=True,
            samesite="lax",
            secure=False,
            path="/",
        )
        return resp

    @app.post("/api/v1/auth/logout")
    async def logout(request: Request):
        db = get_db(request)
        token = _extract_token(request.headers, request.cookies)
        if token:
            db.delete_session(token)
        resp = JSONResponse({"status": "ok"})
        resp.delete_cookie(key=SESSION_COOKIE_NAME, path="/", samesite="lax")
        return resp

    @app.get("/api/v1/auth/me")
    async def auth_me(current_user: dict[str, Any] = Depends(require_admin)):
        return current_user

    @app.get("/api/v1/users")
    async def list_users(request: Request, _admin: dict[str, Any] = Depends(require_admin)):
        return {"users": get_db(request).list_users()}

    @app.get("/api/v1/staff")
    async def list_staff(request: Request, _admin: dict[str, Any] = Depends(require_admin)):
        return {"staff": get_db(request).list_staff()}

    @app.post("/api/v1/users", status_code=201)
    async def create_user(req: CreateUserRequest, request: Request, _admin: dict[str, Any] = Depends(require_admin)):
        try:
            return get_db(request).create_user(req.account, req.name, req.role, req.password)
        except DuplicateUserError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.patch("/api/v1/users/{user_id}")
    async def update_user(
        user_id: int,
        req: UpdateUserRequest,
        request: Request,
        _admin: dict[str, Any] = Depends(require_admin),
    ):
        if req.account is not None:
            raise HTTPException(status_code=400, detail="账号（account）创建后不可修改")
        try:
            return get_db(request).update_user(user_id, name=req.name, role=req.role, password=req.password)
        except UserNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (LastAdminError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/v1/users/{user_id}")
    async def delete_user(
        user_id: int,
        request: Request,
        current_admin: dict[str, Any] = Depends(require_admin),
    ):
        if int(current_admin["id"]) == int(user_id):
            raise HTTPException(status_code=400, detail="不能删除当前登录账号")
        try:
            get_db(request).delete_user(user_id)
            return {"status": "deleted", "id": user_id}
        except UserNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except LastAdminError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # -------------------- Mobile Staff Auth & Work Orders --------------------

    @app.post("/api/v1/mobile/login")
    async def mobile_login(req: LoginRequest, request: Request):
        db = get_db(request)
        user = db.authenticate(req.account, req.password)
        if user is None:
            raise HTTPException(status_code=401, detail="账号或密码错误")
        if user["role"] != "user":
            raise HTTPException(status_code=403, detail="仅工作人员（user）账号可登录移动端")
        ttl = int(cfg.database.session_ttl_seconds)
        token, expires_at = db.create_session(user["id"], ttl_seconds=ttl)
        return {"token": token, "expires_at": expires_at, "user": user}

    @app.post("/api/v1/mobile/logout")
    async def mobile_logout(request: Request):
        db = get_db(request)
        token = _extract_token(request.headers, request.cookies)
        if token:
            db.delete_session(token)
        return {"status": "ok"}

    @app.get("/api/v1/mobile/me")
    async def mobile_me(user: dict[str, Any] = Depends(require_mobile_user)):
        return user

    @app.get("/api/v1/mobile/work-orders")
    async def mobile_list_work_orders(
        request: Request,
        status: Optional[str] = Query(default=None),
        limit: int = Query(default=200, ge=1, le=500),
        user: dict[str, Any] = Depends(require_mobile_user),
    ):
        db = get_db(request)
        items = db.list_work_orders(status=status, assignee_user_id=user["id"], limit=limit)
        return {"items": items, "total": len(items), "rev": db.work_orders_rev}

    @app.get("/api/v1/mobile/work-orders/{work_order_id}")
    async def mobile_get_work_order(
        work_order_id: str,
        request: Request,
        user: dict[str, Any] = Depends(require_mobile_user),
    ):
        wo = get_db(request).get_work_order(work_order_id)
        if wo is None:
            raise HTTPException(status_code=404, detail="工单不存在")
        if wo["assignee_user_id"] != user["id"]:
            raise HTTPException(status_code=403, detail="无权查看未分配给本人的工单")
        return wo

    @app.post("/api/v1/mobile/uploads/images")
    async def mobile_upload_images(
        request: Request,
        files: list[UploadFile] = File(...),
        user: dict[str, Any] = Depends(require_mobile_user),
    ):
        urls = await _save_uploaded_images(
            files,
            get_order_img_dir(request),
            prefix=f"mobile-u{int(user['id'])}",
            max_count=MAX_ORDER_IMAGES,
        )
        return {"urls": urls}

    @app.post("/api/v1/mobile/work-orders/{work_order_id}/complete")
    async def mobile_complete_work_order(
        work_order_id: str,
        req: MobileCompleteRequest,
        request: Request,
        user: dict[str, Any] = Depends(require_mobile_user),
    ):
        try:
            return get_db(request).submit_mobile_completion(
                work_order_id,
                user=user,
                process_message=req.process_message,
                process_images=req.process_images,
            )
        except WorkOrderNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PermissionDeniedError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except (InvalidTransitionError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # -------------------- Protected Order Images --------------------

    @app.get("/api/v1/order-images/{filename}")
    async def get_order_image(
        filename: str,
        request: Request,
        user: dict[str, Any] = Depends(require_user),
    ):
        if not filename or Path(filename).name != filename or "/" in filename or "\\" in filename or ".." in filename:
            raise HTTPException(status_code=400, detail="无效的文件名")
        img_dir = get_order_img_dir(request).resolve()
        target = (img_dir / filename).resolve()
        if target.parent != img_dir or not target.is_file():
            raise HTTPException(status_code=404, detail="图片不存在")
        db = get_db(request)
        is_own_upload = filename.startswith(f"mobile-u{int(user['id'])}-")
        if user["role"] != "admin" and not is_own_upload and not db.can_user_view_order_image(user, filename):
            raise HTTPException(status_code=403, detail="无权访问该工单图片")
        return FileResponse(str(target), headers={"Cache-Control": "private, max-age=300"})

    # -------------------- Web Admin Work Orders & VLM --------------------

    @app.get("/api/v1/vlm/status")
    async def get_vlm_status(request: Request, _admin: dict[str, Any] = Depends(require_admin)):
        analyst: Optional[VlmIncidentAnalyst] = getattr(request.app.state, "vlm_analyst", None)
        if analyst is None:
            return {"enabled": False, "configured": False, "running": False}
        return analyst.get_status()

    @app.post("/api/v1/uploads/images")
    async def admin_upload_images(
        request: Request,
        files: list[UploadFile] = File(...),
        admin: dict[str, Any] = Depends(require_admin),
    ):
        urls = await _save_uploaded_images(
            files,
            get_order_img_dir(request),
            prefix=f"admin-u{int(admin['id'])}",
            max_count=MAX_ORDER_IMAGES,
        )
        return {"urls": urls}

    @app.get("/api/v1/work-orders/stats")
    async def get_work_order_stats(request: Request, _admin: dict[str, Any] = Depends(require_admin)):
        return get_db(request).get_work_order_stats()

    @app.get("/api/v1/work-orders")
    async def list_work_orders(
        request: Request,
        status: Optional[str] = Query(default=None),
        level: Optional[str] = Query(default=None),
        type: Optional[str] = Query(default=None),
        source: Optional[str] = Query(default=None),
        q: Optional[str] = Query(default=None),
        limit: int = Query(default=500, ge=1, le=2000),
        _admin: dict[str, Any] = Depends(require_admin),
    ):
        db = get_db(request)
        items = db.list_work_orders(
            status=status,
            level=level,
            incident_type=type,
            source=source,
            q=q,
            limit=limit,
        )
        return {"items": items, "total": len(items), "rev": db.work_orders_rev}

    @app.get("/api/v1/work-orders/{work_order_id}")
    async def get_work_order_detail(
        work_order_id: str,
        request: Request,
        _admin: dict[str, Any] = Depends(require_admin),
    ):
        wo = get_db(request).get_work_order(work_order_id)
        if wo is None:
            raise HTTPException(status_code=404, detail="工单不存在")
        return wo

    @app.post("/api/v1/work-orders", status_code=201)
    async def create_work_order(
        req: CreateWorkOrderRequest,
        request: Request,
        admin: dict[str, Any] = Depends(require_admin),
    ):
        camera_name, resolved_road_id, road_name = (
            _resolve_camera_meta(req.camera_id) if req.camera_id else ("", None, "")
        )
        road_id = req.road_id or resolved_road_id
        if road_id and not road_name:
            net = _load_static_road_network()
            if net:
                rd = next((r for r in (net.get("roads") or ()) if str(r.get("id", "")) == str(road_id)), None)
                if rd:
                    road_name = str(rd.get("name") or "")
        try:
            return get_db(request).create_work_order(
                incident_type=req.type,
                level=req.level,
                title=req.title,
                description=req.description,
                source="manual",
                camera_id=req.camera_id,
                camera_name=camera_name,
                road_id=road_id,
                road_name=road_name,
                scene_images=req.scene_images,
                assignee_user_id=req.assignee_user_id,
                actor=admin,
            )
        except UserNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/work-orders/{work_order_id}/dispatch")
    async def dispatch_work_order(
        work_order_id: str,
        req: DispatchWorkOrderRequest,
        request: Request,
        admin: dict[str, Any] = Depends(require_admin),
    ):
        try:
            return get_db(request).dispatch_work_order(
                work_order_id, req.assignee_user_id, actor=admin, note=req.note
            )
        except (WorkOrderNotFoundError, UserNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (InvalidTransitionError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/work-orders/{work_order_id}/archive")
    async def archive_work_order(
        work_order_id: str,
        request: Request,
        req: Optional[WorkOrderNoteRequest] = None,
        admin: dict[str, Any] = Depends(require_admin),
    ):
        try:
            return get_db(request).archive_work_order(
                work_order_id, actor=admin, note=(req.note if req else "")
            )
        except WorkOrderNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except InvalidTransitionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/work-orders/{work_order_id}/reject")
    async def reject_work_order(
        work_order_id: str,
        req: RejectWorkOrderRequest,
        request: Request,
        admin: dict[str, Any] = Depends(require_admin),
    ):
        try:
            return get_db(request).reject_work_order(
                work_order_id,
                actor=admin,
                note=req.note,
                assignee_user_id=req.assignee_user_id,
            )
        except (WorkOrderNotFoundError, UserNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (InvalidTransitionError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/work-orders/{work_order_id}/ignore")
    async def ignore_work_order(
        work_order_id: str,
        request: Request,
        req: Optional[WorkOrderNoteRequest] = None,
        admin: dict[str, Any] = Depends(require_admin),
    ):
        try:
            return get_db(request).ignore_work_order(
                work_order_id, actor=admin, note=(req.note if req else "")
            )
        except WorkOrderNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except InvalidTransitionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/work-orders/{work_order_id}/restore")
    async def restore_work_order(
        work_order_id: str,
        request: Request,
        req: Optional[WorkOrderNoteRequest] = None,
        admin: dict[str, Any] = Depends(require_admin),
    ):
        try:
            return get_db(request).restore_work_order(
                work_order_id, actor=admin, note=(req.note if req else "")
            )
        except WorkOrderNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except InvalidTransitionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/work-orders/{work_order_id}/note")
    async def add_work_order_note(
        work_order_id: str,
        req: WorkOrderNoteRequest,
        request: Request,
        admin: dict[str, Any] = Depends(require_admin),
    ):
        try:
            return get_db(request).add_work_order_note(work_order_id, actor=admin, note=req.note)
        except WorkOrderNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (InvalidTransitionError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # -------------------- Perception, Road Network & Risk --------------------

    @app.get("/api/v1/road-network")
    async def get_road_network(_admin: dict[str, Any] = Depends(require_admin)):
        """Serve pre-saved static GIS road network & camera layout metadata (no upstream stream URLs)."""
        raw_path = (cfg.analytics.road_network_file or "").strip()
        if not raw_path:
            raise HTTPException(status_code=404, detail="Static road network is not configured")
        data = _load_static_road_network()
        if data is None:
            raise HTTPException(status_code=404, detail=f"Road network file not found: {raw_path}")
        return JSONResponse(data, headers={"Cache-Control": "public, max-age=60"})

    @app.get("/api/v1/vehicles")
    async def get_vehicles(_admin: dict[str, Any] = Depends(require_admin)):
        """Return latest pure-vision BEV-projected tracked vehicles across all calibrated streams."""
        p = get_pipeline()
        if p.traffic_plugin is None:
            return {"vehicles": []}
        vehicles = p.traffic_plugin.get_all_vehicles()
        if p.risk_plugin is not None and vehicles:
            conflict_ids: set[tuple[str, int]] = set()
            snap = p.risk_plugin.get_snapshot()
            for sid, rk in (snap.get("streams") or {}).items():
                if not rk or rk.get("stale"):
                    continue
                for cf in rk.get("conflicts") or ():
                    if "follower_id" in cf:
                        conflict_ids.add((sid, int(cf["follower_id"])))
                    if "leader_id" in cf:
                        conflict_ids.add((sid, int(cf["leader_id"])))
            if conflict_ids:
                for v in vehicles:
                    if (v["stream_id"], v["id"]) in conflict_ids:
                        v["anomaly"] = True
        return {"vehicles": vehicles}

    @app.get("/api/v1/models")
    async def list_models(_admin: dict[str, Any] = Depends(require_admin)):
        models_dir = BASE_DIR / "models"
        pts = sorted(str(p.relative_to(BASE_DIR)).replace("\\", "/") for p in models_dir.glob("*.pt")) if models_dir.exists() else []
        return {"models": pts}

    @app.get("/api/v1/metrics")
    async def get_metrics(_admin: dict[str, Any] = Depends(require_admin)):
        p = get_pipeline()
        return {
            "metrics": p.get_metrics().__dict__,
            "streams": p.get_streams_summary(),
            "history": p.get_fps_history(),
        }

    @app.post("/api/v1/config")
    async def reconfigure(req: ReconfigureRequest, _admin: dict[str, Any] = Depends(require_admin)):
        p = get_pipeline()
        updates = {k: v for k, v in req.model_dump().items() if v is not None}
        try:
            res = await asyncio.to_thread(p.reconfigure, updates)
            return {"status": "ok", "metrics": res}
        except Exception as exc:
            logger.exception("Reconfigure failed")
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/v1/streams/{stream_id}/boxes")
    async def get_stream_boxes(stream_id: str, _admin: dict[str, Any] = Depends(require_admin)):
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
    async def get_lstm_features(stream_id: str, _admin: dict[str, Any] = Depends(require_admin)):
        """Return 8-field enriched records kept for downstream contract compatibility."""
        p = get_pipeline()
        if p.traffic_plugin is None:
            return {"stream_id": stream_id, "enriched": []}
        return {
            "stream_id": stream_id,
            "enriched": p.traffic_plugin.get_enriched_for_lstm(stream_id),
        }

    @app.get("/api/v1/streams/{stream_id}/risk")
    async def get_stream_risk(stream_id: str, _admin: dict[str, Any] = Depends(require_admin)):
        p = get_pipeline()
        if p.risk_plugin is None:
            raise HTTPException(status_code=503, detail="Risk assessment plugin is not enabled")
        risk = p.risk_plugin.get_stream_risk(stream_id)
        if risk is None:
            raise HTTPException(status_code=404, detail=f"No risk data yet for stream {stream_id}")
        return risk

    @app.get("/api/v1/risks")
    async def get_all_risks(_admin: dict[str, Any] = Depends(require_admin)):
        p = get_pipeline()
        if p.risk_plugin is None:
            return {"streams": {}, "reference": None}
        return p.risk_plugin.get_snapshot()

    @app.get("/api/v1/risks/reference")
    async def get_risk_reference(_admin: dict[str, Any] = Depends(require_admin)):
        p = get_pipeline()
        if p.risk_plugin is None:
            raise HTTPException(status_code=503, detail="Risk assessment plugin is not enabled")
        return p.risk_plugin.get_reference()

    @app.get("/api/v1/risk/roads/model")
    async def get_road_risk_model_info(_admin: dict[str, Any] = Depends(require_admin)):
        try:
            return get_road_risk_model().describe()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/api/v1/risk/roads/predict")
    async def predict_road_risk(request: RoadRiskRequest, _admin: dict[str, Any] = Depends(require_admin)):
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
        _admin: dict[str, Any] = Depends(require_admin),
    ):
        p = get_pipeline()
        res = await asyncio.to_thread(p.get_preview_jpeg_with_meta, stream_id, overlay=overlay, style=style)
        if res is None:
            raise HTTPException(status_code=404, detail=f"No frame available for {stream_id}")
        jpg, frame_id, frame_ts_ms = res
        return Response(
            content=jpg,
            media_type="image/jpeg",
            headers={
                "Cache-Control": "no-store",
                "X-Frame-Id": str(frame_id),
                "X-Frame-Timestamp-Ms": f"{frame_ts_ms:.3f}",
            },
        )

    @app.get("/api/v1/streams/{stream_id}/mjpeg")
    async def stream_mjpeg(
        stream_id: str,
        request: Request,
        fps: int = Query(default=15, ge=1, le=30),
        overlay: bool = Query(default=False),
        style: str = Query(default="3d"),
        _admin: dict[str, Any] = Depends(require_admin),
    ):
        p = get_pipeline()
        if stream_id not in p.stream_ids:
            raise HTTPException(status_code=404, detail=f"Stream {stream_id} not found")
        interval = 1.0 / fps

        async def gen():
            loop = asyncio.get_running_loop()
            while True:
                if await request.is_disconnected():
                    break
                started = loop.time()
                jpg = await asyncio.to_thread(p.get_preview_jpeg, stream_id, overlay=overlay, style=style)
                if jpg is not None:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Content-Length: " + str(len(jpg)).encode() + b"\r\n\r\n"
                        + jpg
                        + b"\r\n"
                    )
                await asyncio.sleep(max(0.0, interval - (loop.time() - started)))

        return StreamingResponse(
            gen(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate", "X-Accel-Buffering": "no"},
        )

    @app.websocket("/ws/telemetry")
    async def ws_telemetry(ws: WebSocket):
        db: Optional[Database] = getattr(ws.app.state, "db", None) or _db
        token = _extract_token(ws.headers, ws.cookies)
        user = db.get_session_user(token) if (db is not None and token) else None
        if user is None:
            await ws.close(code=4401, reason="Unauthorized")
            return
        if user["role"] != "admin":
            await ws.close(code=4403, reason="Forbidden")
            return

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
                risks_map: dict[str, Any] = {}
                if p.risk_plugin is not None:
                    for cid in active_ids:
                        rk = p.risk_plugin.get_stream_risk(cid)
                        if rk is not None:
                            risks_map[cid] = rk
                payload = {
                    "metrics": p.get_metrics().__dict__,
                    "streams": p.get_streams_summary(),
                    "history": p.get_fps_history(),
                    "boxes": boxes_map,
                    "risks": risks_map,
                    "work_orders_rev": db.work_orders_rev if db is not None else None,
                }
                await ws.send_text(json.dumps(payload))
                await asyncio.sleep(0.1)
        except WebSocketDisconnect:
            pass
        except Exception:
            pass
        finally:
            recv_task.cancel()

    return app
