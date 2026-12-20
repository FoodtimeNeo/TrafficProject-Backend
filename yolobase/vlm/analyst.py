"""Pure multi-frame multimodal VLM incident detection & automatic work-order creation."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import math
import os
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional
from uuid import uuid4

import cv2
import httpx
import numpy as np

from yolobase.config import VlmConfig
from yolobase.db import INCIDENT_LEVEL_MAP, INCIDENT_TYPE_TO_CODE, Database

logger = logging.getLogger(__name__)

_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


@dataclass(slots=True)
class VlmDetectionResult:
    camera_id: str
    incident_detected: bool
    incident_type: str
    description: str
    confidence: float


def _strip_code_fence(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1]).strip()
        elif len(lines) >= 2:
            text = "\n".join(lines[1:]).strip()
    return text


def parse_detection_response(
    camera_id: str,
    raw_response: str,
    *,
    min_confidence: float = 0.85,
) -> VlmDetectionResult:
    """Strictly parse Phase-1 VLM JSON; downgrade invalid or low-confidence results to normal."""
    default = VlmDetectionResult(
        camera_id=camera_id,
        incident_detected=False,
        incident_type="正常",
        description="模型返回解析失败",
        confidence=0.0,
    )
    try:
        data = json.loads(_strip_code_fence(raw_response))
    except (json.JSONDecodeError, TypeError):
        logger.warning("VLM detection JSON parse failed for %s: %s", camera_id, raw_response[:200])
        return default
    if not isinstance(data, dict):
        return default

    raw_det = data.get("incident_detected", False)
    if isinstance(raw_det, bool):
        incident_detected = raw_det
    elif isinstance(raw_det, str):
        norm = raw_det.strip().lower()
        incident_detected = norm == "true" if norm in {"true", "false"} else False
    else:
        incident_detected = False

    raw_conf = data.get("confidence", 0.0)
    try:
        if isinstance(raw_conf, bool):
            raise ValueError
        confidence = float(raw_conf)
    except (TypeError, ValueError):
        confidence = 0.0
    if not math.isfinite(confidence) or not (0.0 <= confidence <= 1.0):
        confidence = 0.0

    if incident_detected and confidence < min_confidence:
        incident_detected = False

    incident_type = str(data.get("incident_type", "正常")).strip()
    if incident_detected and (not incident_type or incident_type == "正常"):
        incident_type = "其他事故"
    elif not incident_detected:
        incident_type = "正常"

    return VlmDetectionResult(
        camera_id=camera_id,
        incident_detected=incident_detected,
        incident_type=incident_type,
        description=str(data.get("description", "")).strip(),
        confidence=confidence,
    )


def parse_verification_response(camera_id: str, raw_response: str) -> tuple[bool, str, str]:
    """Strictly parse Phase-2 verification JSON -> (confirmed, reason, evidence_location)."""
    try:
        data = json.loads(_strip_code_fence(raw_response))
    except (json.JSONDecodeError, TypeError):
        logger.warning("VLM verification JSON parse failed for %s: %s", camera_id, raw_response[:200])
        return False, "校验结果JSON解析失败", ""
    if not isinstance(data, dict):
        return False, "校验结果格式无效", ""

    raw_confirmed = data.get("confirmed", False)
    if isinstance(raw_confirmed, bool):
        confirmed = raw_confirmed
    elif isinstance(raw_confirmed, str):
        confirmed = raw_confirmed.strip().lower() == "true"
    else:
        confirmed = False

    reason = str(data.get("reason", "")).strip() or "校验模型未提供裁定理由"
    evidence_location = str(data.get("evidence_location", "")).strip() if confirmed else ""
    return confirmed, reason, evidence_location


def _chat_completions_url(base_url: str) -> str:
    trimmed = base_url.strip().rstrip("/")
    if trimmed.endswith("/chat/completions"):
        return trimmed
    return f"{trimmed}/chat/completions"


class VlmIncidentAnalyst:
    """Periodic pure-image multimodal incident detector producing `unassigned` work orders."""

    def __init__(
        self,
        config: VlmConfig,
        db: Database,
        order_img_dir: Path,
        *,
        stream_ids_getter: Callable[[], list[str]],
        raw_frame_getter: Callable[[str], tuple[Optional[np.ndarray], int, float]],
        camera_meta_getter: Optional[Callable[[str], tuple[str, Optional[str], str]]] = None,
    ) -> None:
        self.config = config
        self.db = db
        self.order_img_dir = Path(order_img_dir)
        self.order_img_dir.mkdir(parents=True, exist_ok=True)
        self._stream_ids_getter = stream_ids_getter
        self._raw_frame_getter = raw_frame_getter
        self._camera_meta_getter = camera_meta_getter

        self._api_key = (os.environ.get("YOLOEX_VLM_API_KEY", "").strip() or config.api_key.strip())
        self._prompt = (_PROMPTS_DIR / "traffic_incident_detection.md").read_text(encoding="utf-8")
        self._verify_prompt = (_PROMPTS_DIR / "traffic_incident_verification.md").read_text(encoding="utf-8")

        self._client: Optional[httpx.AsyncClient] = None
        self._task: Optional[asyncio.Task[None]] = None
        self._camera_tasks: dict[str, asyncio.Task[None]] = {}
        self._next_analysis: dict[str, float] = {}
        self._frame_buffers: dict[str, list[str]] = {}
        self._last_frame_ids: dict[str, int] = {}
        self._active_incidents: dict[str, set[str]] = {}
        self._normal_streak: dict[str, int] = {}
        self._semaphore: Optional[asyncio.Semaphore] = None

        self._running = False
        self._last_error = ""
        self._analyses_completed = 0
        self._incidents_detected = 0
        self._incidents_verified = 0
        self._work_orders_created = 0

    @property
    def is_configured(self) -> bool:
        return bool(self.config.enabled and self.config.url.strip() and self._api_key and self.config.model_name.strip())

    def get_status(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.config.enabled),
            "configured": self.is_configured,
            "running": self._running,
            "url": self.config.url,
            "model_name": self.config.model_name,
            "api_key_set": bool(self._api_key),
            "interval_s": float(self.config.interval_s),
            "max_concurrency": int(self.config.max_concurrency),
            "frame_buffer_size": int(self.config.frame_buffer_size),
            "min_confidence": float(self.config.min_confidence),
            "verify_enabled": bool(self.config.verify_enabled),
            "consecutive_normal_threshold": int(self.config.consecutive_normal_threshold),
            "active_cameras": len(self._next_analysis),
            "analyses_completed": self._analyses_completed,
            "incidents_detected": self._incidents_detected,
            "incidents_verified": self._incidents_verified,
            "work_orders_created": self._work_orders_created,
            "last_error": self._last_error,
        }

    async def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        if not self.config.enabled:
            logger.info("VLM incident analyst disabled (vlm.enabled=false)")
            return
        if not self.is_configured:
            logger.warning(
                "VLM incident analyst enabled but incomplete config (require vlm.url, vlm.model_name, "
                "and vlm.api_key or YOLOEX_VLM_API_KEY); skipping startup."
            )
            self._last_error = "VLM 配置不完整（缺少 url、model_name 或 api_key）"
            return

        self._client = httpx.AsyncClient(timeout=float(self.config.timeout_s))
        self._semaphore = asyncio.Semaphore(max(1, int(self.config.max_concurrency)))
        self._camera_tasks.clear()
        self._next_analysis.clear()
        self._frame_buffers.clear()
        self._last_frame_ids.clear()
        self._running = True
        self._last_error = ""
        self._task = asyncio.create_task(self._scheduler_loop(), name="vlm-incident-analyst")
        logger.info(
            "VLM incident analyst started: model=%s, interval=%.1fs, buffer=%d, min_conf=%.2f, verify=%s",
            self.config.model_name,
            self.config.interval_s,
            self.config.frame_buffer_size,
            self.config.min_confidence,
            self.config.verify_enabled,
        )

    async def stop(self) -> None:
        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        tasks = list(self._camera_tasks.values())
        self._camera_tasks.clear()
        for t in tasks:
            if not t.done():
                t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._next_analysis.clear()
        self._frame_buffers.clear()
        self._last_frame_ids.clear()
        self._semaphore = None
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def _scheduler_loop(self) -> None:
        loop = asyncio.get_running_loop()
        interval = max(1.0, float(self.config.interval_s))
        try:
            while self._running:
                try:
                    stream_ids = self._stream_ids_getter()
                    active_set = set(stream_ids)
                    stale = set(self._next_analysis) - active_set
                    for sid in stale:
                        self._next_analysis.pop(sid, None)
                        self._frame_buffers.pop(sid, None)
                        self._last_frame_ids.pop(sid, None)
                        old = self._camera_tasks.pop(sid, None)
                        if old is not None and not old.done():
                            old.cancel()

                    now = loop.time()
                    for sid in stream_ids:
                        due = self._next_analysis.setdefault(sid, now)
                        if now < due:
                            continue
                        elapsed_steps = int((now - due) // interval) + 1
                        self._next_analysis[sid] = due + elapsed_steps * interval
                        cur = self._camera_tasks.get(sid)
                        if cur is not None and not cur.done():
                            continue
                        self._camera_tasks[sid] = asyncio.create_task(
                            self._analyze_camera_safely(sid), name=f"vlm-{sid}"
                        )
                    await asyncio.sleep(0.5)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    self._last_error = str(exc)
                    logger.exception("VLM scheduler iteration failed")
                    await asyncio.sleep(0.5)
        finally:
            self._running = False

    async def _analyze_camera_safely(self, stream_id: str) -> None:
        sem = self._semaphore
        if sem is None:
            return
        try:
            async with sem:
                await self.analyze_camera_once(stream_id)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._last_error = str(exc)
            logger.exception("VLM analysis failed for stream %s", stream_id)

    def _encode_jpeg_b64(self, frame: np.ndarray) -> str:
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(self.config.jpeg_quality)])
        if not ok:
            raise RuntimeError("Failed to encode frame as JPEG")
        return base64.b64encode(buf.tobytes()).decode("utf-8")

    def _save_incident_frame(self, frame: np.ndarray, camera_id: str) -> str:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"incident_{camera_id}_{ts}_{uuid4().hex[:8]}.jpg"
        dest = self.order_img_dir / filename
        cv2.imwrite(str(dest), frame)
        return f"/api/v1/order-images/{filename}"

    async def _call_chat(self, content: list[dict[str, Any]], *, max_tokens: int, temperature: float) -> str:
        if self._client is None:
            raise RuntimeError("VLM HTTP client is not initialized")
        endpoint = _chat_completions_url(self.config.url)
        payload = {
            "model": self.config.model_name,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        resp = await self._client.post(endpoint, json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            return "{}"
        return str((choices[0].get("message") or {}).get("content") or "{}")

    def _register_result(self, camera_id: str, incident_type: Optional[str]) -> None:
        if incident_type is not None:
            self._normal_streak[camera_id] = 0
            return
        active = self._active_incidents.get(camera_id)
        if not active:
            self._normal_streak.pop(camera_id, None)
            return
        streak = self._normal_streak.get(camera_id, 0) + 1
        self._normal_streak[camera_id] = streak
        if streak >= int(self.config.consecutive_normal_threshold):
            self._active_incidents.pop(camera_id, None)
            self._normal_streak.pop(camera_id, None)
            logger.info("VLM cleared active incidents on %s after %d normal analyses", camera_id, streak)

    async def analyze_camera_once(self, stream_id: str) -> Optional[dict[str, Any]]:
        """Run one pure-image VLM check for `stream_id`; returns created work order dict or None."""
        frame, fid, _ts_s = self._raw_frame_getter(stream_id)
        if frame is None or fid < 0:
            return None
        if self._last_frame_ids.get(stream_id) == fid:
            return None
        self._last_frame_ids[stream_id] = fid

        b64 = await asyncio.to_thread(self._encode_jpeg_b64, frame)
        buf = self._frame_buffers.setdefault(stream_id, [])
        buf.append(b64)
        max_buf = max(1, int(self.config.frame_buffer_size))
        if len(buf) > max_buf:
            del buf[: len(buf) - max_buf]
        images = list(buf)

        # Pure multi-frame image prompt (deliberately no YOLO boxes or TTC/DRAC context)
        detect_content: list[dict[str, Any]] = []
        if len(images) > 1:
            detect_content.append(
                {
                    "type": "text",
                    "text": (
                        f"以下是从该摄像头采集的连续 {len(images)} 帧画面"
                        "（按时间顺序，最早的在最前面，最新的在最后面），请结合帧间变化进行综合分析：\n\n"
                    ),
                }
            )
        detect_content.append({"type": "text", "text": self._prompt})
        for img in images:
            detect_content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img}"}})

        raw_detect = await self._call_chat(
            detect_content, max_tokens=1024, temperature=float(self.config.detect_temperature)
        )
        self._analyses_completed += 1
        result = parse_detection_response(
            stream_id, raw_detect, min_confidence=float(self.config.min_confidence)
        )

        if not result.incident_detected:
            self._register_result(stream_id, None)
            return None

        self._incidents_detected += 1
        self._register_result(stream_id, result.incident_type)
        if result.incident_type in self._active_incidents.get(stream_id, ()):
            return None

        verify_reason = "未启用二次校验"
        evidence_location = ""
        if self.config.verify_enabled:
            detection_info = (
                f"初次检测结果:\n"
                f"- 事故类型: {result.incident_type}\n"
                f"- 置信度: {result.confidence:.3f}\n"
                f"- 描述: {result.description}\n"
                f"- 摄像头ID: {stream_id}\n"
            )
            verify_content: list[dict[str, Any]] = [
                {
                    "type": "text",
                    "text": (
                        f"{self._verify_prompt}\n\n---\n\n"
                        f"以下是初次检测模型的判定结果，请对其进行严格的独立复核：\n\n"
                        f"{detection_info}\n\n---\n\n"
                        f"以下是从该摄像头采集的连续 {len(images)} 帧画面"
                        "（按时间顺序，最早的在最前面，最新的在最后面）。"
                        "请逐一检查每一帧，判断事故是否确实成立：\n\n"
                    ),
                }
            ]
            for img in images:
                verify_content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img}"}})
            try:
                raw_verify = await self._call_chat(
                    verify_content, max_tokens=1536, temperature=float(self.config.verify_temperature)
                )
                confirmed, verify_reason, evidence_location = parse_verification_response(stream_id, raw_verify)
            except Exception as exc:
                self._last_error = str(exc)
                logger.exception("VLM verification failed for %s", stream_id)
                confirmed, verify_reason, evidence_location = False, f"二次校验调用异常: {exc}", ""
            if not confirmed:
                self._frame_buffers.pop(stream_id, None)
                return None

        self._incidents_verified += 1
        img_url = await asyncio.to_thread(self._save_incident_frame, frame, stream_id)
        camera_name, road_id, road_name = (
            self._camera_meta_getter(stream_id) if self._camera_meta_getter else (stream_id, None, "")
        )
        type_code = INCIDENT_TYPE_TO_CODE.get(result.incident_type, "other")
        level = INCIDENT_LEVEL_MAP.get(type_code, "low")
        title = f"{camera_name or stream_id} 识别到{result.incident_type}"
        wo = await asyncio.to_thread(
            self.db.create_work_order,
            incident_type=type_code,
            level=level,
            title=title,
            description=result.description,
            source="ai_vlm",
            camera_id=stream_id,
            camera_name=camera_name or stream_id,
            road_id=road_id,
            road_name=road_name,
            scene_images=[img_url],
            vlm_confidence=result.confidence,
            vlm_verify_reason=verify_reason,
            vlm_evidence_location=evidence_location,
            actor=None,
        )
        self._active_incidents.setdefault(stream_id, set()).add(result.incident_type)
        self._normal_streak[stream_id] = 0
        self._frame_buffers.pop(stream_id, None)
        self._work_orders_created += 1
        logger.info("VLM created work order %s (%s, conf=%.2f)", wo["id"], result.incident_type, result.confidence)
        return wo
