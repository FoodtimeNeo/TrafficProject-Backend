"""Tests for 5-status work orders, mobile staff API, image auth, and pure-image VLM analyst."""

from __future__ import annotations

import asyncio
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from yolobase.api import server as api_server
from yolobase.config import AppConfig, VlmConfig
from yolobase.db import Database
from yolobase.pipeline import PipelineMetrics
from yolobase.vlm.analyst import VlmIncidentAnalyst, parse_detection_response, parse_verification_response


class _StubPipeline:
    def __init__(self, _cfg):
        self.stream_ids = ["cam01"]
        self.traffic_plugin = None
        self.risk_plugin = None

    def start(self):
        pass

    def stop(self):
        pass

    def get_metrics(self):
        return PipelineMetrics(running=True, backend="pytorch_fast", num_streams=1)

    def get_streams_summary(self):
        return []

    def get_fps_history(self):
        return []

    def get_raw_frame(self, _stream_id):
        return None, -1, 0.0


def _make_app(monkeypatch, tmp_path):
    monkeypatch.setattr(api_server, "YoloPipeline", _StubPipeline)
    cfg = AppConfig()
    cfg.database.path = str(tmp_path / "wo.db")
    cfg.database.order_img_dir = str(tmp_path / "orderImg")
    cfg.vlm.enabled = False
    return api_server.create_app(cfg)


def test_work_order_5_state_flow_and_mobile_permissions(monkeypatch, tmp_path):
    app = _make_app(monkeypatch, tmp_path)
    with TestClient(app) as client:
        # Admin login & create two staff accounts
        r_admin = client.post("/api/v1/auth/login", json={"account": "admin", "password": "123456"})
        assert r_admin.status_code == 200
        staff1 = client.post("/api/v1/users", json={"account": "staff01", "name": "张伟", "role": "user"}).json()
        staff2 = client.post("/api/v1/users", json={"account": "staff02", "name": "李娜", "role": "user"}).json()

        # Admin cannot log in on mobile endpoint
        assert client.post("/api/v1/mobile/login", json={"account": "admin", "password": "123456"}).status_code == 403

        # Staff login returns Bearer token without touching admin cookie
        tok1 = client.post("/api/v1/mobile/login", json={"account": "staff01", "password": "123456"}).json()["token"]
        tok2 = client.post("/api/v1/mobile/login", json={"account": "staff02", "password": "123456"}).json()["token"]
        hdr1 = {"Authorization": f"Bearer {tok1}"}
        hdr2 = {"Authorization": f"Bearer {tok2}"}

        # Create manual work order -> unassigned
        wo = client.post(
            "/api/v1/work-orders",
            json={"type": "collision", "level": "high", "title": "C01 疑似追尾", "description": "需要现场确认", "camera_id": "cam01"},
        ).json()
        assert wo["status"] == "unassigned"
        wo_id = wo["id"]

        # Ignore -> restore -> unassigned
        assert client.post(f"/api/v1/work-orders/{wo_id}/ignore", json={"note": "先忽略"}).json()["status"] == "ignored"
        restored = client.post(f"/api/v1/work-orders/{wo_id}/restore", json={"note": "重新关注"}).json()
        assert restored["status"] == "unassigned"

        # Dispatch unassigned -> pending (assigned to staff1)
        dispatched = client.post(f"/api/v1/work-orders/{wo_id}/dispatch", json={"assignee_user_id": staff1["id"]}).json()
        assert dispatched["status"] == "pending" and dispatched["assignee_user_id"] == staff1["id"]

        # Mobile ownership isolation: staff2 cannot see or complete staff1's order
        assert client.get("/api/v1/mobile/work-orders", headers=hdr2).json()["total"] == 0
        assert client.get(f"/api/v1/mobile/work-orders/{wo_id}", headers=hdr2).status_code == 403
        assert (
            client.post(f"/api/v1/mobile/work-orders/{wo_id}/complete", json={"process_message": "越权"}, headers=hdr2).status_code
            == 403
        )
        assert client.get("/api/v1/mobile/work-orders", headers=hdr1).json()["total"] == 1

        # Mobile upload validation: reject > 9 files
        ten_files = [("files", (f"f{i}.png", b"\x89PNG\r\n\x1a\n1234", "image/png")) for i in range(10)]
        assert client.post("/api/v1/mobile/uploads/images", files=ten_files, headers=hdr1).status_code == 400

        # Mobile upload 2 photos succeeds; image auth allows admin & staff1, rejects staff2
        two_files = [("files", (f"p{i}.png", b"\x89PNG\r\n\x1a\nDATA", "image/png")) for i in range(2)]
        upload_res = client.post("/api/v1/mobile/uploads/images", files=two_files, headers=hdr1)
        assert upload_res.status_code == 200
        img_urls = upload_res.json()["urls"]
        assert len(img_urls) == 2

        # Missing message rejected
        assert (
            client.post(f"/api/v1/mobile/work-orders/{wo_id}/complete", json={"process_message": "   "}, headers=hdr1).status_code
            == 400
        )

        # Staff1 submits completion -> processed
        done = client.post(
            f"/api/v1/mobile/work-orders/{wo_id}/complete",
            json={"process_message": "现场已疏导完毕", "process_images": img_urls},
            headers=hdr1,
        ).json()
        assert done["status"] == "processed" and len(done["replies"]) == 1

        # Image access control & traversal check
        assert client.get(img_urls[0]).status_code == 200  # admin cookie
        assert client.get(img_urls[0], headers=hdr1).status_code == 200  # assigned staff
        assert client.get(img_urls[0], headers=hdr2).status_code == 403  # other staff
        assert client.get("/api/v1/order-images/..%2Fwo.db").status_code in (400, 404)

        # Admin rejects processed -> pending (reassigned to staff2)
        rej = client.post(
            f"/api/v1/work-orders/{wo_id}/reject",
            json={"note": "需补拍远景", "assignee_user_id": staff2["id"]},
        ).json()
        assert rej["status"] == "pending" and rej["assignee_user_id"] == staff2["id"]

        # Staff2 submits without photos (photos are optional!) -> processed
        done2 = client.post(
            f"/api/v1/mobile/work-orders/{wo_id}/complete",
            json={"process_message": "已补充核查无异常", "process_images": []},
            headers=hdr2,
        ).json()
        assert done2["status"] == "processed" and len(done2["replies"]) == 2

        # Admin archives processed -> archived (terminal!)
        arch = client.post(f"/api/v1/work-orders/{wo_id}/archive", json={"note": "确认无误"}).json()
        assert arch["status"] == "archived"
        assert client.post(f"/api/v1/work-orders/{wo_id}/reject", json={"note": "x"}).status_code == 400
        assert client.post(f"/api/v1/work-orders/{wo_id}/ignore", json={"note": "x"}).status_code == 400
        assert client.post(f"/api/v1/work-orders/{wo_id}/note", json={"note": "x"}).status_code == 400

        # Check stats reflect archived count
        stats = client.get("/api/v1/work-orders/stats").json()
        assert stats["by_status"]["archived"] == 1
        assert stats["archived_today"] == 1


def test_vlm_parsers_and_pure_image_auto_creation(tmp_path):
    # Strict parser rules
    low = parse_detection_response("cam01", json.dumps({"incident_detected": True, "confidence": 0.72, "incident_type": "车辆碰撞"}))
    assert not low.incident_detected and low.incident_type == "正常"

    bad = parse_detection_response("cam01", "not-json")
    assert not bad.incident_detected

    ok_v, reason, loc = parse_verification_response(
        "cam01",
        "```json\n" + json.dumps({"confirmed": True, "reason": "清晰追尾", "evidence_location": "画面中央"}) + "\n```",
    )
    assert ok_v and reason == "清晰追尾" and loc == "画面中央"

    # End-to-end mocked VLM analyst: verifies pure-image prompts, dedup, and unassigned work-order creation
    db = Database(tmp_path / "vlm.db")
    try:
        frame_counter = {"id": 0}
        frame = np.full((64, 96, 3), 128, dtype=np.uint8)

        def raw_frame(_sid):
            frame_counter["id"] += 1
            return frame, frame_counter["id"], float(frame_counter["id"])

        cfg = VlmConfig(
            enabled=True,
            url="https://example.invalid/v1",
            api_key="test-key",
            model_name="mock-vlm",
            frame_buffer_size=3,
            min_confidence=0.85,
            consecutive_normal_threshold=2,
            verify_enabled=True,
        )
        analyst = VlmIncidentAnalyst(
            cfg,
            db,
            tmp_path / "orderImg",
            stream_ids_getter=lambda: ["cam01"],
            raw_frame_getter=raw_frame,
            camera_meta_getter=lambda sid: ("北快速西入口", "R_NW_01", "北快速路西入口段"),
        )
        captured_prompts: list[str] = []
        calls = {"n": 0}

        async def fake_call_chat(content, *, max_tokens, temperature):
            calls["n"] += 1
            text_parts = " ".join(c["text"] for c in content if c.get("type") == "text")
            captured_prompts.append(text_parts)
            # Ensure NO YOLO/TTC leakage into pure-image prompt
            assert "TTC" not in text_parts and "DRAC" not in text_parts and "YOLO" not in text_parts
            if calls["n"] == 1:
                return json.dumps({
                    "incident_detected": True,
                    "confidence": 0.92,
                    "incident_type": "车辆碰撞",
                    "description": "第二车道两车发生追尾",
                })
            if calls["n"] == 2:
                return json.dumps({
                    "confirmed": True,
                    "reason": "连续帧中两车持续静止且接触明显",
                    "evidence_location": "画面中央第二车道",
                })
            if calls["n"] == 3:
                # Same incident still ongoing -> should be deduplicated (no 2nd work order)
                return json.dumps({
                    "incident_detected": True,
                    "confidence": 0.93,
                    "incident_type": "车辆碰撞",
                    "description": "同一追尾事故",
                })
            return json.dumps({"incident_detected": False, "confidence": 0.1, "incident_type": "正常", "description": "正常"})

        analyst._call_chat = fake_call_chat  # type: ignore[method-assign]

        wo = asyncio.run(analyst.analyze_camera_once("cam01"))
        assert wo is not None
        assert wo["status"] == "unassigned"
        assert wo["source"] == "ai_vlm"
        assert wo["type"] == "collision"
        assert wo["level"] == "high"
        assert wo["camera_name"] == "北快速西入口"
        assert wo["road_name"] == "北快速路西入口段"
        assert len(wo["scene_images"]) == 1
        assert wo["vlm_confidence"] == pytest.approx(0.92)

        # Ongoing same incident is deduped
        assert asyncio.run(analyst.analyze_camera_once("cam01")) is None
        assert len(db.list_work_orders()) == 1
        # Two consecutive normal frames clear active incident state
        assert asyncio.run(analyst.analyze_camera_once("cam01")) is None
        assert asyncio.run(analyst.analyze_camera_once("cam01")) is None
        assert "cam01" not in analyst._active_incidents
    finally:
        db.close()
