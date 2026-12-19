"""Tests for SQLite users/account migration, session auth, and admin-only guards."""

from __future__ import annotations

import sqlite3
import time

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from yolobase.api import server as api_server
from yolobase.config import AppConfig
from yolobase.db import Database, DuplicateUserError, LastAdminError, hash_password, verify_password
from yolobase.pipeline import PipelineMetrics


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


def _make_app(monkeypatch, db_path, order_img_dir=None):
    monkeypatch.setattr(api_server, "YoloPipeline", _StubPipeline)
    cfg = AppConfig()
    cfg.database.path = str(db_path)
    if order_img_dir is not None:
        cfg.database.order_img_dir = str(order_img_dir)
    return api_server.create_app(cfg)


def test_database_schema_seeding_and_legacy_migration(tmp_path):
    # 1. Fresh DB seeds account/name/role/password_hash
    db_file = tmp_path / "traffic.db"
    db = Database(db_file)
    try:
        conn = sqlite3.connect(str(db_file))
        cols = {row[1] for row in conn.execute("PRAGMA table_info(users)").fetchall()}
        assert {"id", "account", "name", "role", "password_hash", "created_at", "updated_at"} <= cols
        raw_rows = conn.execute("SELECT account, name, role, password_hash FROM users ORDER BY id").fetchall()
        conn.close()

        assert [(r[0], r[1], r[2]) for r in raw_rows] == [
            ("admin", "管理员", "admin"),
            ("user", "普通用户", "user"),
        ]
        for _, _, _, pw_hash in raw_rows:
            assert pw_hash != "123456"
            assert verify_password("123456", pw_hash)

        admin = db.get_user_by_account("admin")
        assert admin is not None and "password_hash" not in admin
        db.update_user(admin["id"], password="newpassword", name="总控管理员")
    finally:
        db.close()

    reopened = Database(db_file)
    try:
        assert reopened.authenticate("admin", "123456") is None
        authed = reopened.authenticate("admin", "newpassword")
        assert authed is not None and authed["name"] == "总控管理员"
        user = reopened.get_user_by_account("user")
        assert user is not None
        reopened.delete_user(user["id"])
    finally:
        reopened.close()

    reopened_again = Database(db_file)
    try:
        assert reopened_again.get_user_by_account("user") is None
    finally:
        reopened_again.close()

    # 2. Legacy v1 users table (without `account`) migrates cleanly preserving custom password
    legacy_file = tmp_path / "legacy.db"
    now = int(time.time())
    conn = sqlite3.connect(str(legacy_file))
    conn.executescript(
        """
        CREATE TABLE users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL UNIQUE COLLATE NOCASE,
            role TEXT NOT NULL CHECK (role IN ('admin', 'user')),
            password_hash TEXT NOT NULL,
            created_at INTEGER NOT NULL,
            updated_at INTEGER NOT NULL
        );
        """
    )
    conn.execute(
        "INSERT INTO users (name, role, password_hash, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
        ("admin", "admin", hash_password("custom99"), now, now),
    )
    conn.execute(
        "INSERT INTO users (name, role, password_hash, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
        ("user", "user", hash_password("123456"), now, now),
    )
    conn.commit()
    conn.close()

    migrated = Database(legacy_file)
    try:
        assert migrated.authenticate("admin", "custom99") is not None
        assert migrated.get_user_by_account("admin")["name"] == "管理员"
        assert migrated.get_user_by_account("user")["name"] == "普通用户"
    finally:
        migrated.close()


def test_database_guards_duplicate_and_last_admin(tmp_path):
    db = Database(tmp_path / "guards.db")
    try:
        created = db.create_user("alice01", "爱丽丝", "user")
        assert created["account"] == "alice01" and created["name"] == "爱丽丝"
        assert db.authenticate("ALICE01", "123456") is not None

        with pytest.raises(DuplicateUserError):
            db.create_user("ALICE01", "重名", "admin")

        admin = db.get_user_by_account("admin")
        assert admin is not None
        with pytest.raises(LastAdminError):
            db.update_user(admin["id"], role="user")
        with pytest.raises(LastAdminError):
            db.delete_user(admin["id"])
    finally:
        db.close()


def test_auth_login_guards_and_user_crud_api(monkeypatch, tmp_path):
    db_file = tmp_path / "api.db"
    app = _make_app(monkeypatch, db_file, tmp_path / "orderImg")
    with TestClient(app) as client:
        # Root returns JSON (debug UI removed) and /health stays public
        root = client.get("/")
        assert root.status_code == 200 and root.json()["status"] == "ok"
        assert client.get("/health").status_code == 200

        # Anonymous access rejected
        assert client.get("/api/v1/auth/me").status_code == 401
        assert client.get("/api/v1/users").status_code == 401
        assert client.get("/api/v1/metrics").status_code == 401
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/ws/telemetry"):
                pass

        # Wrong password -> 401; regular user on web login -> 403
        assert client.post("/api/v1/auth/login", json={"account": "admin", "password": "wrong"}).status_code == 401
        assert client.post("/api/v1/auth/login", json={"account": "user", "password": "123456"}).status_code == 403

        # Regular user token cannot hit admin endpoints or WS
        user_row = app.state.db.get_user_by_account("user")
        user_token, _ = app.state.db.create_session(user_row["id"])
        assert client.get("/api/v1/metrics", headers={"Authorization": f"Bearer {user_token}"}).status_code == 403
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/ws/telemetry", headers={"Authorization": f"Bearer {user_token}"}):
                pass

        # Admin login succeeds & sets HttpOnly cookie
        r_admin = client.post("/api/v1/auth/login", json={"account": "admin", "password": "123456"})
        assert r_admin.status_code == 200
        body = r_admin.json()
        assert body["user"]["account"] == "admin"
        assert body["user"]["role"] == "admin"
        assert "password_hash" not in body["user"]
        assert "traffic_session" in client.cookies

        # Cookie-authenticated requests & WS work
        assert client.get("/api/v1/auth/me").status_code == 200
        assert client.get("/api/v1/metrics").status_code == 200
        with client.websocket_connect("/ws/telemetry") as ws:
            msg = ws.receive_json()
            assert "metrics" in msg and "work_orders_rev" in msg

        # User management CRUD + immutable account rule
        created = client.post("/api/v1/users", json={"account": "ops01", "name": "运维甲", "role": "admin"})
        assert created.status_code == 201
        ops = created.json()
        assert ops["account"] == "ops01" and ops["name"] == "运维甲"

        # Attempting to change account -> 400
        assert client.patch(f"/api/v1/users/{ops['id']}", json={"account": "ops02"}).status_code == 400
        # Duplicate account -> 409; invalid role -> 422
        assert client.post("/api/v1/users", json={"account": "OPS01", "name": "x", "role": "user"}).status_code == 409
        assert client.post("/api/v1/users", json={"account": "bad", "name": "x", "role": "root"}).status_code == 422

        # Changing display name succeeds; demoting role revokes active session
        ops_token, _ = app.state.db.create_session(ops["id"])
        assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {ops_token}"}).status_code == 200
        patched = client.patch(f"/api/v1/users/{ops['id']}", json={"name": "运维乙", "role": "user"})
        assert patched.status_code == 200 and patched.json()["name"] == "运维乙" and patched.json()["role"] == "user"
        assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {ops_token}"}).status_code == 401

        # Cannot delete self; can delete other user
        assert client.delete(f"/api/v1/users/{body['user']['id']}").status_code == 400
        assert client.delete(f"/api/v1/users/{ops['id']}").status_code == 200

        # Logout revokes session
        assert client.post("/api/v1/auth/logout").status_code == 200
        assert client.get("/api/v1/auth/me").status_code == 401
        assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {body['token']}"}).status_code == 401
