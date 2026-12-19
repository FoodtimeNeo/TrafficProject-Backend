"""Lightweight SQLite database for users, sessions, work orders, replies, and audit events."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import sqlite3
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Optional

UserRole = Literal["admin", "user"]
WorkOrderStatus = Literal["unassigned", "pending", "processed", "archived", "ignored"]
WorkOrderLevel = Literal["low", "medium", "high"]
WorkOrderSource = Literal["manual", "ai_vlm"]

VALID_ROLES: frozenset[str] = frozenset({"admin", "user"})
VALID_WO_STATUSES: frozenset[str] = frozenset({"unassigned", "pending", "processed", "archived", "ignored"})
VALID_WO_LEVELS: frozenset[str] = frozenset({"low", "medium", "high"})
VALID_WO_SOURCES: frozenset[str] = frozenset({"manual", "ai_vlm"})
MAX_ORDER_IMAGES = 9
DEFAULT_PASSWORD = "123456"
_PBKDF2_ITERATIONS = 260_000
_PASSWORD_SCHEME = "pbkdf2_sha256"

_DEFAULT_USERS: tuple[tuple[str, str, str, str], ...] = (
    ("admin", "管理员", "admin", DEFAULT_PASSWORD),
    ("user", "普通用户", "user", DEFAULT_PASSWORD),
)

_LEGACY_DISPLAY_NAME_MAP: dict[str, str] = {
    "admin": "管理员",
    "user": "普通用户",
}

INCIDENT_TYPE_TO_CODE: dict[str, str] = {
    "车辆碰撞": "collision",
    "车辆起火": "vehicle_fire",
    "交通拥堵": "congestion",
    "行人闯入": "pedestrian_intrusion",
    "恶劣天气": "bad_weather",
    "车辆抛锚": "vehicle_breakdown",
    "异常停车": "stopped_vehicle",
    "道路障碍": "road_debris",
    "其他事故": "other",
}

INCIDENT_LEVEL_MAP: dict[str, WorkOrderLevel] = {
    "collision": "high",
    "vehicle_fire": "high",
    "congestion": "medium",
    "pedestrian_intrusion": "medium",
    "bad_weather": "medium",
    "wrong_way": "medium",
    "vehicle_breakdown": "low",
    "stopped_vehicle": "low",
    "road_debris": "low",
    "stream_fault": "medium",
    "manual": "medium",
    "other": "low",
}


class DuplicateUserError(ValueError):
    """Raised when attempting to create a user with an already existing account."""


class UserNotFoundError(LookupError):
    """Raised when a referenced user record does not exist."""


class LastAdminError(ValueError):
    """Raised when an operation would remove or demote the last admin user."""


class WorkOrderNotFoundError(LookupError):
    """Raised when a referenced work order does not exist."""


class InvalidTransitionError(ValueError):
    """Raised when a requested work-order action violates the state machine."""


class PermissionDeniedError(PermissionError):
    """Raised when a user lacks permission for a specific work-order action."""


def hash_password(password: str, *, salt: Optional[bytes] = None) -> str:
    """Hash a password using PBKDF2-HMAC-SHA256 with a per-user random salt."""
    if not password:
        raise ValueError("密码不能为空")
    raw_salt = salt if salt is not None else secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), raw_salt, _PBKDF2_ITERATIONS)
    return f"{_PASSWORD_SCHEME}${_PBKDF2_ITERATIONS}${raw_salt.hex()}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored PBKDF2-HMAC-SHA256 hash."""
    if not password or not stored_hash:
        return False
    parts = stored_hash.split("$")
    if len(parts) != 4 or parts[0] != _PASSWORD_SCHEME:
        return False
    try:
        iterations = int(parts[1])
        salt = bytes.fromhex(parts[2])
        expected = bytes.fromhex(parts[3])
    except ValueError:
        return False
    if iterations < 1 or not salt or not expected:
        return False
    actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return hmac.compare_digest(actual, expected)


def hash_token(raw_token: str) -> str:
    """Return the SHA-256 hex digest of an opaque session token."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def format_work_order_code(order_id: int, created_at_ms: int) -> str:
    date_part = datetime.fromtimestamp(created_at_ms / 1000.0).strftime("%Y%m%d")
    return f"WO-{date_part}-{int(order_id):03d}"


def parse_work_order_id(id_or_code: str | int) -> int:
    if isinstance(id_or_code, int):
        return id_or_code
    text = str(id_or_code).strip()
    if text.isdigit():
        return int(text)
    if text.upper().startswith("WO-"):
        tail = text.rsplit("-", 1)[-1]
        if tail.isdigit():
            return int(tail)
    raise WorkOrderNotFoundError(f"无效的工单编号: {id_or_code}")


def _normalize_account(account: str) -> str:
    cleaned = account.strip()
    if not cleaned:
        raise ValueError("账号不能为空")
    if len(cleaned) > 64:
        raise ValueError("账号长度不能超过 64 个字符")
    if any(ch.isspace() for ch in cleaned):
        raise ValueError("账号不能包含空格")
    return cleaned


def _normalize_display_name(name: str) -> str:
    cleaned = name.strip()
    if not cleaned:
        raise ValueError("用户名不能为空")
    if len(cleaned) > 64:
        raise ValueError("用户名长度不能超过 64 个字符")
    return cleaned


def _normalize_role(role: str) -> str:
    cleaned = role.strip().lower()
    if cleaned not in VALID_ROLES:
        raise ValueError(f"无效的权限角色: {role!r}，仅支持 'admin' 或 'user'")
    return cleaned


def _json_list(value: Any) -> list[str]:
    if not value:
        return []
    if isinstance(value, list):
        return [str(x).strip() for x in value if str(x).strip()]
    try:
        parsed = json.loads(str(value))
    except (json.JSONDecodeError, TypeError):
        return []
    if not isinstance(parsed, list):
        return []
    return [str(x).strip() for x in parsed if str(x).strip()]


def _extract_image_filename(url: str) -> str:
    text = url.strip().replace("\\", "/")
    if not text:
        return ""
    return text.rsplit("/", 1)[-1]


def _validate_image_urls(urls: Optional[list[str]], *, max_count: int = MAX_ORDER_IMAGES) -> list[str]:
    if not urls:
        return []
    cleaned: list[str] = []
    for raw in urls:
        val = str(raw).strip()
        if not val:
            continue
        cleaned.append(val)
    if len(cleaned) > max_count:
        raise ValueError(f"最多上传 {max_count} 张照片")
    return cleaned


def _row_to_user(row: sqlite3.Row) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id": int(row["id"]),
        "account": str(row["account"]),
        "name": str(row["name"]),
        "role": str(row["role"]),
        "created_at": int(row["created_at"]),
        "updated_at": int(row["updated_at"]),
    }
    if "pending_order_count" in row.keys():
        out["pending_order_count"] = int(row["pending_order_count"] or 0)
    return out


class Database:
    """Thread-safe SQLite store managing users, sessions, work orders, replies, and audit events."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON;")
            self._conn.execute("PRAGMA journal_mode = WAL;")
            self._conn.execute("PRAGMA busy_timeout = 5000;")
            self._init_schema_locked()
            self._migrate_users_table_locked()
            self._seed_default_users_locked()
            self._wo_rev = int(self._conn.execute("SELECT COALESCE(MAX(id), 0) FROM work_order_events").fetchone()[0])

    def _init_schema_locked(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                account TEXT NOT NULL UNIQUE COLLATE NOCASE,
                name TEXT NOT NULL,
                role TEXT NOT NULL CHECK (role IN ('admin', 'user')),
                password_hash TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sessions (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                created_at INTEGER NOT NULL,
                expires_at INTEGER NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_sessions_user_id ON sessions(user_id);
            CREATE INDEX IF NOT EXISTS idx_sessions_expires_at ON sessions(expires_at);

            CREATE TABLE IF NOT EXISTS work_orders (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_id TEXT NOT NULL DEFAULT '',
                source TEXT NOT NULL CHECK (source IN ('manual', 'ai_vlm')),
                camera_id TEXT,
                camera_name TEXT NOT NULL DEFAULT '',
                road_id TEXT,
                road_name TEXT NOT NULL DEFAULT '',
                incident_type TEXT NOT NULL DEFAULT 'manual',
                title TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                level TEXT NOT NULL CHECK (level IN ('low', 'medium', 'high')),
                status TEXT NOT NULL CHECK (status IN ('unassigned', 'pending', 'processed', 'archived', 'ignored')),
                scene_images_json TEXT NOT NULL DEFAULT '[]',
                assignee_user_id INTEGER,
                assignee_account TEXT NOT NULL DEFAULT '',
                assignee_name TEXT NOT NULL DEFAULT '',
                process_message TEXT NOT NULL DEFAULT '',
                process_images_json TEXT NOT NULL DEFAULT '[]',
                vlm_confidence REAL,
                vlm_verify_reason TEXT NOT NULL DEFAULT '',
                vlm_evidence_location TEXT NOT NULL DEFAULT '',
                created_by_user_id INTEGER,
                created_at INTEGER NOT NULL,
                assigned_at INTEGER,
                processed_at INTEGER,
                archived_at INTEGER,
                updated_at INTEGER NOT NULL,
                FOREIGN KEY (assignee_user_id) REFERENCES users(id) ON DELETE SET NULL,
                FOREIGN KEY (created_by_user_id) REFERENCES users(id) ON DELETE SET NULL
            );

            CREATE INDEX IF NOT EXISTS idx_work_orders_status ON work_orders(status);
            CREATE INDEX IF NOT EXISTS idx_work_orders_assignee ON work_orders(assignee_user_id);
            CREATE INDEX IF NOT EXISTS idx_work_orders_created_at ON work_orders(created_at DESC);

            CREATE TABLE IF NOT EXISTS work_order_replies (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                work_order_id INTEGER NOT NULL,
                user_id INTEGER,
                user_account TEXT NOT NULL DEFAULT '',
                user_name TEXT NOT NULL DEFAULT '',
                message TEXT NOT NULL,
                image_urls_json TEXT NOT NULL DEFAULT '[]',
                created_at INTEGER NOT NULL,
                FOREIGN KEY (work_order_id) REFERENCES work_orders(id) ON DELETE CASCADE,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL
            );

            CREATE INDEX IF NOT EXISTS idx_work_order_replies_wo ON work_order_replies(work_order_id);

            CREATE TABLE IF NOT EXISTS work_order_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                work_order_id INTEGER NOT NULL,
                action TEXT NOT NULL,
                actor_user_id INTEGER,
                actor_account TEXT NOT NULL DEFAULT '',
                actor_name TEXT NOT NULL DEFAULT '',
                note TEXT NOT NULL DEFAULT '',
                created_at INTEGER NOT NULL,
                FOREIGN KEY (work_order_id) REFERENCES work_orders(id) ON DELETE CASCADE,
                FOREIGN KEY (actor_user_id) REFERENCES users(id) ON DELETE SET NULL
            );

            CREATE INDEX IF NOT EXISTS idx_work_order_events_wo ON work_order_events(work_order_id);
            """
        )
        self._conn.commit()

    def _migrate_users_table_locked(self) -> None:
        """Upgrade legacy users table (missing `account` column) while preserving ids & password hashes."""
        cols = {row[1] for row in self._conn.execute("PRAGMA table_info(users)").fetchall()}
        if "account" in cols:
            return
        self._conn.execute("PRAGMA foreign_keys = OFF;")
        try:
            self._conn.executescript(
                """
                CREATE TABLE users_new (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    account TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    name TEXT NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('admin', 'user')),
                    password_hash TEXT NOT NULL,
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                );
                """
            )
            legacy_rows = self._conn.execute(
                "SELECT id, name, role, password_hash, created_at, updated_at FROM users ORDER BY id ASC"
            ).fetchall()
            for r in legacy_rows:
                legacy_account = str(r["name"])
                display_name = _LEGACY_DISPLAY_NAME_MAP.get(legacy_account.lower(), legacy_account)
                self._conn.execute(
                    """
                    INSERT INTO users_new (id, account, name, role, password_hash, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        int(r["id"]),
                        legacy_account,
                        display_name,
                        str(r["role"]),
                        str(r["password_hash"]),
                        int(r["created_at"]),
                        int(r["updated_at"]),
                    ),
                )
            self._conn.executescript(
                """
                DROP TABLE users;
                ALTER TABLE users_new RENAME TO users;
                """
            )
            self._conn.commit()
        finally:
            self._conn.execute("PRAGMA foreign_keys = ON;")

    def _seed_default_users_locked(self) -> None:
        count = int(self._conn.execute("SELECT COUNT(*) FROM users").fetchone()[0])
        if count > 0:
            return
        now = int(time.time())
        rows = [
            (account, name, role, hash_password(password), now, now)
            for account, name, role, password in _DEFAULT_USERS
        ]
        self._conn.executemany(
            """
            INSERT INTO users (account, name, role, password_hash, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @property
    def work_orders_rev(self) -> int:
        with self._lock:
            return self._wo_rev

    # -------------------- Users & Staff --------------------

    def list_users(self, *, role: Optional[str] = None) -> list[dict[str, Any]]:
        with self._lock:
            sql = """
                SELECT
                    u.id, u.account, u.name, u.role, u.created_at, u.updated_at,
                    SUM(CASE WHEN wo.status = 'pending' THEN 1 ELSE 0 END) AS pending_order_count
                FROM users u
                LEFT JOIN work_orders wo ON wo.assignee_user_id = u.id
            """
            args: tuple[Any, ...] = ()
            if role:
                sql += " WHERE u.role = ?"
                args = (_normalize_role(role),)
            sql += " GROUP BY u.id ORDER BY u.id ASC"
            rows = self._conn.execute(sql, args).fetchall()
            return [_row_to_user(row) for row in rows]

    def list_staff(self) -> list[dict[str, Any]]:
        """Return assignable staff members (role='user') with pending workload."""
        return self.list_users(role="user")

    def get_user_by_id(self, user_id: int) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT id, account, name, role, created_at, updated_at FROM users WHERE id = ?",
                (int(user_id),),
            ).fetchone()
            return _row_to_user(row) if row is not None else None

    def get_user_by_account(self, account: str) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT id, account, name, role, created_at, updated_at FROM users WHERE account = ?",
                (account.strip(),),
            ).fetchone()
            return _row_to_user(row) if row is not None else None

    def create_user(
        self,
        account: str,
        name: str,
        role: str = "user",
        password: str = DEFAULT_PASSWORD,
    ) -> dict[str, Any]:
        clean_account = _normalize_account(account)
        clean_name = _normalize_display_name(name)
        clean_role = _normalize_role(role)
        if not password or len(password) < 4:
            raise ValueError("密码长度不能少于 4 位")
        now = int(time.time())
        pw_hash = hash_password(password)
        with self._lock:
            try:
                cur = self._conn.execute(
                    """
                    INSERT INTO users (account, name, role, password_hash, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (clean_account, clean_name, clean_role, pw_hash, now, now),
                )
                self._conn.commit()
            except sqlite3.IntegrityError as exc:
                raise DuplicateUserError(f"账号 '{clean_account}' 已存在") from exc
            row = self._conn.execute(
                "SELECT id, account, name, role, created_at, updated_at FROM users WHERE id = ?",
                (cur.lastrowid,),
            ).fetchone()
            assert row is not None
            return _row_to_user(row)

    def _admin_count_locked(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM users WHERE role = 'admin'").fetchone()[0])

    def update_user(
        self,
        user_id: int,
        *,
        name: Optional[str] = None,
        role: Optional[str] = None,
        password: Optional[str] = None,
    ) -> dict[str, Any]:
        """Update editable user fields (`account` is intentionally immutable)."""
        with self._lock:
            existing = self._conn.execute(
                "SELECT id, account, name, role, password_hash, created_at, updated_at FROM users WHERE id = ?",
                (int(user_id),),
            ).fetchone()
            if existing is None:
                raise UserNotFoundError(f"用户 ID {user_id} 不存在")

            new_name = _normalize_display_name(name) if name is not None else str(existing["name"])
            new_role = _normalize_role(role) if role is not None else str(existing["role"])
            revoke_sessions = False

            if str(existing["role"]) != new_role:
                if str(existing["role"]) == "admin" and self._admin_count_locked() <= 1:
                    raise LastAdminError("至少需要保留一个管理员（admin）账号")
                revoke_sessions = True

            new_hash = str(existing["password_hash"])
            if password is not None:
                if not password or len(password) < 4:
                    raise ValueError("密码长度不能少于 4 位")
                new_hash = hash_password(password)
                revoke_sessions = True

            now = int(time.time())
            self._conn.execute(
                "UPDATE users SET name = ?, role = ?, password_hash = ?, updated_at = ? WHERE id = ?",
                (new_name, new_role, new_hash, now, int(user_id)),
            )
            if name is not None:
                self._conn.execute(
                    "UPDATE work_orders SET assignee_name = ? WHERE assignee_user_id = ?",
                    (new_name, int(user_id)),
                )
            if revoke_sessions:
                self._conn.execute("DELETE FROM sessions WHERE user_id = ?", (int(user_id),))
            self._conn.commit()

            row = self._conn.execute(
                "SELECT id, account, name, role, created_at, updated_at FROM users WHERE id = ?",
                (int(user_id),),
            ).fetchone()
            assert row is not None
            return _row_to_user(row)

    def delete_user(self, user_id: int) -> None:
        with self._lock:
            existing = self._conn.execute(
                "SELECT id, role FROM users WHERE id = ?",
                (int(user_id),),
            ).fetchone()
            if existing is None:
                raise UserNotFoundError(f"用户 ID {user_id} 不存在")
            if str(existing["role"]) == "admin" and self._admin_count_locked() <= 1:
                raise LastAdminError("不能删除最后一个管理员（admin）账号")
            self._conn.execute("DELETE FROM users WHERE id = ?", (int(user_id),))
            self._conn.commit()

    # -------------------- Auth & Sessions --------------------

    def authenticate(self, account: str, password: str) -> Optional[dict[str, Any]]:
        clean_account = account.strip()
        if not clean_account or not password:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT id, account, name, role, password_hash, created_at, updated_at FROM users WHERE account = ?",
                (clean_account,),
            ).fetchone()
        if row is None:
            return None
        if not verify_password(password, str(row["password_hash"])):
            return None
        return _row_to_user(row)

    def create_session(self, user_id: int, ttl_seconds: int = 86400) -> tuple[str, int]:
        raw_token = secrets.token_urlsafe(32)
        t_hash = hash_token(raw_token)
        now = int(time.time())
        expires_at = now + max(60, int(ttl_seconds))
        with self._lock:
            self._conn.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,))
            self._conn.execute(
                "INSERT INTO sessions (token_hash, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
                (t_hash, int(user_id), now, expires_at),
            )
            self._conn.commit()
        return raw_token, expires_at

    def get_session_user(self, raw_token: str) -> Optional[dict[str, Any]]:
        if not raw_token:
            return None
        t_hash = hash_token(raw_token)
        now = int(time.time())
        with self._lock:
            row = self._conn.execute(
                """
                SELECT u.id, u.account, u.name, u.role, u.created_at, u.updated_at, s.expires_at
                FROM sessions s
                JOIN users u ON u.id = s.user_id
                WHERE s.token_hash = ?
                """,
                (t_hash,),
            ).fetchone()
            if row is None:
                return None
            if int(row["expires_at"]) <= now:
                self._conn.execute("DELETE FROM sessions WHERE token_hash = ?", (t_hash,))
                self._conn.commit()
                return None
            return _row_to_user(row)

    def delete_session(self, raw_token: str) -> None:
        if not raw_token:
            return
        t_hash = hash_token(raw_token)
        with self._lock:
            self._conn.execute("DELETE FROM sessions WHERE token_hash = ?", (t_hash,))
            self._conn.commit()

    # -------------------- Work Orders --------------------

    def _append_event_locked(
        self,
        wo_id: int,
        action: str,
        actor: Optional[dict[str, Any]],
        note: str,
        now_ms: int,
    ) -> None:
        actor_id = int(actor["id"]) if actor else None
        actor_account = str(actor["account"]) if actor else "system"
        actor_name = str(actor["name"]) if actor else "多模态识别系统"
        cur = self._conn.execute(
            """
            INSERT INTO work_order_events (
                work_order_id, action, actor_user_id, actor_account, actor_name, note, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (int(wo_id), action, actor_id, actor_account, actor_name, note.strip(), now_ms),
        )
        self._wo_rev = int(cur.lastrowid or self._wo_rev + 1)

    def _format_work_order_locked(self, row: sqlite3.Row) -> dict[str, Any]:
        wo_id = int(row["id"])
        created_at = int(row["created_at"])
        replies_rows = self._conn.execute(
            """
            SELECT id, user_id, user_account, user_name, message, image_urls_json, created_at
            FROM work_order_replies
            WHERE work_order_id = ?
            ORDER BY id ASC
            """,
            (wo_id,),
        ).fetchall()
        events_rows = self._conn.execute(
            """
            SELECT action, actor_user_id, actor_account, actor_name, note, created_at
            FROM work_order_events
            WHERE work_order_id = ?
            ORDER BY id ASC
            """,
            (wo_id,),
        ).fetchall()
        return {
            "id": format_work_order_code(wo_id, created_at),
            "numeric_id": wo_id,
            "event_id": str(row["event_id"] or ""),
            "source": str(row["source"]),
            "type": str(row["incident_type"]),
            "level": str(row["level"]),
            "status": str(row["status"]),
            "title": str(row["title"]),
            "description": str(row["description"] or ""),
            "camera_id": row["camera_id"],
            "camera_name": str(row["camera_name"] or ""),
            "road_id": row["road_id"],
            "road_name": str(row["road_name"] or ""),
            "scene_images": _json_list(row["scene_images_json"]),
            "assignee_user_id": int(row["assignee_user_id"]) if row["assignee_user_id"] is not None else None,
            "assignee_account": str(row["assignee_account"] or ""),
            "assignee": str(row["assignee_name"] or ""),
            "process_message": str(row["process_message"] or ""),
            "process_images": _json_list(row["process_images_json"]),
            "vlm_confidence": float(row["vlm_confidence"]) if row["vlm_confidence"] is not None else None,
            "vlm_verify_reason": str(row["vlm_verify_reason"] or ""),
            "vlm_evidence_location": str(row["vlm_evidence_location"] or ""),
            "created_at": created_at,
            "assigned_at": int(row["assigned_at"]) if row["assigned_at"] is not None else None,
            "processed_at": int(row["processed_at"]) if row["processed_at"] is not None else None,
            "archived_at": int(row["archived_at"]) if row["archived_at"] is not None else None,
            "updated_at": int(row["updated_at"]),
            "replies": [
                {
                    "id": int(r["id"]),
                    "user_id": int(r["user_id"]) if r["user_id"] is not None else None,
                    "user_account": str(r["user_account"] or ""),
                    "user_name": str(r["user_name"] or ""),
                    "message": str(r["message"]),
                    "images": _json_list(r["image_urls_json"]),
                    "created_at": int(r["created_at"]),
                }
                for r in replies_rows
            ],
            "timeline": [
                {
                    "t": int(ev["created_at"]),
                    "action": str(ev["action"]),
                    "by": str(ev["actor_name"] or ev["actor_account"] or "system"),
                    "by_account": str(ev["actor_account"] or ""),
                    "note": str(ev["note"] or ""),
                }
                for ev in events_rows
            ],
        }

    def _get_staff_locked(self, user_id: int) -> sqlite3.Row:
        user_row = self._conn.execute(
            "SELECT id, account, name, role FROM users WHERE id = ?",
            (int(user_id),),
        ).fetchone()
        if user_row is None:
            raise UserNotFoundError(f"工作人员 ID {user_id} 不存在")
        if str(user_row["role"]) != "user":
            raise ValueError("只能将工单分配给工作人员（role='user'）账号")
        return user_row

    def create_work_order(
        self,
        *,
        incident_type: str,
        level: str,
        title: str,
        description: str = "",
        source: str = "manual",
        event_id: str = "",
        camera_id: Optional[str] = None,
        camera_name: str = "",
        road_id: Optional[str] = None,
        road_name: str = "",
        scene_images: Optional[list[str]] = None,
        assignee_user_id: Optional[int] = None,
        vlm_confidence: Optional[float] = None,
        vlm_verify_reason: str = "",
        vlm_evidence_location: str = "",
        actor: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        clean_title = title.strip()
        if not clean_title:
            raise ValueError("工单标题不能为空")
        clean_source = source.strip().lower()
        if clean_source not in VALID_WO_SOURCES:
            raise ValueError(f"无效的工单来源: {source!r}")
        clean_level = level.strip().lower()
        if clean_level not in VALID_WO_LEVELS:
            raise ValueError(f"无效的工单等级: {level!r}")
        clean_type = incident_type.strip() or "manual"
        clean_images = _validate_image_urls(scene_images)
        now_ms = int(time.time() * 1000)

        with self._lock:
            staff_row = None
            status = "unassigned"
            assigned_at: Optional[int] = None
            assignee_acc = ""
            assignee_name = ""
            resolved_assignee_id: Optional[int] = None
            if assignee_user_id is not None:
                staff_row = self._get_staff_locked(assignee_user_id)
                resolved_assignee_id = int(staff_row["id"])
                assignee_acc = str(staff_row["account"])
                assignee_name = str(staff_row["name"])
                status = "pending"
                assigned_at = now_ms

            evt_id = event_id.strip() or f"evt_{camera_id or 'manual'}_{now_ms}"
            cur = self._conn.execute(
                """
                INSERT INTO work_orders (
                    event_id, source, camera_id, camera_name, road_id, road_name,
                    incident_type, title, description, level, status, scene_images_json,
                    assignee_user_id, assignee_account, assignee_name,
                    vlm_confidence, vlm_verify_reason, vlm_evidence_location,
                    created_by_user_id, created_at, assigned_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    evt_id,
                    clean_source,
                    camera_id or None,
                    camera_name.strip(),
                    road_id or None,
                    road_name.strip(),
                    clean_type,
                    clean_title,
                    description.strip(),
                    clean_level,
                    status,
                    json.dumps(clean_images, ensure_ascii=False),
                    resolved_assignee_id,
                    assignee_acc,
                    assignee_name,
                    vlm_confidence,
                    vlm_verify_reason.strip(),
                    vlm_evidence_location.strip(),
                    int(actor["id"]) if actor else None,
                    now_ms,
                    assigned_at,
                    now_ms,
                ),
            )
            wo_id = int(cur.lastrowid)
            create_note = (
                f"多模态识别自动创建（置信度 {vlm_confidence:.2f}）"
                if clean_source == "ai_vlm" and vlm_confidence is not None
                else "创建工单"
            )
            self._append_event_locked(wo_id, "created", actor, create_note, now_ms)
            if staff_row is not None:
                self._append_event_locked(
                    wo_id,
                    "assigned",
                    actor,
                    f"分配给 {assignee_name}（{assignee_acc}）",
                    now_ms,
                )
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM work_orders WHERE id = ?", (wo_id,)).fetchone()
            assert row is not None
            return self._format_work_order_locked(row)

    def get_work_order(self, id_or_code: str | int) -> Optional[dict[str, Any]]:
        try:
            wo_id = parse_work_order_id(id_or_code)
        except WorkOrderNotFoundError:
            return None
        with self._lock:
            row = self._conn.execute("SELECT * FROM work_orders WHERE id = ?", (wo_id,)).fetchone()
            return self._format_work_order_locked(row) if row is not None else None

    def list_work_orders(
        self,
        *,
        status: Optional[str] = None,
        level: Optional[str] = None,
        incident_type: Optional[str] = None,
        source: Optional[str] = None,
        assignee_user_id: Optional[int] = None,
        q: Optional[str] = None,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        args: list[Any] = []
        if status:
            if status == "open":
                clauses.append("status IN ('unassigned', 'pending', 'processed')")
            elif status in VALID_WO_STATUSES:
                clauses.append("status = ?")
                args.append(status)
        if level and level in VALID_WO_LEVELS:
            clauses.append("level = ?")
            args.append(level)
        if incident_type:
            clauses.append("incident_type = ?")
            args.append(incident_type.strip())
        if source and source in VALID_WO_SOURCES:
            clauses.append("source = ?")
            args.append(source)
        if assignee_user_id is not None:
            clauses.append("assignee_user_id = ?")
            args.append(int(assignee_user_id))

        sql = "SELECT * FROM work_orders"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY created_at DESC, id DESC LIMIT ?"
        args.append(max(1, min(int(limit), 2000)))

        with self._lock:
            rows = self._conn.execute(sql, tuple(args)).fetchall()
            items = [self._format_work_order_locked(r) for r in rows]

        if q and q.strip():
            kw = q.strip().lower()
            items = [
                it
                for it in items
                if kw
                in " ".join(
                    [
                        it["id"],
                        it["title"],
                        it["description"],
                        it["assignee"],
                        it["assignee_account"],
                        it["camera_id"] or "",
                        it["road_id"] or "",
                        it["camera_name"],
                        it["road_name"],
                    ]
                ).lower()
            ]
        return items

    def get_work_order_stats(self) -> dict[str, Any]:
        now = datetime.now()
        today_start_ms = int(now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp() * 1000)
        hour_bucket_end = now.replace(minute=0, second=0, microsecond=0)
        hourly_start_ms = int(hour_bucket_end.timestamp() * 1000) - 23 * 3600 * 1000

        by_status = {st: 0 for st in ("unassigned", "pending", "processed", "archived", "ignored")}
        by_type: dict[str, int] = {}
        open_by_level = {"high": 0, "medium": 0, "low": 0}
        hourly_created = [0] * 24
        created_today = 0
        archived_today = 0
        resolve_durations: list[float] = []

        with self._lock:
            rows = self._conn.execute(
                "SELECT status, level, incident_type, created_at, processed_at, archived_at FROM work_orders"
            ).fetchall()
            rev = self._wo_rev

        for r in rows:
            st = str(r["status"])
            lv = str(r["level"])
            tp = str(r["incident_type"])
            c_ms = int(r["created_at"])
            p_ms = int(r["processed_at"]) if r["processed_at"] is not None else None
            a_ms = int(r["archived_at"]) if r["archived_at"] is not None else None

            if st in by_status:
                by_status[st] += 1
            by_type[tp] = by_type.get(tp, 0) + 1
            if st in ("unassigned", "pending", "processed") and lv in open_by_level:
                open_by_level[lv] += 1
            if c_ms >= today_start_ms:
                created_today += 1
            if a_ms is not None and a_ms >= today_start_ms:
                archived_today += 1
            if p_ms is not None and p_ms >= c_ms:
                resolve_durations.append((p_ms - c_ms) / 1000.0)
            idx = int((c_ms - hourly_start_ms) // 3600000)
            if 0 <= idx < 24:
                hourly_created[idx] += 1

        avg_resolve_s = (
            round(sum(resolve_durations) / len(resolve_durations), 1) if resolve_durations else None
        )
        return {
            "by_status": by_status,
            "by_type": by_type,
            "open_by_level": open_by_level,
            "hourly_created": hourly_created,
            "hourly_start_ms": hourly_start_ms,
            "created_today": created_today,
            "archived_today": archived_today,
            "avg_resolve_s": avg_resolve_s,
            "rev": rev,
        }

    def dispatch_work_order(
        self,
        id_or_code: str | int,
        assignee_user_id: int,
        *,
        actor: dict[str, Any],
        note: str = "",
    ) -> dict[str, Any]:
        wo_id = parse_work_order_id(id_or_code)
        now_ms = int(time.time() * 1000)
        with self._lock:
            row = self._conn.execute("SELECT * FROM work_orders WHERE id = ?", (wo_id,)).fetchone()
            if row is None:
                raise WorkOrderNotFoundError(f"工单不存在: {id_or_code}")
            cur_status = str(row["status"])
            if cur_status not in ("unassigned", "pending"):
                raise InvalidTransitionError(f"当前状态 '{cur_status}' 不可分配或改派")
            staff = self._get_staff_locked(assignee_user_id)
            staff_id = int(staff["id"])
            staff_acc = str(staff["account"])
            staff_name = str(staff["name"])
            action = "assigned" if cur_status == "unassigned" else "reassigned"
            self._conn.execute(
                """
                UPDATE work_orders
                SET status = 'pending',
                    assignee_user_id = ?,
                    assignee_account = ?,
                    assignee_name = ?,
                    assigned_at = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (staff_id, staff_acc, staff_name, now_ms, now_ms, wo_id),
            )
            default_note = (
                f"分配给 {staff_name}（{staff_acc}）"
                if action == "assigned"
                else f"改派给 {staff_name}（{staff_acc}）"
            )
            event_note = f"{default_note}：{note.strip()}" if note.strip() else default_note
            self._append_event_locked(wo_id, action, actor, event_note, now_ms)
            self._conn.commit()
            updated = self._conn.execute("SELECT * FROM work_orders WHERE id = ?", (wo_id,)).fetchone()
            assert updated is not None
            return self._format_work_order_locked(updated)

    def ignore_work_order(
        self,
        id_or_code: str | int,
        *,
        actor: dict[str, Any],
        note: str = "",
    ) -> dict[str, Any]:
        wo_id = parse_work_order_id(id_or_code)
        now_ms = int(time.time() * 1000)
        with self._lock:
            row = self._conn.execute("SELECT * FROM work_orders WHERE id = ?", (wo_id,)).fetchone()
            if row is None:
                raise WorkOrderNotFoundError(f"工单不存在: {id_or_code}")
            cur_status = str(row["status"])
            if cur_status not in ("unassigned", "pending"):
                raise InvalidTransitionError(f"当前状态 '{cur_status}' 不可标记为忽略")
            self._conn.execute(
                "UPDATE work_orders SET status = 'ignored', updated_at = ? WHERE id = ?",
                (now_ms, wo_id),
            )
            self._append_event_locked(wo_id, "ignored", actor, note or "管理员标记忽略", now_ms)
            self._conn.commit()
            updated = self._conn.execute("SELECT * FROM work_orders WHERE id = ?", (wo_id,)).fetchone()
            assert updated is not None
            return self._format_work_order_locked(updated)

    def restore_work_order(
        self,
        id_or_code: str | int,
        *,
        actor: dict[str, Any],
        note: str = "",
    ) -> dict[str, Any]:
        wo_id = parse_work_order_id(id_or_code)
        now_ms = int(time.time() * 1000)
        with self._lock:
            row = self._conn.execute("SELECT * FROM work_orders WHERE id = ?", (wo_id,)).fetchone()
            if row is None:
                raise WorkOrderNotFoundError(f"工单不存在: {id_or_code}")
            if str(row["status"]) != "ignored":
                raise InvalidTransitionError("仅“忽略”状态的工单可恢复为“待分发”")
            self._conn.execute(
                """
                UPDATE work_orders
                SET status = 'unassigned',
                    assignee_user_id = NULL,
                    assignee_account = '',
                    assignee_name = '',
                    assigned_at = NULL,
                    updated_at = ?
                WHERE id = ?
                """,
                (now_ms, wo_id),
            )
            self._append_event_locked(wo_id, "restored", actor, note or "恢复为待分发", now_ms)
            self._conn.commit()
            updated = self._conn.execute("SELECT * FROM work_orders WHERE id = ?", (wo_id,)).fetchone()
            assert updated is not None
            return self._format_work_order_locked(updated)

    def submit_mobile_completion(
        self,
        id_or_code: str | int,
        *,
        user: dict[str, Any],
        process_message: str,
        process_images: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        wo_id = parse_work_order_id(id_or_code)
        msg = process_message.strip()
        if not msg:
            raise ValueError("处理意见不能为空")
        imgs = _validate_image_urls(process_images, max_count=MAX_ORDER_IMAGES)
        now_ms = int(time.time() * 1000)
        with self._lock:
            row = self._conn.execute("SELECT * FROM work_orders WHERE id = ?", (wo_id,)).fetchone()
            if row is None:
                raise WorkOrderNotFoundError(f"工单不存在: {id_or_code}")
            if row["assignee_user_id"] is None or int(row["assignee_user_id"]) != int(user["id"]):
                raise PermissionDeniedError("仅被分配的工作人员本人可处理此工单")
            if str(row["status"]) != "pending":
                raise InvalidTransitionError("仅“待处理”状态的工单可提交处理结果")
            self._conn.execute(
                """
                INSERT INTO work_order_replies (
                    work_order_id, user_id, user_account, user_name, message, image_urls_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    wo_id,
                    int(user["id"]),
                    str(user["account"]),
                    str(user["name"]),
                    msg,
                    json.dumps(imgs, ensure_ascii=False),
                    now_ms,
                ),
            )
            self._conn.execute(
                """
                UPDATE work_orders
                SET status = 'processed',
                    process_message = ?,
                    process_images_json = ?,
                    processed_at = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (msg, json.dumps(imgs, ensure_ascii=False), now_ms, now_ms, wo_id),
            )
            suffix = f"（附 {len(imgs)} 张照片）" if imgs else ""
            self._append_event_locked(wo_id, "processed", user, f"{msg}{suffix}", now_ms)
            self._conn.commit()
            updated = self._conn.execute("SELECT * FROM work_orders WHERE id = ?", (wo_id,)).fetchone()
            assert updated is not None
            return self._format_work_order_locked(updated)

    def archive_work_order(
        self,
        id_or_code: str | int,
        *,
        actor: dict[str, Any],
        note: str = "",
    ) -> dict[str, Any]:
        wo_id = parse_work_order_id(id_or_code)
        now_ms = int(time.time() * 1000)
        with self._lock:
            row = self._conn.execute("SELECT * FROM work_orders WHERE id = ?", (wo_id,)).fetchone()
            if row is None:
                raise WorkOrderNotFoundError(f"工单不存在: {id_or_code}")
            if str(row["status"]) != "processed":
                raise InvalidTransitionError("仅“已处理”状态的工单可确认归档")
            self._conn.execute(
                "UPDATE work_orders SET status = 'archived', archived_at = ?, updated_at = ? WHERE id = ?",
                (now_ms, now_ms, wo_id),
            )
            self._append_event_locked(wo_id, "archived", actor, note or "管理员确认归档", now_ms)
            self._conn.commit()
            updated = self._conn.execute("SELECT * FROM work_orders WHERE id = ?", (wo_id,)).fetchone()
            assert updated is not None
            return self._format_work_order_locked(updated)

    def reject_work_order(
        self,
        id_or_code: str | int,
        *,
        actor: dict[str, Any],
        note: str = "",
        assignee_user_id: Optional[int] = None,
    ) -> dict[str, Any]:
        """Return a `processed` work order back to `pending` for re-handling."""
        wo_id = parse_work_order_id(id_or_code)
        now_ms = int(time.time() * 1000)
        with self._lock:
            row = self._conn.execute("SELECT * FROM work_orders WHERE id = ?", (wo_id,)).fetchone()
            if row is None:
                raise WorkOrderNotFoundError(f"工单不存在: {id_or_code}")
            if str(row["status"]) != "processed":
                raise InvalidTransitionError("仅“已处理”状态的工单可退回待处理")

            target_id = int(row["assignee_user_id"]) if row["assignee_user_id"] is not None else None
            target_acc = str(row["assignee_account"] or "")
            target_name = str(row["assignee_name"] or "")
            reassigned = False
            if assignee_user_id is not None:
                staff = self._get_staff_locked(assignee_user_id)
                reassigned = target_id != int(staff["id"])
                target_id = int(staff["id"])
                target_acc = str(staff["account"])
                target_name = str(staff["name"])
            if target_id is None:
                raise ValueError("当前工单无处理人，请先指定工作人员后再退回")

            self._conn.execute(
                """
                UPDATE work_orders
                SET status = 'pending',
                    assignee_user_id = ?,
                    assignee_account = ?,
                    assignee_name = ?,
                    assigned_at = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (target_id, target_acc, target_name, now_ms, now_ms, wo_id),
            )
            base_note = (
                f"退回给 {target_name}（{target_acc}）重新处理"
                if reassigned
                else "退回待处理，要求重新处理"
            )
            event_note = f"{base_note}：{note.strip()}" if note.strip() else base_note
            self._append_event_locked(wo_id, "rejected", actor, event_note, now_ms)
            self._conn.commit()
            updated = self._conn.execute("SELECT * FROM work_orders WHERE id = ?", (wo_id,)).fetchone()
            assert updated is not None
            return self._format_work_order_locked(updated)

    def add_work_order_note(
        self,
        id_or_code: str | int,
        *,
        actor: dict[str, Any],
        note: str,
    ) -> dict[str, Any]:
        wo_id = parse_work_order_id(id_or_code)
        clean_note = note.strip()
        if not clean_note:
            raise ValueError("备注内容不能为空")
        now_ms = int(time.time() * 1000)
        with self._lock:
            row = self._conn.execute("SELECT * FROM work_orders WHERE id = ?", (wo_id,)).fetchone()
            if row is None:
                raise WorkOrderNotFoundError(f"工单不存在: {id_or_code}")
            if str(row["status"]) == "archived":
                raise InvalidTransitionError("已归档工单为终态，不可再修改")
            self._conn.execute("UPDATE work_orders SET updated_at = ? WHERE id = ?", (now_ms, wo_id))
            self._append_event_locked(wo_id, "note", actor, clean_note, now_ms)
            self._conn.commit()
            updated = self._conn.execute("SELECT * FROM work_orders WHERE id = ?", (wo_id,)).fetchone()
            assert updated is not None
            return self._format_work_order_locked(updated)

    def can_user_view_order_image(self, user: dict[str, Any], filename: str) -> bool:
        """Admins can access all order images; staff can access images on their assigned orders."""
        if user["role"] == "admin":
            return True
        target = _extract_image_filename(filename)
        if not target:
            return False
        user_id = int(user["id"])
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT scene_images_json, process_images_json
                FROM work_orders
                WHERE assignee_user_id = ?
                """,
                (user_id,),
            ).fetchall()
            for r in rows:
                for u in _json_list(r["scene_images_json"]) + _json_list(r["process_images_json"]):
                    if _extract_image_filename(u) == target:
                        return True
            reply_rows = self._conn.execute(
                """
                SELECT r.image_urls_json
                FROM work_order_replies r
                JOIN work_orders wo ON wo.id = r.work_order_id
                WHERE wo.assignee_user_id = ? OR r.user_id = ?
                """,
                (user_id, user_id),
            ).fetchall()
            for r in reply_rows:
                for u in _json_list(r["image_urls_json"]):
                    if _extract_image_filename(u) == target:
                        return True
        return False
