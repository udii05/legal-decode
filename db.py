"""SQLite persistence for LawBot: users, sessions and cached briefings.

The database is intentionally small and dependency-free (stdlib sqlite3).  User
documents themselves live on disk under ``data/users/<user_id>/``; this database
stores identity, login sessions and generated briefings.
"""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DATA_DIR = Path(
    os.getenv("LAWBOT_DATA_DIR", str(Path(__file__).resolve().parent / "data"))
)
DB_PATH = DATA_DIR / "lawbot.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id                  TEXT PRIMARY KEY,
    email               TEXT NOT NULL UNIQUE,
    password_hash       TEXT NOT NULL,
    preferred_language  TEXT NOT NULL DEFAULT 'en',
    created_at          TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    token_hash  TEXT PRIMARY KEY,
    user_id     TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at  TEXT NOT NULL,
    expires_at  TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id);
CREATE INDEX IF NOT EXISTS idx_sessions_expiry ON sessions(expires_at);

CREATE TABLE IF NOT EXISTS briefings (
    user_id     TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    scope_key   TEXT NOT NULL,
    payload     TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    PRIMARY KEY (user_id, scope_key)
);
"""


class DuplicateEmailError(Exception):
    """Raised when an account already exists for the given email."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def connection():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with connection() as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.executescript(SCHEMA)


def _row_to_user(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    return {
        "id": row["id"],
        "email": row["email"],
        "password_hash": row["password_hash"],
        "preferred_language": row["preferred_language"],
        "created_at": row["created_at"],
    }


# ---------------------------------------------------------------------------
# Users
# ---------------------------------------------------------------------------
def create_user(email: str, password_hash: str, preferred_language: str = "en") -> dict[str, Any]:
    user_id = uuid.uuid4().hex
    created_at = utc_now()
    try:
        with connection() as conn:
            conn.execute(
                "INSERT INTO users (id, email, password_hash, preferred_language, created_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (user_id, email, password_hash, preferred_language, created_at),
            )
    except sqlite3.IntegrityError as exc:
        raise DuplicateEmailError("An account with this email already exists.") from exc
    return {
        "id": user_id,
        "email": email,
        "password_hash": password_hash,
        "preferred_language": preferred_language,
        "created_at": created_at,
    }


def get_user_by_email(email: str) -> dict[str, Any] | None:
    with connection() as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE email = ?", (email,)
        ).fetchone()
    return _row_to_user(row)


def get_user_by_id(user_id: str) -> dict[str, Any] | None:
    with connection() as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return _row_to_user(row)


def set_preferred_language(user_id: str, language: str) -> None:
    with connection() as conn:
        conn.execute(
            "UPDATE users SET preferred_language = ? WHERE id = ?",
            (language, user_id),
        )


def count_users() -> int:
    with connection() as conn:
        row = conn.execute("SELECT COUNT(*) AS count FROM users").fetchone()
    return int(row["count"]) if row else 0


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------
def create_session(user_id: str, token_hash: str, expires_at: str) -> None:
    with connection() as conn:
        conn.execute(
            "INSERT INTO sessions (token_hash, user_id, created_at, expires_at)"
            " VALUES (?, ?, ?, ?)",
            (token_hash, user_id, utc_now(), expires_at),
        )


def get_session(token_hash: str) -> dict[str, Any] | None:
    with connection() as conn:
        row = conn.execute(
            "SELECT s.token_hash, s.expires_at, u.*"
            " FROM sessions s JOIN users u ON u.id = s.user_id"
            " WHERE s.token_hash = ?",
            (token_hash,),
        ).fetchone()
    if row is None:
        return None
    return {
        "token_hash": row["token_hash"],
        "expires_at": row["expires_at"],
        "id": row["id"],
        "email": row["email"],
        "password_hash": row["password_hash"],
        "preferred_language": row["preferred_language"],
        "created_at": row["created_at"],
    }


def delete_session(token_hash: str) -> None:
    with connection() as conn:
        conn.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))


def delete_user_sessions(user_id: str) -> None:
    with connection() as conn:
        conn.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))


def purge_expired_sessions(now: str) -> None:
    with connection() as conn:
        conn.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,))


# ---------------------------------------------------------------------------
# Briefings
# ---------------------------------------------------------------------------
def save_briefing(user_id: str, scope_key: str, payload: dict[str, Any]) -> None:
    with connection() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO briefings (user_id, scope_key, payload, created_at)"
            " VALUES (?, ?, ?, ?)",
            (user_id, scope_key, json.dumps(payload, ensure_ascii=False), utc_now()),
        )


def get_briefing(user_id: str, scope_key: str) -> dict[str, Any] | None:
    with connection() as conn:
        row = conn.execute(
            "SELECT payload FROM briefings WHERE user_id = ? AND scope_key = ?",
            (user_id, scope_key),
        ).fetchone()
    if row is None:
        return None
    try:
        return json.loads(row["payload"])
    except json.JSONDecodeError:
        return None


def delete_briefings_for_user(user_id: str) -> None:
    with connection() as conn:
        conn.execute("DELETE FROM briefings WHERE user_id = ?", (user_id,))
