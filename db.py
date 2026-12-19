"""Account, session and briefing persistence backed by Vercel Blob.

Everything is JSON in the private Blob store:

    v1/auth.json                                  users + sessions
    v1/users/<user_id>/briefings/<scope>.json     cached briefings

Users are keyed by email inside the auth document.  The operations are small
and lock-protected inside a process; the demo's traffic is tiny, so a single
document is far simpler than a database while still keeping every account's
data separate.
"""

from __future__ import annotations

import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

_BASE_DIR = Path(__file__).resolve().parent
load_dotenv(_BASE_DIR / ".env.local")
load_dotenv(_BASE_DIR / ".env")

import storage  # noqa: E402

AUTH_KEY = "v1/auth.json"
_auth_lock = threading.RLock()


class DuplicateEmailError(Exception):
    """Raised when an account already exists for the given email."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _load_auth() -> dict[str, Any]:
    payload = storage.get_json(AUTH_KEY) or {}
    users = payload.get("users")
    sessions = payload.get("sessions")
    if not isinstance(users, dict):
        users = {}
    if not isinstance(sessions, dict):
        sessions = {}
    return {"users": users, "sessions": sessions}


def _save_auth(payload: dict[str, Any]) -> None:
    storage.put_json(AUTH_KEY, payload)


def _public_auth_user(user: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": user.get("id"),
        "email": user.get("email"),
        "password_hash": user.get("password_hash"),
        "preferred_language": user.get("preferred_language", "en"),
        "created_at": user.get("created_at"),
        "is_admin": bool(user.get("is_admin", False)),
    }


# ---------------------------------------------------------------------------
# Users
# ---------------------------------------------------------------------------
def create_user(
    email: str,
    password_hash: str,
    preferred_language: str = "en",
    is_admin: bool = False,
) -> dict[str, Any]:
    user_id = uuid.uuid4().hex
    created_at = utc_now()
    user = {
        "id": user_id,
        "email": email,
        "password_hash": password_hash,
        "preferred_language": preferred_language,
        "created_at": created_at,
        "is_admin": bool(is_admin),
    }
    with _auth_lock:
        auth = _load_auth()
        if email in auth["users"]:
            raise DuplicateEmailError("An account with this email already exists.")
        auth["users"][email] = user
        _save_auth(auth)
    return dict(user)


def get_user_by_email(email: str) -> dict[str, Any] | None:
    with _auth_lock:
        auth = _load_auth()
        user = auth["users"].get(email)
        return _public_auth_user(user) if isinstance(user, dict) else None


def get_user_by_id(user_id: str) -> dict[str, Any] | None:
    with _auth_lock:
        auth = _load_auth()
        for user in auth["users"].values():
            if isinstance(user, dict) and user.get("id") == user_id:
                return _public_auth_user(user)
    return None


def set_preferred_language(user_id: str, language: str) -> None:
    with _auth_lock:
        auth = _load_auth()
        changed = False
        for user in auth["users"].values():
            if isinstance(user, dict) and user.get("id") == user_id:
                user["preferred_language"] = language
                changed = True
                break
        if changed:
            _save_auth(auth)


def count_users() -> int:
    with _auth_lock:
        return len(_load_auth()["users"])


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------
def create_session(user_id: str, token_hash: str, expires_at: str) -> None:
    with _auth_lock:
        auth = _load_auth()
        auth["sessions"][token_hash] = {
            "user_id": user_id,
            "created_at": utc_now(),
            "expires_at": expires_at,
        }
        _save_auth(auth)


def get_session(token_hash: str) -> dict[str, Any] | None:
    with _auth_lock:
        auth = _load_auth()
        session = auth["sessions"].get(token_hash)
        if not isinstance(session, dict):
            return None
        user_id = session.get("user_id")
        user = next(
            (
                item
                for item in auth["users"].values()
                if isinstance(item, dict) and item.get("id") == user_id
            ),
            None,
        )
    if not isinstance(user, dict):
        return None
    return {
        "token_hash": token_hash,
        "expires_at": session.get("expires_at"),
        "id": user.get("id"),
        "email": user.get("email"),
        "password_hash": user.get("password_hash"),
        "preferred_language": user.get("preferred_language", "en"),
        "created_at": user.get("created_at"),
        "is_admin": bool(user.get("is_admin", False)),
    }


def delete_session(token_hash: str) -> None:
    with _auth_lock:
        auth = _load_auth()
        if token_hash in auth["sessions"]:
            auth["sessions"].pop(token_hash, None)
            _save_auth(auth)


def delete_user_sessions(user_id: str) -> None:
    with _auth_lock:
        auth = _load_auth()
        stale = [
            token_hash
            for token_hash, session in auth["sessions"].items()
            if isinstance(session, dict) and session.get("user_id") == user_id
        ]
        if stale:
            for token_hash in stale:
                auth["sessions"].pop(token_hash, None)
            _save_auth(auth)


def purge_expired_sessions(now: str) -> None:
    with _auth_lock:
        auth = _load_auth()
        stale = [
            token_hash
            for token_hash, session in auth["sessions"].items()
            if not isinstance(session, dict)
            or str(session.get("expires_at", "")) <= now
        ]
        if stale:
            for token_hash in stale:
                auth["sessions"].pop(token_hash, None)
            _save_auth(auth)


# ---------------------------------------------------------------------------
# Briefings
# ---------------------------------------------------------------------------
def _briefing_key(user_id: str, scope_key: str) -> str:
    return f"v1/users/{user_id}/briefings/{scope_key}.json"


def save_briefing(user_id: str, scope_key: str, payload: dict[str, Any]) -> None:
    storage.put_json(_briefing_key(user_id, scope_key), payload)


def get_briefing(user_id: str, scope_key: str) -> dict[str, Any] | None:
    return storage.get_json(_briefing_key(user_id, scope_key))


def delete_briefings_for_user(user_id: str) -> None:
    store = storage.get_store()
    prefix = f"v1/users/{user_id}/briefings/"
    keys = store.list(prefix=prefix)
    if keys:
        store.delete(keys)
