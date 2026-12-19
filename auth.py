"""Password hashing, sessions, cookies and login throttling.

Design notes (kept deliberately simple and auditable for a portfolio project):

* Passwords use PBKDF2-HMAC-SHA256 with a per-user random salt and a high
  iteration count — all available in the Python standard library.
* Sessions are opaque random tokens.  Only a SHA-256 hash of the token is
  stored in the database, so a database leak does not expose live sessions.
* The session cookie is HttpOnly + SameSite=Lax.  ``Secure`` is switched on in
  production through ``LEGAL_DECODE_COOKIE_SECURE=1``.
"""

from __future__ import annotations

import hashlib
import os
import re
import secrets
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

_BASE_DIR = Path(__file__).resolve().parent
load_dotenv(_BASE_DIR / ".env.local")
load_dotenv(_BASE_DIR / ".env")

import db
from language import normalize_language

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
PASSWORD_MIN_LENGTH = 8
PASSWORD_MAX_LENGTH = 128
PBKDF2_ITERATIONS = int(os.getenv("LEGAL_DECODE_PBKDF2_ITERATIONS", "260000"))

SESSION_COOKIE = "legal_decode_session"
SESSION_TTL_HOURS = int(os.getenv("LEGAL_DECODE_SESSION_HOURS", str(24 * 7)))
COOKIE_SECURE = os.getenv("LEGAL_DECODE_COOKIE_SECURE", "0").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}


# ---------------------------------------------------------------------------
# Passwords
# ---------------------------------------------------------------------------
def hash_password(password: str) -> str:
    """Return ``pbkdf2_sha256$iterations$salt_hex$hash_hex``."""
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS
    )
    return (
        f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt.hex()}${digest.hex()}"
    )


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, iterations, salt_hex, expected_hex = str(stored).split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            bytes.fromhex(salt_hex),
            int(iterations),
        )
    except (ValueError, TypeError):
        return False
    return secrets.compare_digest(digest.hex(), expected_hex)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def clean_email(value: object) -> str:
    return str(value or "").strip().lower()


def validate_email(email: str) -> str | None:
    if not email:
        return "Please enter your email address."
    if len(email) > 254 or not EMAIL_RE.match(email):
        return "Please enter a valid email address."
    return None


def validate_password(password: str) -> str | None:
    if not password:
        return "Please enter a password."
    if len(password) < PASSWORD_MIN_LENGTH:
        return f"Password must be at least {PASSWORD_MIN_LENGTH} characters."
    if len(password) > PASSWORD_MAX_LENGTH:
        return "Password is too long."
    return None


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------
def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def create_session(user_id: str) -> str:
    """Create a session and return the raw token for the cookie."""
    token = secrets.token_urlsafe(32)
    expires_at = (
        datetime.now(timezone.utc) + timedelta(hours=SESSION_TTL_HOURS)
    ).isoformat(timespec="seconds")
    db.create_session(user_id, _hash_token(token), expires_at)
    return token


def resolve_session(token: str | None) -> dict[str, Any] | None:
    """Return the user dict for a valid session token, else ``None``."""
    if not token:
        return None
    row = db.get_session(_hash_token(token))
    if row is None:
        return None
    try:
        expires = datetime.fromisoformat(row["expires_at"])
    except (TypeError, ValueError):
        db.delete_session(row["token_hash"])
        return None
    if expires <= datetime.now(timezone.utc):
        db.delete_session(row["token_hash"])
        return None
    return {
        "id": row["id"],
        "email": row["email"],
        "preferred_language": row["preferred_language"],
        "created_at": row["created_at"],
        "is_admin": bool(row.get("is_admin", False)),
    }


def logout(token: str | None) -> None:
    if token:
        db.delete_session(_hash_token(token))


def set_session_cookie(response: Any, token: str) -> None:
    response.set_cookie(
        SESSION_COOKIE,
        token,
        max_age=SESSION_TTL_HOURS * 3600,
        httponly=True,
        samesite="lax",
        secure=COOKIE_SECURE,
        path="/",
    )


def clear_session_cookie(response: Any) -> None:
    response.delete_cookie(
        SESSION_COOKIE,
        path="/",
        httponly=True,
        samesite="lax",
        secure=COOKIE_SECURE,
    )


def public_user(user: dict[str, Any]) -> dict[str, Any]:
    return {
        "email": user["email"],
        "preferred_language": normalize_language(user.get("preferred_language")),
        "is_admin": bool(user.get("is_admin", False)),
    }


# ---------------------------------------------------------------------------
# Login throttling (in-memory; single-process demo deployment)
# ---------------------------------------------------------------------------
_attempts: dict[str, list[float]] = {}


def rate_limited(key: str, limit: int, window_seconds: int) -> int | None:
    """Return ``retry_after`` seconds when the key is over the limit, else None."""
    now = time.time()
    hits = [hit for hit in _attempts.get(key, []) if now - hit < window_seconds]
    _attempts[key] = hits
    if len(hits) >= limit:
        return max(1, int(window_seconds - (now - hits[0])))
    return None


def record_attempt(key: str) -> None:
    _attempts.setdefault(key, []).append(time.time())


def clear_attempts(key: str) -> None:
    _attempts.pop(key, None)
