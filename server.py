"""Legal Decode web server — Starlette + Uvicorn, multi-user with login.

Routes
------
Auth      POST /api/auth/signup, /api/auth/login, /api/auth/logout
          GET/PATCH /api/auth/me
App       GET /api/state
          POST /api/upload, /api/ask, /api/summarize
          DELETE /api/documents/{doc_id}
Health    GET /api/health

Documents are stored per user (``data/users/<user_id>/``) and every API call
except signup/login/health requires a valid session cookie.
"""

from __future__ import annotations

import hashlib
import logging
import mimetypes
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from dotenv import load_dotenv

load_dotenv()

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

import auth
import db
from language import LANGUAGE_LABELS, SUPPORTED_LANGUAGES, normalize_language
from rag_pipeline import (
    LLMUnavailableError,
    answer_query,
    describe_backend,
    invalidate_caches,
    summarize_documents,
)
from vector_database import (
    MAX_UPLOAD_BYTES,
    EmbeddingUnavailableError,
    ScannedPdfError,
    count_documents,
    delete_document,
    get_stats,
    index_uploaded_pdf,
    list_documents,
)

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
mimetypes.add_type("font/woff2", ".woff2")
mimetypes.add_type("font/woff", ".woff")
logger = logging.getLogger("legal_decode")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

MAX_DOCUMENTS = int(os.getenv("LEGAL_DECODE_MAX_DOCS", "10"))
PUBLIC_API_PATHS = {"/api/health", "/api/auth/signup", "/api/auth/login"}
PUBLIC_DOC_FIELDS = ("doc_id", "doc_name", "pages", "chunks", "created_at", "language")


def _public_doc(meta: dict[str, Any]) -> dict[str, Any]:
    return {field: meta.get(field) for field in PUBLIC_DOC_FIELDS}


def _error(message: str, status_code: int) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status_code)


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _user_of(request: Request) -> dict[str, Any]:
    return request.state.user


def _parse_json_body(payload: Any) -> dict[str, Any] | None:
    return payload if isinstance(payload, dict) else None


# ---------------------------------------------------------------------------
# Middleware
# ---------------------------------------------------------------------------
class AuthGateMiddleware(BaseHTTPMiddleware):
    """Resolve the session cookie and protect every /api route except the allowlist."""

    async def dispatch(self, request: Request, call_next):
        request.state.user = None
        path = request.url.path
        if path.startswith("/api/"):
            token = request.cookies.get(auth.SESSION_COOKIE)
            user = await run_in_threadpool(auth.resolve_session, token)
            request.state.user = user
            if user is None and path not in PUBLIC_API_PATHS:
                return JSONResponse({"error": "Please sign in."}, status_code=401)
        return await call_next(request)


class OriginCheckMiddleware(BaseHTTPMiddleware):
    """Reject cross-site state-changing requests (basic CSRF defence)."""

    async def dispatch(self, request: Request, call_next):
        if request.method in {"POST", "PATCH", "PUT", "DELETE"}:
            origin = request.headers.get("origin")
            if origin:
                origin_host = urlsplit(origin).netloc
                request_host = request.headers.get("host", "")
                if origin_host and request_host and origin_host != request_host:
                    return JSONResponse(
                        {"error": "Cross-origin request blocked."}, status_code=403
                    )
        return await call_next(request)


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault(
            "Permissions-Policy", "camera=(), microphone=(), geolocation=()"
        )
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; connect-src 'self'; base-uri 'none'; "
            "form-action 'self'; frame-ancestors 'none'",
        )
        if request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        elif request.url.path.startswith("/static/"):
            response.headers.setdefault("Cache-Control", "public, max-age=3600")
        elif request.url.path in {"/", "/index.html"}:
            response.headers.setdefault("Cache-Control", "no-cache")
        if auth.COOKIE_SECURE or request.url.scheme == "https" or (
            request.headers.get("x-forwarded-proto", "").split(",")[0].strip()
            == "https"
        ):
            response.headers.setdefault(
                "Strict-Transport-Security", "max-age=31536000; includeSubDomains"
            )
        return response


# ---------------------------------------------------------------------------
# Static / health
# ---------------------------------------------------------------------------
async def homepage(_request: Request) -> Response:
    return FileResponse(WEB_DIR / "index.html", media_type="text/html")


async def health(_request: Request) -> JSONResponse:
    return JSONResponse({"status": "ok"})


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------
async def signup(request: Request) -> JSONResponse:
    ip = _client_ip(request)
    retry = auth.rate_limited(f"signup:{ip}", limit=10, window_seconds=3600)
    if retry is not None:
        return _error("Too many signup attempts. Try again later.", 429)

    try:
        payload = await request.json()
    except Exception:
        return _error("Invalid JSON body.", 400)
    payload = _parse_json_body(payload)
    if payload is None:
        return _error("Invalid request body.", 400)

    if not payload.get("accept_notice"):
        return _error(
            "Please confirm that you understand this is a pre-production demo.",
            400,
        )

    email = auth.clean_email(payload.get("email"))
    password = str(payload.get("password") or "")
    language = normalize_language(payload.get("preferred_language"))

    problem = auth.validate_email(email) or auth.validate_password(password)
    if problem:
        return _error(problem, 400)

    try:
        user = await run_in_threadpool(
            db.create_user, email, auth.hash_password(password), language
        )
    except db.DuplicateEmailError:
        return _error("An account with this email already exists.", 409)

    token = await run_in_threadpool(auth.create_session, user["id"])
    response = JSONResponse({"user": auth.public_user(user)})
    auth.set_session_cookie(response, token)
    auth.record_attempt(f"signup:{ip}")
    return response


async def login(request: Request) -> JSONResponse:
    ip = _client_ip(request)
    try:
        payload = await request.json()
    except Exception:
        return _error("Invalid JSON body.", 400)
    payload = _parse_json_body(payload)
    if payload is None:
        return _error("Invalid request body.", 400)

    email = auth.clean_email(payload.get("email"))
    password = str(payload.get("password") or "")
    key = f"login:{ip}:{email}"
    retry = auth.rate_limited(key, limit=10, window_seconds=300)
    if retry is not None:
        return _error("Too many login attempts. Try again in a few minutes.", 429)

    user = await run_in_threadpool(db.get_user_by_email, email)
    if user is None or not auth.verify_password(password, user["password_hash"]):
        auth.record_attempt(key)
        return _error("Email or password is incorrect.", 401)

    auth.clear_attempts(key)
    await run_in_threadpool(db.purge_expired_sessions, db.utc_now())
    token = await run_in_threadpool(auth.create_session, user["id"])
    response = JSONResponse({"user": auth.public_user(user)})
    auth.set_session_cookie(response, token)
    return response


async def logout(request: Request) -> JSONResponse:
    token = request.cookies.get(auth.SESSION_COOKIE)
    await run_in_threadpool(auth.logout, token)
    response = JSONResponse({"ok": True})
    auth.clear_session_cookie(response)
    return response


async def me(request: Request) -> JSONResponse:
    return JSONResponse({"user": auth.public_user(_user_of(request))})


async def update_me(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
    except Exception:
        return _error("Invalid JSON body.", 400)
    payload = _parse_json_body(payload)
    if payload is None:
        return _error("Invalid request body.", 400)

    language = payload.get("preferred_language")
    if language not in SUPPORTED_LANGUAGES:
        return _error(
            "Unsupported language. Choose one of: " + ", ".join(LANGUAGE_LABELS),
            400,
        )

    user = _user_of(request)
    await run_in_threadpool(db.set_preferred_language, user["id"], language)
    return JSONResponse(
        {"user": {"email": user["email"], "preferred_language": language}}
    )


# ---------------------------------------------------------------------------
# App state / documents
# ---------------------------------------------------------------------------
async def state(request: Request) -> JSONResponse:
    user = _user_of(request)
    backend_kind, backend_label = await run_in_threadpool(describe_backend)
    documents = [
        _public_doc(doc) for doc in await run_in_threadpool(list_documents, user["id"])
    ]
    return JSONResponse(
        {
            "documents": documents,
            "backend": {"kind": backend_kind, "label": backend_label},
            "stats": await run_in_threadpool(get_stats, user["id"]),
            "user": auth.public_user(user),
            "limits": {"max_documents": MAX_DOCUMENTS},
        }
    )


async def upload(request: Request) -> JSONResponse:
    user = _user_of(request)
    try:
        existing = await run_in_threadpool(count_documents, user["id"])
    except ValueError:
        return _error("Invalid session. Please sign in again.", 401)
    if existing >= MAX_DOCUMENTS:
        return _error(
            f"This demo allows up to {MAX_DOCUMENTS} documents per account. "
            "Remove one before uploading another.",
            403,
        )

    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > MAX_UPLOAD_BYTES + 1024 * 1024:
        return _error("File is larger than the 50 MB limit.", 413)

    try:
        form = await request.form()
    except Exception as exc:
        logger.warning("Could not parse upload form: %s", exc)
        return _error("Could not read the upload.", 400)

    uploaded = form.get("file")
    if not isinstance(uploaded, UploadFile):
        return _error("No PDF file was provided.", 400)

    try:
        data = await uploaded.read()
        if len(data) > MAX_UPLOAD_BYTES:
            return _error("File is larger than the 50 MB limit.", 413)
        meta, created = await run_in_threadpool(
            index_uploaded_pdf,
            user["id"],
            uploaded.filename or "document.pdf",
            data,
        )
        if created:
            invalidate_caches()
        return JSONResponse(
            {"document": _public_doc(meta), "created": bool(created)}
        )
    except ScannedPdfError as exc:
        return _error(str(exc), 422)
    except EmbeddingUnavailableError as exc:
        return _error(str(exc), 503)
    except ValueError as exc:
        return _error(str(exc), 400)
    except Exception:
        logger.exception("Upload/indexing failed")
        return _error("Indexing failed. Check the server log for details.", 500)


async def ask(request: Request) -> JSONResponse:
    user = _user_of(request)
    try:
        payload = await request.json()
    except Exception:
        return _error("Invalid JSON body.", 400)
    payload = _parse_json_body(payload)
    if payload is None:
        return _error("Invalid request body.", 400)

    question = str(payload.get("question", "")).strip()
    if not question:
        return _error("Please enter a question.", 400)
    if len(question) > 2000:
        return _error("Please keep questions under 2000 characters.", 400)

    raw_ids = payload.get("doc_ids")
    doc_ids: list[str] | None = None
    if raw_ids is not None:
        if not isinstance(raw_ids, list):
            return _error("doc_ids must be a list.", 400)
        doc_ids = [str(item) for item in raw_ids if isinstance(item, str)]
        if not doc_ids:
            return _error("Select at least one document.", 400)

    language = normalize_language(
        payload.get("language") or user.get("preferred_language")
    )

    try:
        result = await run_in_threadpool(
            answer_query,
            user["id"],
            question,
            doc_ids=doc_ids,
            language=language,
        )
        return JSONResponse(result.as_dict())
    except LLMUnavailableError as exc:
        return _error(str(exc), 503)
    except ValueError as exc:
        return _error(str(exc), 400)
    except Exception:
        logger.exception("Answer generation failed")
        return _error("The answer could not be generated. Check the server log.", 500)


async def summarize(request: Request) -> JSONResponse:
    user = _user_of(request)
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    payload = _parse_json_body(payload) or {}

    raw_ids = payload.get("doc_ids")
    doc_ids: list[str] | None = None
    if raw_ids is not None:
        if not isinstance(raw_ids, list):
            return _error("doc_ids must be a list.", 400)
        doc_ids = [str(item) for item in raw_ids if isinstance(item, str)]
        if not doc_ids:
            return _error("Select at least one document.", 400)

    language = normalize_language(
        payload.get("language") or user.get("preferred_language")
    )
    refresh = bool(payload.get("refresh"))

    if doc_ids is None:
        doc_ids = [
            doc["doc_id"]
            for doc in await run_in_threadpool(list_documents, user["id"])
        ]
        if not doc_ids:
            return _error("Upload at least one document first.", 400)

    scope_key = hashlib.sha256(
        ("|".join(sorted(doc_ids)) + "|" + language).encode("utf-8")
    ).hexdigest()

    if not refresh:
        cached = await run_in_threadpool(db.get_briefing, user["id"], scope_key)
        if cached:
            return JSONResponse({**cached, "cached": True})

    try:
        result = await run_in_threadpool(
            summarize_documents, user["id"], doc_ids, language
        )
        payload_out = {
            **result.as_dict(),
            "content": result.answer,
            "generated_at": db.utc_now(),
        }
        payload_out.pop("answer", None)
        await run_in_threadpool(db.save_briefing, user["id"], scope_key, payload_out)
        return JSONResponse({**payload_out, "cached": False})
    except LLMUnavailableError as exc:
        return _error(str(exc), 503)
    except ValueError as exc:
        return _error(str(exc), 400)
    except Exception:
        logger.exception("Briefing generation failed")
        return _error("The briefing could not be generated. Check the server log.", 500)


async def remove_document(request: Request) -> JSONResponse:
    user = _user_of(request)
    doc_id = request.path_params.get("doc_id", "")
    try:
        removed = await run_in_threadpool(delete_document, user["id"], doc_id)
        if removed:
            invalidate_caches()
            await run_in_threadpool(db.delete_briefings_for_user, user["id"])
        return JSONResponse({"deleted": bool(removed)})
    except ValueError as exc:
        return _error(str(exc), 400)
    except Exception:
        logger.exception("Document deletion failed")
        return _error("The document could not be removed. Try again.", 500)


routes = [
    Route("/", homepage),
    Route("/index.html", homepage),
    Route("/api/health", health, methods=["GET"]),
    Route("/api/auth/signup", signup, methods=["POST"]),
    Route("/api/auth/login", login, methods=["POST"]),
    Route("/api/auth/logout", logout, methods=["POST"]),
    Route("/api/auth/me", me, methods=["GET"]),
    Route("/api/auth/me", update_me, methods=["PATCH"]),
    Route("/api/state", state, methods=["GET"]),
    Route("/api/upload", upload, methods=["POST"]),
    Route("/api/ask", ask, methods=["POST"]),
    Route("/api/summarize", summarize, methods=["POST"]),
    Route("/api/documents/{doc_id}", remove_document, methods=["DELETE"]),
    Mount("/static", app=StaticFiles(directory=str(WEB_DIR)), name="static"),
]

app = Starlette(routes=routes)
app.add_middleware(AuthGateMiddleware)
app.add_middleware(OriginCheckMiddleware)
app.add_middleware(SecurityHeadersMiddleware)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "server:app",
        host=os.getenv("LEGAL_DECODE_HOST", "127.0.0.1"),
        port=int(os.getenv("LEGAL_DECODE_PORT", "8501")),
        log_level="info",
    )
