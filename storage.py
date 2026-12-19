"""Object storage for Legal Decode.

Production uses a private Vercel Blob store (``BLOB_READ_WRITE_TOKEN`` or the
Vercel OIDC credentials that Vercel injects into the project).  Local
development without Vercel credentials falls back to a directory on disk, and
the test-suite swaps in an in-memory store.

Every piece of persisted application state (accounts, sessions, vault metadata,
chunks with embeddings, cached briefings) goes through this small interface:

    get_bytes(pathname) -> bytes | None
    put_bytes(pathname, data, content_type="application/octet-stream")
    delete(pathnames)
    list(prefix="") -> list[str]
"""

from __future__ import annotations

import os
import threading
import urllib.parse
from pathlib import Path
from typing import Protocol


class BlobStore(Protocol):
    def get_bytes(self, pathname: str) -> bytes | None: ...

    def put_bytes(
        self, pathname: str, data: bytes, content_type: str = "application/octet-stream"
    ) -> None: ...

    def delete(self, pathnames: list[str]) -> None: ...

    def list(self, prefix: str = "") -> list[str]: ...


def _clean_pathname(pathname: str) -> str:
    pathname = str(pathname or "").strip().lstrip("/")
    if not pathname or "\\" in pathname:
        raise ValueError(f"Invalid blob pathname: {pathname!r}")
    parts = pathname.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError(f"Invalid blob pathname: {pathname!r}")
    return pathname


class LocalBlobStore:
    """Filesystem-backed store for local development (no Vercel required)."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def _path(self, pathname: str) -> Path:
        pathname = _clean_pathname(pathname)
        target = (self.root / pathname).resolve()
        root = self.root.resolve()
        if root != target and root not in target.parents:
            raise ValueError(f"Invalid blob pathname: {pathname!r}")
        return target

    def get_bytes(self, pathname: str) -> bytes | None:
        target = self._path(pathname)
        if not target.is_file():
            return None
        return target.read_bytes()

    def put_bytes(
        self, pathname: str, data: bytes, content_type: str = "application/octet-stream"
    ) -> None:
        target = self._path(pathname)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    def delete(self, pathnames: list[str]) -> None:
        for pathname in pathnames:
            target = self._path(pathname)
            if target.is_file():
                target.unlink()

    def list(self, prefix: str = "") -> list[str]:
        if not self.root.is_dir():
            return []
        found: list[str] = []
        for target in self.root.rglob("*"):
            if not target.is_file():
                continue
            pathname = target.relative_to(self.root).as_posix()
            if pathname.startswith(prefix):
                found.append(pathname)
        return sorted(found)


class InMemoryBlobStore:
    """Dictionary-backed store used by the offline test suite."""

    def __init__(self) -> None:
        self._data: dict[str, bytes] = {}
        self._lock = threading.RLock()

    def get_bytes(self, pathname: str) -> bytes | None:
        with self._lock:
            return self._data.get(_clean_pathname(pathname))

    def put_bytes(
        self, pathname: str, data: bytes, content_type: str = "application/octet-stream"
    ) -> None:
        with self._lock:
            self._data[_clean_pathname(pathname)] = bytes(data)

    def delete(self, pathnames: list[str]) -> None:
        with self._lock:
            for pathname in pathnames:
                self._data.pop(_clean_pathname(pathname), None)

    def list(self, prefix: str = "") -> list[str]:
        with self._lock:
            return sorted(
                pathname for pathname in self._data if pathname.startswith(prefix)
            )


class VercelBlobStore:
    """Private Vercel Blob store accessed through the Python SDK.

    Reads always use a consistent (origin) read: Vercel's CDN may serve the
    previous version of an overwritten blob for up to 60 seconds, and this app
    stores mutable state (accounts, sessions, cached briefings) in Blob.  The
    JS SDK exposes ``useCache: false`` for this; the Python SDK does not yet,
    so we pass a delivery URL with the same ``cache=0`` query parameter that
    the JS SDK appends, which bypasses the CDN and reads from origin storage.
    """

    def __init__(self) -> None:
        from vercel.blob import sync as vercel_blob

        self._blob = vercel_blob
        self._store_key = self._resolve_store_key()
        if os.getenv("BLOB_READ_WRITE_TOKEN"):
            # The SDK prefers VERCEL_OIDC_TOKEN when both exist, but a dev OIDC
            # token pulled into .env.local expires quickly. Prefer the
            # long-lived read-write token when it is configured.
            os.environ.pop("VERCEL_OIDC_TOKEN", None)

    @staticmethod
    def _resolve_store_key() -> str:
        store_id = (os.getenv("BLOB_STORE_ID") or "").strip()
        if not store_id:
            token = (
                os.getenv("BLOB_READ_WRITE_TOKEN")
                or os.getenv("VERCEL_BLOB_READ_WRITE_TOKEN")
                or ""
            )
            if token.startswith("vercel_blob_rw_"):
                store_id = token[len("vercel_blob_rw_") :].split("_", 1)[0]
        return store_id.removeprefix("store_").lower()

    def _delivery_url(self, pathname: str) -> str | None:
        if not self._store_key:
            return None
        quoted = "/".join(
            urllib.parse.quote(part, safe="") for part in pathname.split("/")
        )
        return f"https://{self._store_key}.private.blob.vercel-storage.com/{quoted}"

    def get_bytes(self, pathname: str) -> bytes | None:
        pathname = _clean_pathname(pathname)
        url = self._delivery_url(pathname)
        try:
            if url:
                result = self._blob.get_blob(f"{url}?cache=0", access="private")
            else:
                result = self._blob.get_blob(pathname, access="private")
        except FileNotFoundError:
            return None
        body = result.body
        return body if isinstance(body, (bytes, bytearray)) else bytes(body)

    def put_bytes(
        self, pathname: str, data: bytes, content_type: str = "application/octet-stream"
    ) -> None:
        self._blob.put_blob(
            _clean_pathname(pathname),
            bytes(data),
            access="private",
            content_type=content_type,
            add_random_suffix=False,
            allow_overwrite=True,
        )

    def delete(self, pathnames: list[str]) -> None:
        clean = [_clean_pathname(pathname) for pathname in pathnames]
        if clean:
            self._blob.delete_blob(clean)

    def list(self, prefix: str = "") -> list[str]:
        return [
            item.pathname
            for item in self._blob.query_blobs(prefix=prefix or None)
        ]


_store: BlobStore | None = None
_store_lock = threading.Lock()


def _vercel_blob_available() -> bool:
    if os.getenv("BLOB_READ_WRITE_TOKEN") or os.getenv("VERCEL_BLOB_READ_WRITE_TOKEN"):
        return True
    return bool(os.getenv("VERCEL_OIDC_TOKEN") and os.getenv("BLOB_STORE_ID"))


def get_store() -> BlobStore:
    global _store
    if _store is not None:
        return _store
    with _store_lock:
        if _store is None:
            mode = os.getenv("LEGAL_DECODE_STORAGE", "").strip().lower()
            if mode == "vercel" or (mode != "local" and _vercel_blob_available()):
                _store = VercelBlobStore()
            else:
                base = Path(
                    os.getenv(
                        "LEGAL_DECODE_DATA_DIR",
                        str(Path(__file__).resolve().parent / "data"),
                    )
                )
                _store = LocalBlobStore(base / "blobstore")
    return _store


def set_store(store: BlobStore | None) -> None:
    """Replace the active store (used by tests)."""
    global _store
    with _store_lock:
        _store = store


def get_json(pathname: str) -> dict | None:
    import json

    raw = get_store().get_bytes(pathname)
    if raw is None:
        return None
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def put_json(pathname: str, payload: dict) -> None:
    import json

    get_store().put_bytes(
        pathname,
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
        content_type="application/json",
    )
