"""Start Legal Decode's Starlette server with Uvicorn (local development)."""

from __future__ import annotations

import os

import uvicorn


if __name__ == "__main__":
    uvicorn.run(
        "server:app",
        host=os.getenv("LEGAL_DECODE_HOST", "127.0.0.1"),
        port=int(os.getenv("LEGAL_DECODE_PORT", "8501")),
        log_level="info",
    )
