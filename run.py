"""Start LawBot's Starlette server with Uvicorn."""

from __future__ import annotations

import os

import uvicorn


if __name__ == "__main__":
    uvicorn.run(
        "server:app",
        host=os.getenv("LAWBOT_HOST", "127.0.0.1"),
        port=int(os.getenv("LAWBOT_PORT", "8501")),
        log_level="info",
    )
