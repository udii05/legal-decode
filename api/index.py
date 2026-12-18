"""Vercel Python Function entrypoint.

Vercel serves this ASGI app for every request routed here by ``vercel.json``.
The actual Starlette application lives in ``server.py`` at the project root.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from server import app  # noqa: E402,F401
