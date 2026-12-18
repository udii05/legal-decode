"""Language helpers for Legal Decode.

Supports English, Hindi and Bengali.  Detection is script-based: PDFs in Indian
languages either use Devanagari (Hindi) or Bengali script, and English uses the
Latin script.  This is deliberately dependency-free and works offline.
"""

from __future__ import annotations

import re

SUPPORTED_LANGUAGES = ("en", "hi", "bn")
DEFAULT_LANGUAGE = "en"

LANGUAGE_NAMES = {
    "en": "English",
    "hi": "Hindi (Devanagari script)",
    "bn": "Bengali (Bengali script)",
}

# Short labels for the UI language switch.
LANGUAGE_LABELS = {
    "en": "English",
    "hi": "हिंदी",
    "bn": "বাংলা",
}

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_BENGALI_RE = re.compile(r"[\u0980-\u09FF]")
_LATIN_RE = re.compile(r"[A-Za-z]")


def normalize_language(value: object, default: str = DEFAULT_LANGUAGE) -> str:
    """Return a supported language code, falling back to ``default``."""
    code = str(value or "").strip().lower()
    return code if code in SUPPORTED_LANGUAGES else default


def detect_language(text: str) -> str:
    """Detect the dominant language of a passage.

    Devanagari characters count towards Hindi, Bengali characters towards
    Bengali and Latin letters towards English.  A script must make up at least
    15% of all letters before it wins, which keeps short English boilerplate
    (page numbers, headers) from flipping the result.
    """
    text = text or ""
    devanagari = len(_DEVANAGARI_RE.findall(text))
    bengali = len(_BENGALI_RE.findall(text))
    latin = len(_LATIN_RE.findall(text))
    total = devanagari + bengali + latin
    if total == 0:
        return DEFAULT_LANGUAGE

    if devanagari and devanagari / total >= 0.15 and devanagari >= bengali:
        return "hi"
    if bengali and bengali / total >= 0.15:
        return "bn"
    return DEFAULT_LANGUAGE


def dominant_script(text: str) -> str:
    """Return the dominant script used by ``text``: latin, devanagari, bengali or unknown."""
    text = text or ""
    devanagari = len(_DEVANAGARI_RE.findall(text))
    bengali = len(_BENGALI_RE.findall(text))
    latin = len(_LATIN_RE.findall(text))
    total = devanagari + bengali + latin
    if total == 0:
        return "unknown"
    if devanagari and devanagari / total >= 0.2 and devanagari >= bengali:
        return "devanagari"
    if bengali and bengali / total >= 0.2:
        return "bengali"
    return "latin"


def language_name(code: str) -> str:
    return LANGUAGE_NAMES.get(normalize_language(code), LANGUAGE_NAMES[DEFAULT_LANGUAGE])
