"""Test switches for speech-to-text: term list and extra filter phrases, re-read when their files change.

Everything here defaults to the original behaviour; set the STT_* values in .env to change it (see
.env.test.example).
"""
from __future__ import annotations

import logging
import os
import threading

from app.core.config import get_settings

log = logging.getLogger(__name__)
_lock = threading.Lock()
_cache: dict[str, tuple[float, list[str]]] = {}


def _lines(path: str) -> list[str]:
    if not path:
        return []
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return []
    with _lock:
        hit = _cache.get(path)
        if hit and hit[0] == mtime:
            return hit[1]
        try:
            with open(path, encoding="utf-8") as f:
                items = [" ".join(x.split()) for x in f.read().splitlines()]
        except OSError:
            return []
        items = [x for x in dict.fromkeys(items) if x and not x.startswith("#")]
        _cache[path] = (mtime, items)
        log.info("Loaded %d lines from %s", len(items), path)
        return items


def terms() -> list[str]:
    return _lines(get_settings().stt_terms_file)


def terms_text(max_chars: int = 600) -> str | None:
    """Comma-separated term list for Whisper (its prompt holds about 224 tokens, so keep it short)."""
    out, n = [], 0
    for t in terms():
        if n + len(t) + 2 > max_chars:
            break
        out.append(t)
        n += len(t) + 2
    return ", ".join(out) + "." if out else None


def extra_phrases() -> set[str]:
    return {x.lower().strip(" .!") for x in _lines(get_settings().stt_filter_file)}
