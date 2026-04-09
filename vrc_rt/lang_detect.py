"""Optional language detection to avoid redundant English→English API calls on the game path."""

from __future__ import annotations

import os


def game_transcript_is_already_english(text: str) -> bool:
    """
    Return True when ``text`` is classified as English by ``langid``, so translation can be skipped.

    Very short strings are not classified (returns False) to avoid noisy mis-detections.
    Set ``GAME_LANGID_SKIP_ENGLISH=0`` to disable. Requires ``langid`` (see requirements).
    """
    if os.getenv("GAME_LANGID_SKIP_ENGLISH", "1").strip().lower() in (
        "0",
        "false",
        "no",
    ):
        return False
    raw = (os.getenv("GAME_LANGID_MIN_CHARS") or "12").strip()
    try:
        min_chars = max(3, int(raw))
    except ValueError:
        min_chars = 12
    s = (text or "").strip()
    if len(s) < min_chars:
        return False
    try:
        import langid  # type: ignore[import-untyped]
    except ImportError:
        return False
    lang, _ = langid.classify(s)
    return lang == "en"
