"""Thread-safe printing and optional verbose audio logging."""

from __future__ import annotations

import os
import threading

print_lock = threading.Lock()


def verbose_audio_debug() -> bool:
    """
    Opt-in noisy logs: RMS traces, PortAudio status lines, extra mic/screen hints.

    Default **off** so the terminal stays readable. Set ``VERBOSE_AUDIO_DEBUG=1`` in .env
    together with ``MIC_DEBUG_RMS`` / ``SCREEN_DEBUG_RMS`` if you need to tune levels.
    """
    return os.getenv("VERBOSE_AUDIO_DEBUG", "").strip().lower() in ("1", "true", "yes")


def tprint(*args: object, **kwargs: object) -> None:
    """Thread-safe print with flush so lines stay readable."""
    with print_lock:
        kwargs.setdefault("flush", True)
        print(*args, **kwargs)
