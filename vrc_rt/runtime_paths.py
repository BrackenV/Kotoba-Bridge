"""Helpers for locating the app's writable runtime directory."""

from __future__ import annotations

import sys
from pathlib import Path


def app_runtime_dir() -> Path:
    """
    Return the directory that should hold writable runtime files.

    In development, this is the project root. In a packaged executable, this is the
    folder containing the executable so JSON config/profile files live beside it.
    """
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent
