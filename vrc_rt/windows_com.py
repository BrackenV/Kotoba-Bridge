"""COM initialization for ``soundcard`` on worker threads (Windows)."""

from __future__ import annotations

import ctypes
import sys


def com_init_current_thread() -> bool:
    """
    Initialize COM on the calling thread for WASAPI / Media Foundation (``soundcard``).

    Returns:
        True if the caller must pair with ``com_uninit_current_thread`` in ``finally``.
    """
    if sys.platform != "win32":
        return False
    COINIT_MULTITHREADED = 0
    hr = int(ctypes.windll.ole32.CoInitializeEx(None, COINIT_MULTITHREADED))
    if hr in (0, 1):  # S_OK, S_FALSE
        return True
    err_u = hr & 0xFFFFFFFF
    if err_u == 0x80010106:  # RPC_E_CHANGED_MODE
        return False
    raise OSError(f"CoInitializeEx failed: 0x{err_u:08X}")


def com_uninit_current_thread() -> None:
    """Balance a successful ``CoInitializeEx`` on this thread."""
    if sys.platform != "win32":
        return
    ctypes.windll.ole32.CoUninitialize()
