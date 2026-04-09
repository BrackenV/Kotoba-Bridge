"""
VRChat realtime translation (mic + optional screen loopback).

Implementation is organized under the ``vrc_rt`` package. Run this script from the ``OSC``
folder so imports resolve::

    python VRC_Realtime_Translation.py

Or::

    python -m vrc_rt.main

The mic voice-activity window opens automatically when PySide6 is installed. To disable::

    python VRC_Realtime_Translation.py --no-gui

Or set ``VRC_RT_GUI=0`` in ``.env``. Same console flow (Enter to start/stop).
"""

from __future__ import annotations

from vrc_rt.main import run

if __name__ == "__main__":
    run()
