"""
VRChat realtime translation helpers (mic + optional WASAPI loopback).

Run the CLI via ``VRC_Realtime_Translation.py`` in the parent ``OSC`` folder, or::

    python -m vrc_rt.main
"""

from __future__ import annotations

from vrc_rt.audio_listener import AudioListener
from vrc_rt.deepgram_api import DeepgramHandler
from vrc_rt.osc_handler import OSCConnectionHandler
from vrc_rt.screen_audio import ScreenAudioListener
from vrc_rt.translator import Translator
from vrc_rt.utterance import UtteranceDetector
from vrc_rt.whisper_api import WhisperHandler

__all__ = [
    "AudioListener",
    "DeepgramHandler",
    "OSCConnectionHandler",
    "ScreenAudioListener",
    "Translator",
    "UtteranceDetector",
    "WhisperHandler",
]
