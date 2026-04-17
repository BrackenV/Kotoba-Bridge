"""Deepgram speech-to-text transcription for mic utterances."""

from __future__ import annotations

import os
import threading
from collections.abc import Callable

import numpy as np
from deepgram import DeepgramClient

from vrc_rt.audio_dsp import mono_float32_to_wav_bytes
from vrc_rt.logging_util import tprint
from vrc_rt.network_errors import is_likely_network_error


class DeepgramHandler:
    """Transcribes utterances via Deepgram's prerecorded audio API."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        language: str | None = None,
        network_error_callback: Callable[[], None] | None = None,
    ) -> None:
        key = (api_key or "").strip() or (os.getenv("DEEPGRAM_API_KEY") or "").strip()
        if not key:
            raise ValueError(
                "Deepgram API key is required for microphone transcription. "
                "Add it in the app UI and save, or set DEEPGRAM_API_KEY."
            )
        self._client = DeepgramClient(api_key=key)
        self._model = (
            (model or "").strip()
            or (os.getenv("DEEPGRAM_MODEL") or "").strip()
            or "nova-3"
        )
        self._language = (
            (language or "").strip()
            or (os.getenv("DEEPGRAM_LANGUAGE") or "").strip()
            or None
        )
        self._transcribe_lock = threading.Lock()
        self._network_error_callback = network_error_callback

    def transcribe(self, audio_16k_mono_float32: np.ndarray) -> str:
        """Transcribe one 16 kHz mono utterance and return a stripped transcript."""
        if audio_16k_mono_float32.size == 0:
            return ""
        wav_bytes = mono_float32_to_wav_bytes(audio_16k_mono_float32, 16000)
        kwargs: dict[str, object] = {
            "request": wav_bytes,
            "model": self._model,
            "smart_format": True,
        }
        if self._language:
            kwargs["language"] = self._language
        try:
            with self._transcribe_lock:
                result = self._client.listen.v1.media.transcribe_file(**kwargs)
        except Exception as e:
            if self._network_error_callback is not None and is_likely_network_error(e):
                try:
                    self._network_error_callback()
                except Exception:
                    pass
            tprint(f"[deepgram api] Transcription failed: {e}")
            raise
        try:
            text = result.results.channels[0].alternatives[0].transcript
        except Exception:
            return ""
        return (text or "").strip()
