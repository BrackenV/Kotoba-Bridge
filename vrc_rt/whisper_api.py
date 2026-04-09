"""OpenAI speech-to-text transcription (cloud)."""

from __future__ import annotations

import io
import os
import threading

import numpy as np
import openai

from vrc_rt.audio_dsp import mono_float32_to_wav_bytes
from vrc_rt.logging_util import tprint


class WhisperHandler:
    """Transcribes utterances via OpenAI's speech-to-text API (no local Whisper model)."""

    def __init__(
        self,
        *,
        client: openai.OpenAI | None = None,
        api_key: str | None = None,
        api_model: str | None = None,
        language: str | None = None,
    ) -> None:
        """
        Args:
            client: Optional shared ``OpenAI`` client; otherwise created using ``OPENAI_API_KEY``.
            api_model: Transcription model id (default ``whisper-1`` or ``WHISPER_API_MODEL``).
        """
        key = (api_key or "").strip()
        if not key:
            key = (os.getenv("OPENAI_API_KEY") or "").strip()
        if not key and client is None:
            raise ValueError(
                "OpenAI API key is required for cloud transcription. "
                "Add it in the app UI (OpenAI tab) and save."
            )
        self._client = client or openai.OpenAI(api_key=key)
        self._model = (
            (api_model or os.getenv("WHISPER_API_MODEL") or "whisper-1").strip()
        )
        self._language = ((language or "").strip() or (os.getenv("WHISPER_API_LANGUAGE") or "").strip() or None)
        self._transcribe_lock = threading.Lock()

    def transcribe(self, audio_16k_mono_float32: np.ndarray) -> str:
        """
        Transcribe a single utterance (float32 mono, 16 kHz) via the OpenAI API.

        Returns stripped text, or empty string if the segment is too short / silent.
        """
        if audio_16k_mono_float32.size == 0:
            return ""
        wav_bytes = mono_float32_to_wav_bytes(audio_16k_mono_float32, 16000)
        upload = io.BytesIO(wav_bytes)
        upload.name = "utterance.wav"
        kwargs: dict = {"model": self._model, "file": upload}
        if self._language:
            kwargs["language"] = self._language
        try:
            with self._transcribe_lock:
                result = self._client.audio.transcriptions.create(**kwargs)
        except openai.APIError as e:
            tprint(f"[whisper api] Transcription failed: {e}")
            raise
        text = getattr(result, "text", None)
        if text is None and isinstance(result, str):
            return result.strip()
        return (text or "").strip()
