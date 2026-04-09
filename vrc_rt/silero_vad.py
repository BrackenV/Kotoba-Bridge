"""Silero VAD wrapper for real-time mic speech gating."""

from __future__ import annotations

import os
from collections.abc import Callable

import numpy as np


class SileroVadGate:
    """
    Streaming-friendly speech gate using Silero probability + consecutive-frame smoothing.

    ``is_speech(chunk, rms)`` returns a stable boolean suitable for utterance segmentation.
    """

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        threshold: float = 0.55,
        start_consecutive: int = 3,
        end_consecutive: int = 5,
        min_rms_floor: float = 0.0,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.threshold = float(threshold)
        self.start_consecutive = max(1, int(start_consecutive))
        self.end_consecutive = max(1, int(end_consecutive))
        self.min_rms_floor = max(0.0, float(min_rms_floor))
        self._model = self._load_model()
        self._active = False
        self._speech_run = 0
        self._nonspeech_run = 0
        self._last_prob = 0.0

    @staticmethod
    def _load_model():
        """Load Silero model from torch hub (cached after first download)."""
        import torch

        model, _utils = torch.hub.load(
            "snakers4/silero-vad",
            "silero_vad",
            force_reload=False,
            trust_repo=True,
            skip_validation=True,
        )
        model.eval()
        return model

    @property
    def last_probability(self) -> float:
        """Most recent Silero speech probability in [0, 1]."""
        return self._last_prob

    def is_speech(self, chunk: np.ndarray, rms: float) -> bool:
        """
        Return smoothed speech activity for one 16 kHz mono chunk.

        Args:
            chunk: Float32 mono samples at 16 kHz.
            rms: RMS for the same chunk (used as optional low floor).
        """
        import torch

        x = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if x.size == 0:
            self._last_prob = 0.0
            self._step(False)
            return self._active
        with torch.no_grad():
            t = torch.from_numpy(x)
            prob = float(self._model(t, self.sample_rate).item())
        self._last_prob = prob
        frame_speech = prob >= self.threshold and float(rms) >= self.min_rms_floor
        self._step(frame_speech)
        return self._active

    def _step(self, frame_speech: bool) -> None:
        """Apply consecutive-frame start/end logic to reduce gate jitter."""
        if frame_speech:
            self._speech_run += 1
            self._nonspeech_run = 0
        else:
            self._speech_run = 0
            self._nonspeech_run += 1

        if self._active:
            if self._nonspeech_run >= self.end_consecutive:
                self._active = False
        else:
            if self._speech_run >= self.start_consecutive:
                self._active = True


def build_silero_vad_from_env_prefix(
    *,
    enabled_key: str,
    threshold_key: str,
    start_frames_key: str,
    end_frames_key: str,
    min_rms_floor_key: str,
    enabled_default: str = "1",
    threshold_default: str = "0.55",
    start_frames_default: str = "3",
    end_frames_default: str = "5",
    min_rms_floor_default: str = "0.0",
) -> Callable[[np.ndarray, float], bool] | None:
    """Build a Silero detector from the provided env-key mapping."""
    enabled = (os.getenv(enabled_key, enabled_default) or "").strip().lower() not in (
        "0",
        "false",
        "no",
        "",
    )
    if not enabled:
        return None
    gate = SileroVadGate(
        sample_rate=16000,
        threshold=float(os.getenv(threshold_key, threshold_default)),
        start_consecutive=int(os.getenv(start_frames_key, start_frames_default)),
        end_consecutive=int(os.getenv(end_frames_key, end_frames_default)),
        min_rms_floor=float(os.getenv(min_rms_floor_key, min_rms_floor_default)),
    )
    return gate.is_speech


def build_silero_vad_from_env() -> Callable[[np.ndarray, float], bool] | None:
    """
    Build a callable detector from env config; returns None if disabled.

    Env:
      USE_SILERO_VAD=1 (default on)
      MIC_VAD_THRESHOLD=0.55
      MIC_VAD_START_FRAMES=3
      MIC_VAD_END_FRAMES=5
      MIC_VAD_MIN_RMS_FLOOR=0.0
    """
    return build_silero_vad_from_env_prefix(
        enabled_key="USE_SILERO_VAD",
        threshold_key="MIC_VAD_THRESHOLD",
        start_frames_key="MIC_VAD_START_FRAMES",
        end_frames_key="MIC_VAD_END_FRAMES",
        min_rms_floor_key="MIC_VAD_MIN_RMS_FLOOR",
    )
