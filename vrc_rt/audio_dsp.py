"""Resampling, WAV encoding for API upload, and soundcard warning filters."""

from __future__ import annotations

import io
import sys
import warnings
import wave

import numpy as np


def resample_mono_float32(
    samples: np.ndarray,
    orig_sr: int,
    target_sr: int = 16000,
) -> np.ndarray:
    """
    Convert multichannel or mono float audio to mono float32 at target_sr using linear interpolation.

    Whisper expects 16 kHz mono; system/loopback capture is often 48 kHz stereo.
    """
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim == 2:
        x = x.mean(axis=1)
    elif x.ndim != 1:
        x = x.flatten()
    if x.size == 0:
        return np.array([], dtype=np.float32)
    if orig_sr == target_sr:
        return x.astype(np.float32, copy=False)
    n_out = max(1, int(round(x.shape[0] * target_sr / float(orig_sr))))
    t_in = np.arange(len(x), dtype=np.float64)
    if n_out == 1:
        return np.array([float(x.mean())], dtype=np.float32)
    t_out = np.linspace(0.0, len(x) - 1, n_out, dtype=np.float64)
    return np.interp(t_out, t_in, x).astype(np.float32)


def mono_float32_to_wav_bytes(samples: np.ndarray, sample_rate: int = 16000) -> bytes:
    """
    Pack mono float32 audio (roughly -1..1) into a WAV (PCM s16le) for OpenAI transcription uploads.
    """
    x = np.asarray(samples, dtype=np.float32).reshape(-1)
    if x.size == 0:
        raise ValueError("Cannot encode empty audio to WAV")
    pcm = np.clip(x, -1.0, 1.0)
    int16 = (pcm * 32767.0).astype(np.int16, copy=False)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(int16.tobytes())
    return buf.getvalue()


def downsample_mono_to_target_float32(
    mono: np.ndarray,
    orig_sr: int,
    target_sr: int = 16000,
) -> np.ndarray:
    """
    Mono float samples: cheap paths to target_sr for real-time mic callback.

    48000→16000 is an exact 3:1 ratio; use triplet means (mild low-pass) instead of
    full interpolation — faster and Whisper still works well.
    """
    x = np.asarray(mono, dtype=np.float32)
    if x.size == 0:
        return x
    if orig_sr == target_sr:
        return x
    if orig_sr == 48000 and target_sr == 16000:
        n = (int(x.shape[0]) // 3) * 3
        if n <= 0:
            return np.array([], dtype=np.float32)
        return x[:n].reshape(-1, 3).mean(axis=1).astype(np.float32, copy=False)
    return resample_mono_float32(x, orig_sr, target_sr)


def silence_soundcard_discontinuity_warnings() -> None:
    """
    WASAPI loopback often raises harmless discontinuity warnings when the CPU
    is busy (Whisper, translation). They clutter stderr and garble terminal UX.
    """
    if sys.platform != "win32":
        return
    try:
        from soundcard.mediafoundation import SoundcardRuntimeWarning
    except ImportError:
        return
    warnings.filterwarnings(
        "ignore",
        category=SoundcardRuntimeWarning,
        message=r".*data discontinuity in recording.*",
    )


silence_soundcard_discontinuity_warnings()
