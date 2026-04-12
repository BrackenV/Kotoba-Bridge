"""Mic voice-profile helpers: record-derived profile storage and per-block matching."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from vrc_rt.runtime_paths import app_runtime_dir


def profile_path() -> Path:
    """Return the JSON file path used for the saved mic voice profile."""
    return app_runtime_dir() / "voice_profile.json"


def _frame_signal(
    audio: np.ndarray, sample_rate: int, frame_ms: float = 30.0, hop_ms: float = 15.0
) -> list[np.ndarray]:
    """Split mono audio into overlapping frames for stable frequency-statistics."""
    frame = max(64, int(round(float(sample_rate) * frame_ms / 1000.0)))
    hop = max(32, int(round(float(sample_rate) * hop_ms / 1000.0)))
    if audio.size < frame:
        return [audio.astype(np.float32, copy=False)]
    out: list[np.ndarray] = []
    for i in range(0, max(1, int(audio.size) - frame + 1), hop):
        out.append(audio[i : i + frame].astype(np.float32, copy=False))
    return out


def _frame_centroid_and_peak(frame: np.ndarray, sample_rate: int) -> tuple[float, float] | None:
    """
    Return ``(spectral_centroid_hz, dominant_peak_hz)`` for one frame.

    Uses only 70-4000 Hz to reduce low-frequency rumble and high-frequency hiss impact.
    """
    if not frame.size:
        return None
    window = np.hanning(frame.size).astype(np.float32, copy=False)
    spec = np.abs(np.fft.rfft(frame * window))
    freqs = np.fft.rfftfreq(frame.size, 1.0 / float(sample_rate))
    band = (freqs >= 70.0) & (freqs <= 4000.0)
    if not np.any(band):
        return None
    mag = spec[band]
    f = freqs[band]
    total = float(np.sum(mag))
    if total <= 1e-9:
        return None
    centroid = float(np.sum(f * mag) / total)
    peak = float(f[int(np.argmax(mag))])
    return centroid, peak


def build_profile_from_audio(audio: np.ndarray, sample_rate: int) -> dict[str, float]:
    """
    Build a profile from calibration audio.

    Raises ``ValueError`` when the clip does not contain enough voiced energy/features.
    """
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if not x.size:
        raise ValueError("No audio captured.")
    frames = _frame_signal(x, sample_rate)
    cents: list[float] = []
    peaks: list[float] = []
    rms_vals: list[float] = []
    for fr in frames:
        rms = float(np.sqrt(np.mean(fr * fr))) if fr.size else 0.0
        if rms < 0.004:
            continue
        fp = _frame_centroid_and_peak(fr, sample_rate)
        if fp is None:
            continue
        c, p = fp
        cents.append(c)
        peaks.append(p)
        rms_vals.append(rms)
    if len(cents) < 8:
        raise ValueError(
            "Profile capture had too little clear voice. Speak closer/louder and try again."
        )
    return {
        "sample_rate": float(sample_rate),
        "centroid_mean_hz": float(np.mean(cents)),
        "centroid_std_hz": float(np.std(cents)),
        "peak_mean_hz": float(np.mean(peaks)),
        "peak_std_hz": float(np.std(peaks)),
        "rms_mean": float(np.mean(rms_vals)),
        "frames_used": float(len(cents)),
    }


def save_profile(profile: dict[str, float]) -> None:
    """Persist the mic voice profile to JSON for future sessions."""
    p = profile_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(profile, indent=2), encoding="utf-8")


def load_profile() -> dict[str, float] | None:
    """Load the saved mic voice profile JSON (None if unavailable/invalid)."""
    p = profile_path()
    if not p.exists():
        return None
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return None
        need = (
            "centroid_mean_hz",
            "centroid_std_hz",
            "peak_mean_hz",
            "peak_std_hz",
        )
        for k in need:
            if k not in raw:
                return None
        return {str(k): float(v) for k, v in raw.items() if isinstance(v, (int, float))}
    except Exception:
        return None


def block_matches_profile(
    chunk: np.ndarray,
    sample_rate: int,
    profile: dict[str, float],
    *,
    strictness: float = 1.0,
) -> bool:
    """
    Return True if the block frequency signature looks close to the saved profile.

    ``strictness`` higher => wider acceptance range (more permissive).
    """
    fp = _frame_centroid_and_peak(np.asarray(chunk, dtype=np.float32), sample_rate)
    if fp is None:
        return False
    c, p = fp
    s = max(0.25, float(strictness))
    cm = float(profile.get("centroid_mean_hz", 0.0))
    cs = max(35.0, float(profile.get("centroid_std_hz", 0.0)) * s)
    pm = float(profile.get("peak_mean_hz", 0.0))
    ps = max(45.0, float(profile.get("peak_std_hz", 0.0)) * s)
    return abs(c - cm) <= cs and abs(p - pm) <= ps
