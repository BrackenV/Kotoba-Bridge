"""Microphone capture with RMS-based voice activity."""

from __future__ import annotations

import threading
from collections.abc import Callable

import numpy as np
import sounddevice as sd

from vrc_rt.audio_dsp import downsample_mono_to_target_float32
from vrc_rt.devices import (
    input_device_host_api_is_wasapi,
    normalize_input_device_index,
    stream_samplerate_candidates,
    wasapi_input_extra_settings,
)
from vrc_rt.logging_util import tprint, verbose_audio_debug
from vrc_rt.voice_profile import block_matches_profile


class AudioListener:
    """
    Captures microphone audio in fixed-size blocks. Each block updates voice activity
    via RMS compared to ``voice_rms_threshold`` (float32 samples, roughly -1..1).
    """

    def __init__(
        self,
        voice_rms_threshold: float = 0.02,
        *,
        input_device: int | None = None,
        channels: int = 1,
        voice_profile: dict[str, float] | None = None,
        use_voice_profile_filter: bool = False,
        voice_profile_strictness: float = 1.0,
        voice_activity_detector: Callable[[np.ndarray, float], bool] | None = None,
    ) -> None:
        """
        Args:
            voice_rms_threshold: RMS gate for voice vs silence.
            input_device: ``sounddevice`` host API device index, or ``None`` for host default.
            channels: Capture channel count (1 = mono; some headsets need 2 — then downmixed).
            voice_profile: Optional calibrated profile for additional speaker-frequency gating.
            use_voice_profile_filter: When True, ``is_voice`` must match both RMS and profile.
            voice_profile_strictness: Profile tolerance multiplier (>1 is more permissive).
            voice_activity_detector: Optional speech detector callable ``(chunk, rms) -> bool``.
                When provided, it is used as the primary speech gate instead of RMS thresholding.
        """
        self.sample_rate = 16000
        self.channels = max(1, channels)
        self.input_device = input_device
        self.block_ms = 30
        self.block_size = int(self.sample_rate * self.block_ms / 1000)
        self.dtype = np.float32
        self.audio_buffer: list[np.ndarray] = []
        self._voice_flags: list[bool] = []
        self._buffer_lock = threading.Lock()
        self.audio_stream: sd.InputStream | None = None
        self.audio_stream_stopped: bool = False
        self.voice_rms_threshold = voice_rms_threshold
        self._last_rms: float = 0.0
        self._voice_active: bool = False
        self._capture_sample_rate: int = self.sample_rate
        self._voice_profile = voice_profile
        self._use_voice_profile_filter = bool(use_voice_profile_filter and voice_profile is not None)
        self._voice_profile_strictness = max(0.25, float(voice_profile_strictness))
        self._voice_activity_detector = voice_activity_detector

    def record_microphone(self) -> None:
        """Open the mic and start the stream; callbacks run until stop_audio()."""
        with self._buffer_lock:
            self.audio_buffer.clear()
            self._voice_flags.clear()
        self._last_rms = 0.0
        self._voice_active = False
        self.audio_stream_stopped = False

        dev = normalize_input_device_index(self.input_device)
        ch_req = self.channels
        attempts: list[tuple[int | None, int, str]] = []
        if dev is not None:
            attempts.append((dev, ch_req, f"device {dev}, {ch_req} ch"))
            if ch_req != 1:
                attempts.append((dev, 1, f"device {dev}, 1 ch"))
        attempts.append((None, ch_req, f"default input, {ch_req} ch"))
        if ch_req != 1:
            attempts.append((None, 1, "default input, 1 ch"))

        wasapi_ex = wasapi_input_extra_settings()
        last_err: Exception | None = None
        for d, ch, label in attempts:
            for capture_sr in stream_samplerate_candidates(d):
                blocksize = max(1, int(round(capture_sr * self.block_ms / 1000.0)))
                kw: dict = dict(
                    samplerate=capture_sr,
                    blocksize=blocksize,
                    channels=ch,
                    dtype=self.dtype,
                    callback=self._audio_callback,
                )
                if d is not None:
                    kw["device"] = d
                if wasapi_ex is not None and input_device_host_api_is_wasapi(d):
                    kw["extra_settings"] = wasapi_ex
                try:
                    self._capture_sample_rate = capture_sr
                    stream = sd.InputStream(**kw)
                    stream.start()
                    self.audio_stream = stream
                    self.channels = ch
                    if capture_sr != self.sample_rate and verbose_audio_debug():
                        tprint(
                            f"[mic] Opened {label} @ {capture_sr} Hz "
                            f"(internal {self.sample_rate} Hz for speech)."
                        )
                    try:
                        dname = (
                            str(sd.query_devices(d)["name"]).lower() if d is not None else ""
                        )
                        if verbose_audio_debug() and (
                            "oculus" in dname or "oculusvad" in dname
                        ):
                            tprint(
                                "[mic] If your voice stays silent here, try index 126 "
                                "(WDM-KS 'OCULUSVAD Wave Microphone') or MME index 1 from the list."
                            )
                    except Exception:
                        pass
                    return
                except sd.PortAudioError as e:
                    last_err = e
                    continue

        tprint(
            "[mic] Could not open any microphone. Check MIC_DEVICE_INDEX / MIC_CHANNELS, "
            "or pick another index from the list (try the line with your headset on **WASAPI**)."
        )
        if last_err is not None:
            raise last_err
        raise RuntimeError("PortAudio failed to open input stream.")

    def stop_microphone(self) -> None:
        """Stop capture and release the device."""
        if self.audio_stream is not None:
            self.audio_stream.stop()
            self.audio_stream.close()
            self.audio_stream = None
            self.audio_stream_stopped = True
        print("Microphone stopped")

    def _audio_callback(self, indata, frames, time_info, status) -> None:
        """Append one block; refresh RMS and voice-active flag for this block."""
        if status and verbose_audio_debug():
            print(status)
        raw = np.array(indata, dtype=self.dtype, copy=True)
        if raw.ndim == 2 and raw.shape[1] > 1:
            chunk = raw.mean(axis=1).astype(self.dtype, copy=False)
        else:
            chunk = raw.flatten()
        if self._capture_sample_rate != self.sample_rate:
            chunk = downsample_mono_to_target_float32(
                chunk, self._capture_sample_rate, self.sample_rate
            )
        if chunk.size:
            self._last_rms = float(np.sqrt(np.mean(chunk * chunk)))
        else:
            self._last_rms = 0.0
        is_voice_base = self._last_rms >= self.voice_rms_threshold
        if self._voice_activity_detector is not None:
            try:
                is_voice_base = bool(self._voice_activity_detector(chunk, self._last_rms))
            except Exception:
                is_voice_base = self._last_rms >= self.voice_rms_threshold
        if is_voice_base and self._use_voice_profile_filter and self._voice_profile is not None:
            is_voice = block_matches_profile(
                chunk,
                self.sample_rate,
                self._voice_profile,
                strictness=self._voice_profile_strictness,
            )
        else:
            is_voice = is_voice_base
        self._voice_active = is_voice
        with self._buffer_lock:
            self.audio_buffer.append(chunk)
            self._voice_flags.append(is_voice)

    def last_block_rms(self) -> float:
        """RMS of the most recent block (0 if none yet); useful for tuning the threshold."""
        return self._last_rms

    def is_speaking(self) -> bool:
        """Whether the latest block passed the active speech gate (and profile filter if enabled)."""
        return self._voice_active

    def consume_blocks_from(self, start_index: int) -> tuple[list[tuple[np.ndarray, bool]], int]:
        """
        Return new (chunk, is_voice) pairs since start_index, and the new read index.

        Safe to call from a background thread while the callback appends.
        """
        with self._buffer_lock:
            n = len(self.audio_buffer)
            chunks = self.audio_buffer[start_index:n]
            flags = self._voice_flags[start_index:n]
        pairs = [(c, f) for c, f in zip(chunks, flags)]
        return pairs, n
