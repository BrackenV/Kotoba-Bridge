"""WASAPI loopback capture via ``soundcard`` (Windows)."""

from __future__ import annotations

import os
import sys
import threading
import traceback
from collections.abc import Callable

import numpy as np

from vrc_rt.audio_dsp import resample_mono_float32
from vrc_rt.logging_util import print_lock, tprint, verbose_audio_debug
from vrc_rt.windows_com import com_init_current_thread, com_uninit_current_thread


class ScreenAudioListener:
    """
    Captures the mixed **speaker output** (what you hear in Windows: VRChat, game, browser)
    using **WASAPI loopback** via the ``soundcard`` library.

    This is not an input device or Stereo Mix — it taps the digital stream going to your
    default (or chosen) playback device.

    Voice vs silence uses **RMS** on each resampled mono block: ``rms >= voice_rms_threshold``
    (see ``SCREEN_AUDIO_VOICE_THRESHOLD`` in ``main``, default 0.012).
    """

    def __init__(
        self,
        *,
        host_sample_rate: int | None = None,
        voice_rms_threshold: float = 0.015,
        block_ms: float = 30.0,
        speaker_name_hint: str | None = None,
        voice_activity_detector: Callable[[np.ndarray, float], bool] | None = None,
    ) -> None:
        self._host_sr = int(
            host_sample_rate
            or float(os.getenv("SCREEN_AUDIO_HOST_SR", "48000"))
        )
        self.sample_rate = 16000
        self.block_ms = block_ms
        self.voice_rms_threshold = voice_rms_threshold
        self._speaker_hint = speaker_name_hint
        self.audio_buffer: list[np.ndarray] = []
        self._voice_flags: list[bool] = []
        self._buffer_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.audio_stream_stopped: bool = False
        self._last_rms: float = 0.0
        self._voice_activity_detector = voice_activity_detector

    def last_block_rms(self) -> float:
        """RMS of the latest loopback block at 16 kHz mono (~0 if silent or not started)."""
        return self._last_rms

    def record_loopback(self) -> None:
        """Start a background thread that records WASAPI loopback until ``stop_loopback``."""
        if sys.platform != "win32":
            raise RuntimeError(
                "Screen/speaker loopback is implemented for Windows only "
                "(soundcard WASAPI). Use Linux/macOS loopback tools or a virtual cable."
            )
        try:
            import soundcard as sc  # noqa: F401
        except ImportError as e:
            raise RuntimeError(
                'Install the soundcard package: pip install soundcard'
            ) from e
        with self._buffer_lock:
            self.audio_buffer.clear()
            self._voice_flags.clear()
        self._stop.clear()
        self.audio_stream_stopped = False
        self._thread = threading.Thread(
            target=self._capture_loop,
            name="wasapi-loopback",
            daemon=True,
        )
        self._thread.start()

    def stop_loopback(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=15.0)
            self._thread = None
        self.audio_stream_stopped = True
        print("Screen/speaker capture stopped")

    def _capture_loop(self) -> None:
        """Blocking record loop on a worker thread (soundcard uses pull-based reads)."""
        com_inited = com_init_current_thread()
        try:
            import soundcard as sc

            try:
                if self._speaker_hint:
                    speaker = sc.get_speaker(self._speaker_hint)
                else:
                    speaker = sc.default_speaker()
                mic = sc.get_microphone(speaker.name, include_loopback=True)
            except Exception as e:
                tprint(f"[screen-audio] Failed to open WASAPI loopback: {e}")
                with print_lock:
                    traceback.print_exc()
                return

            if verbose_audio_debug():
                tprint(f"[screen-audio] Tapping playback device (loopback): {speaker.name!r}")
            if (
                verbose_audio_debug()
                and self._speaker_hint is None
                and (
                    "streaming" in speaker.name.lower() or "steam" in speaker.name.lower()
                )
            ):
                tprint(
                    "[screen-audio] This default output often mirrors VR/desktop audio — "
                    "set GAME_AUDIO_SPEAKER_HINT in .env to your real speakers "
                    "(e.g. Headphones (Oculus Virtual Audio Device)) so mic vs loopback are clearer."
                )
            nchan = max(2, int(mic.channels))
            numframes = max(1, int(round(self._host_sr * self.block_ms / 1000.0)))
            try:
                with mic.recorder(samplerate=self._host_sr, channels=nchan) as recorder:
                    while not self._stop.is_set():
                        data = recorder.record(numframes=numframes)
                        if data.size == 0:
                            continue
                        mono16k = resample_mono_float32(data, self._host_sr, self.sample_rate)
                        if mono16k.size:
                            rms = float(np.sqrt(np.mean(mono16k * mono16k)))
                        else:
                            rms = 0.0
                        self._last_rms = rms
                        is_voice = rms >= self.voice_rms_threshold
                        if self._voice_activity_detector is not None:
                            try:
                                is_voice = bool(self._voice_activity_detector(mono16k, rms))
                            except Exception:
                                is_voice = rms >= self.voice_rms_threshold
                        with self._buffer_lock:
                            self.audio_buffer.append(mono16k)
                            self._voice_flags.append(is_voice)
            except Exception as e:
                tprint(f"[screen-audio] Capture error: {e}")
                with print_lock:
                    traceback.print_exc()
        finally:
            if com_inited:
                com_uninit_current_thread()

    def consume_blocks_from(self, start_index: int) -> tuple[list[tuple[np.ndarray, bool]], int]:
        with self._buffer_lock:
            n = len(self.audio_buffer)
            chunks = self.audio_buffer[start_index:n]
            flags = self._voice_flags[start_index:n]
        pairs = [(c, f) for c, f in zip(chunks, flags)]
        return pairs, n
