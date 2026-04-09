"""Buffer audio blocks until an utterance ends (silence after speech)."""

from __future__ import annotations

import numpy as np


class UtteranceDetector:
    """
    Buffers audio until the user finishes a phrase: speech, then enough consecutive
    quiet time (``end_silence_ms``). Returns one concatenated segment per finished
    utterance for transcription.

    If ``max_utterance_ms`` is set, a segment is also emitted when pending audio
    reaches that duration even without silence. That avoids never finishing an
    utterance when room noise keeps the voice gate continuously "on" (common on
    desktop mics), which would otherwise only flush on shutdown.
    """

    def __init__(
        self,
        sample_rate: int,
        end_silence_ms: float = 450.0,
        min_speech_ms: float = 200.0,
        max_utterance_ms: float | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.end_silence_ms = end_silence_ms
        self.min_speech_ms = min_speech_ms
        self._max_utterance_ms = max_utterance_ms
        self._pending: list[np.ndarray] = []
        self._had_speech_in_utterance = False
        self._silence_ms_accum = 0.0

    def _block_duration_ms(self, chunk: np.ndarray) -> float:
        return 1000.0 * float(chunk.size) / float(self.sample_rate)

    def _pending_duration_ms(self) -> float:
        """Total duration of buffered audio for the current utterance."""
        if not self._pending:
            return 0.0
        samples = sum(int(c.size) for c in self._pending)
        return 1000.0 * float(samples) / float(self.sample_rate)

    def _emit_if_max_utterance(self) -> np.ndarray | None:
        """
        If pending audio exceeds ``max_utterance_ms``, finalize and return it.

        Resets internal state like a normal utterance end.
        """
        if self._max_utterance_ms is None or not self._had_speech_in_utterance:
            return None
        pending_ms = self._pending_duration_ms()
        if pending_ms < self._max_utterance_ms:
            return None
        if pending_ms < self.min_speech_ms:
            return None
        audio = np.concatenate(self._pending).astype(np.float32, copy=False)
        self._pending.clear()
        self._had_speech_in_utterance = False
        self._silence_ms_accum = 0.0
        return audio

    def feed(self, chunk: np.ndarray, is_voice: bool) -> np.ndarray | None:
        """
        Feed one captured block. Returns float32 mono audio when the utterance is
        complete (silence after speech), otherwise None.
        """
        block_ms = self._block_duration_ms(chunk)

        if is_voice:
            self._pending.append(chunk)
            self._had_speech_in_utterance = True
            self._silence_ms_accum = 0.0
            forced = self._emit_if_max_utterance()
            if forced is not None:
                return forced
            return None

        if self._had_speech_in_utterance:
            self._pending.append(chunk)
            self._silence_ms_accum += block_ms
            forced = self._emit_if_max_utterance()
            if forced is not None:
                return forced
            if self._silence_ms_accum >= self.end_silence_ms:
                audio = np.concatenate(self._pending).astype(np.float32, copy=False)
                duration_ms = 1000.0 * float(audio.size) / float(self.sample_rate)
                self._pending.clear()
                self._had_speech_in_utterance = False
                self._silence_ms_accum = 0.0
                if duration_ms >= self.min_speech_ms:
                    return audio
        return None

    def flush(self) -> np.ndarray | None:
        if not self._had_speech_in_utterance or not self._pending:
            self._pending.clear()
            self._had_speech_in_utterance = False
            self._silence_ms_accum = 0.0
            return None
        audio = np.concatenate(self._pending).astype(np.float32, copy=False)
        duration_ms = 1000.0 * float(audio.size) / float(self.sample_rate)
        self._pending.clear()
        self._had_speech_in_utterance = False
        self._silence_ms_accum = 0.0
        if duration_ms >= self.min_speech_ms:
            return audio
        return None
