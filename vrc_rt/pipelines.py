"""Background loops: mic path and screen loopback path."""

from __future__ import annotations

import os
import queue
import threading
import time
import traceback
from collections import deque
from collections.abc import Callable
from typing import Protocol

import numpy as np

from vrc_rt.audio_idle import IdleDots
from vrc_rt.audio_listener import AudioListener
from vrc_rt.logging_util import print_lock, tprint, verbose_audio_debug
from vrc_rt.osc_handler import OSCConnectionHandler
from vrc_rt.screen_audio import ScreenAudioListener
from vrc_rt.lang_detect import game_transcript_is_already_english
from vrc_rt.transcript_filters import transcript_should_skip_translation
from vrc_rt.translator import Translator
from vrc_rt.utterance import UtteranceDetector
from vrc_rt.whisper_api import WhisperHandler

# Sentinel to stop the mic transcription worker thread.
_MIC_TRANSCRIBE_STOP = object()


class SpeechTranscriber(Protocol):
    """Minimal ASR interface shared by mic transcription backends."""

    def transcribe(self, audio_16k_mono_float32: np.ndarray) -> str: ...


def run_utterance_transcription_loop(
    listener: AudioListener,
    transcriber: SpeechTranscriber,
    translator: Translator,
    osc_handler: OSCConnectionHandler,
    stop_event: threading.Event,
    *,
    target_language: str = "Japanese",
    end_silence_ms: float = 450.0,
    min_speech_ms: float = 200.0,
    chatbox_send_delay_sec: float = 4.0,
    mic_debug_rms: bool = False,
    idle_dots: IdleDots | None = None,
    mic_max_utterance_ms: float | None = None,
    voice_activity_callback: Callable[[bool], None] | None = None,
    mic_backlog_callback: Callable[[int], None] | None = None,
    mic_transcript_callback: Callable[[str], None] | None = None,
    mic_translation_callback: Callable[[str], None] | None = None,
    mic_context_callback: Callable[[str, str], None] | None = None,
) -> None:
    """
    Mic path: poll blocks, utterance detect, enqueue segments for a worker thread
    (ASR + translate + OSC) so capture stays real-time; optional backlog counter for UI.
    """
    transcribe_q: queue.Queue[np.ndarray | object] = queue.Queue()
    pending_count = 0
    pending_lock = threading.Lock()

    def _notify_backlog() -> None:
        if mic_backlog_callback is None:
            return
        with pending_lock:
            mic_backlog_callback(pending_count)

    def _submit_segment(segment: np.ndarray) -> None:
        """Queue one utterance for the transcription thread and update backlog count."""
        nonlocal pending_count
        with pending_lock:
            pending_count += 1
        transcribe_q.put(segment)
        _notify_backlog()

    detector = UtteranceDetector(
        sample_rate=listener.sample_rate,
        end_silence_ms=end_silence_ms,
        min_speech_ms=min_speech_ms,
        max_utterance_ms=mic_max_utterance_ms,
    )
    read_index = 0
    _rms_dbg_last = 0.0
    consecutive_voice = 0
    idle_dots_burst = False
    min_voice_blocks = max(1, int(os.getenv("IDLE_DOTS_MIN_VOICE_BLOCKS", "4")))
    last_vad: bool | None = None
    # Monotonic deadline: next chatbox line must not send until this time (from previous utterance audio length).
    _chatbox_earliest_send_monotonic = 0.0
    mic_context_window = max(0, int(os.getenv("MIC_TRANSLATION_CONTEXT_WINDOW", "3")))
    recent_mic_utterances: deque[str] = deque(maxlen=mic_context_window)

    def _defer_clear_dots_if_no_follow_up_speech() -> None:
        """
        Whisper returned nothing useful but dots may be showing.

        Wait briefly; if stronger sustained voice appears or another utterance is queued,
        do nothing (real speech continues). Otherwise send empty OSC text to clear the bubble.
        """
        if idle_dots is None:
            return
        wait_ms = float(os.getenv("DOT_CLEAR_WAIT_MS", "450"))
        if wait_ms < 0:
            idle_dots.stop_before_chatbox_send()
            return
        if wait_ms == 0:
            idle_dots.clear_chatbox_empty()
            return
        follow_rms = float(os.getenv("MIC_FOLLOW_SPEECH_RMS", "0.032"))
        follow_ms = float(os.getenv("MIC_FOLLOW_SPEECH_MS", "220"))
        poll_ms = float(os.getenv("DOT_CLEAR_POLL_MS", "40"))
        poll = max(0.02, poll_ms / 1000.0)
        wait_sec = wait_ms / 1000.0
        follow_sec = follow_ms / 1000.0
        t0 = time.monotonic()
        strong_accum = 0.0
        while time.monotonic() - t0 < wait_sec:
            if transcribe_q.qsize() > 0:
                if verbose_audio_debug():
                    tprint(
                        "[mic] Dot clear skipped: utterance(s) queued — likely continued speech."
                    )
                return
            rms = listener.last_block_rms()
            if listener.is_speaking() and rms >= follow_rms:
                strong_accum += poll
                if strong_accum >= follow_sec:
                    if verbose_audio_debug():
                        tprint(
                            "[mic] Dot clear skipped: sustained follow-up voice "
                            f"(rms>={follow_rms:g} for ~{follow_ms:g}ms)."
                        )
                    return
            else:
                strong_accum = 0.0
            time.sleep(poll)
        if verbose_audio_debug():
            tprint("[mic] Clearing chatbox (empty OSC) after non-useful Whisper result.")
        idle_dots.clear_chatbox_empty()

    def handle_finished_segment(segment: np.ndarray) -> None:
        """
        Whisper + translate + chatbox. Runs on the transcription worker thread only.

        Drops near-silence: requires both mean RMS and peak amplitude above floors

        (set ``MIC_MIN_SEGMENT_RMS`` / ``MIC_MIN_SEGMENT_PEAK`` to ``0`` to disable each check).

        After each successful send, the next line waits at least the same utterance's audio

        duration (see ``CHATBOX_MIN_DISPLAY_*``) so quick back-to-back speech does not overwrite.
        """
        nonlocal _chatbox_earliest_send_monotonic
        if not segment.size:
            if idle_dots is not None:
                idle_dots.stop_before_chatbox_send()
            return
        seg_rms = float(np.sqrt(np.mean(segment * segment)))
        peak = float(np.max(np.abs(segment)))
        min_rms = float(os.getenv("MIC_MIN_SEGMENT_RMS", "0.018"))
        min_peak = float(os.getenv("MIC_MIN_SEGMENT_PEAK", "0.028"))
        reject = False
        reason = ""
        if min_rms > 0 and seg_rms < min_rms:
            reject = True
            reason = f"mean_rms={seg_rms:.5f} < {min_rms:g}"
        if not reject and min_peak > 0 and peak < min_peak:
            reject = True
            reason = f"peak={peak:.5f} < {min_peak:g}"
        if reject:
            if idle_dots is not None:
                idle_dots.stop_before_chatbox_send()
            if verbose_audio_debug():
                tprint(f"[mic] Skipping near-silence segment ({reason})")
            return
        try:
            text = transcriber.transcribe(segment)
            if not text:
                if idle_dots is not None:
                    _defer_clear_dots_if_no_follow_up_speech()
                return
            if transcript_should_skip_translation(text):
                if idle_dots is not None:
                    _defer_clear_dots_if_no_follow_up_speech()
                return
            tprint(f"[mic transcript] {text}")
            if mic_transcript_callback is not None:
                try:
                    mic_transcript_callback(text)
                except Exception:
                    pass
            prev_context = list(recent_mic_utterances)
            if mic_context_callback is not None:
                try:
                    mic_context_callback("\n".join(prev_context), text)
                except Exception:
                    pass
            translated = translator.translate_text(
                text,
                target_language,
                previous_utterances=prev_context,
            )
            if not translated:
                tprint("[translate] Empty response from API (check model and key).")
                if idle_dots is not None:
                    idle_dots.stop_before_chatbox_send()
                return
            tprint(f"[mic -> {target_language}] {translated}")
            if mic_translation_callback is not None:
                try:
                    mic_translation_callback(translated)
                except Exception:
                    pass
            recent_mic_utterances.append(text.strip())
            use_min_display = os.getenv("CHATBOX_MIN_DISPLAY_ENABLED", "1").strip().lower() not in (
                "0",
                "false",
                "no",
            )
            if use_min_display:
                now = time.monotonic()
                inter = _chatbox_earliest_send_monotonic - now
                if inter > 0:
                    if verbose_audio_debug():
                        tprint(
                            f"[chatbox] Waiting {inter:.2f}s so the previous line stays on-screen "
                            "(min display from prior utterance length)..."
                        )
                    time.sleep(inter)
            if chatbox_send_delay_sec > 0:
                tprint(
                    f"[chatbox] Extra delay {chatbox_send_delay_sec:.1f}s before send (CHATBOX_SEND_DELAY_SEC)..."
                )
                time.sleep(chatbox_send_delay_sec)
            if idle_dots is not None:
                idle_dots.send_final_message(translated)
            else:
                osc_handler.send_text_to_chatbox(translated)
            if use_min_display:
                utterance_sec = float(segment.size) / float(listener.sample_rate)
                factor = float(os.getenv("CHATBOX_MIN_DISPLAY_FACTOR", "1.0"))
                cap = float(os.getenv("CHATBOX_MIN_DISPLAY_MAX_SEC", "0"))
                min_present = utterance_sec * max(0.0, factor)
                if cap > 0:
                    min_present = min(min_present, cap)
                _chatbox_earliest_send_monotonic = time.monotonic() + min_present
                if verbose_audio_debug():
                    tprint(
                        f"[chatbox] Next line earliest after {min_present:.2f}s "
                        f"(utterance audio {utterance_sec:.2f}s × factor {factor:g})."
                    )
        except Exception:
            tprint("[error] Mic path transcribe/translate/send failed:")
            if idle_dots is not None:
                idle_dots.stop_before_chatbox_send()
            raise

    def _transcription_worker() -> None:
        """Consume queued utterance audio; one segment in flight per worker (FIFO)."""
        nonlocal pending_count
        while True:
            item = transcribe_q.get()
            if item is _MIC_TRANSCRIBE_STOP:
                break
            if not isinstance(item, np.ndarray):
                with pending_lock:
                    pending_count -= 1
                _notify_backlog()
                continue
            try:
                handle_finished_segment(item)
            except Exception:
                with print_lock:
                    traceback.print_exc()
            finally:
                with pending_lock:
                    pending_count -= 1
                _notify_backlog()

    transcribe_thread = threading.Thread(
        target=_transcription_worker,
        name="mic-transcribe",
        daemon=True,
    )
    transcribe_thread.start()

    def process_pairs(pairs: list[tuple[np.ndarray, bool]]) -> None:
        nonlocal consecutive_voice, idle_dots_burst
        for chunk, is_voice in pairs:
            if is_voice:
                consecutive_voice += 1
            else:
                consecutive_voice = 0
                idle_dots_burst = False
            if (
                idle_dots is not None
                and is_voice
                and not idle_dots_burst
                and consecutive_voice >= min_voice_blocks
            ):
                idle_dots.start_for_speech()
                idle_dots_burst = True
            segment = detector.feed(chunk, is_voice)
            if segment is not None:
                _submit_segment(segment)

    while not stop_event.is_set():
        time.sleep(0.01)
        if mic_debug_rms:
            now = time.monotonic()
            if now - _rms_dbg_last >= 1.0:
                _rms_dbg_last = now
                tprint(
                    f"[mic debug] rms={listener.last_block_rms():.6f} "
                    f"voice_gate={listener.is_speaking()}"
                )
        pairs, read_index = listener.consume_blocks_from(read_index)
        process_pairs(pairs)
        vad = listener.is_speaking()
        if voice_activity_callback is not None and vad != last_vad:
            last_vad = vad
            try:
                voice_activity_callback(vad)
            except Exception:
                pass

    pairs, read_index = listener.consume_blocks_from(read_index)
    process_pairs(pairs)
    tail = detector.flush()
    if tail is not None:
        _submit_segment(tail)

    transcribe_q.put(_MIC_TRANSCRIBE_STOP)
    _join_sec = float(os.getenv("MIC_TRANSCRIBE_JOIN_TIMEOUT_SEC", "600"))
    transcribe_thread.join(timeout=_join_sec)
    if transcribe_thread.is_alive():
        tprint(
            f"[mic] Transcription worker still running after {_join_sec:g}s "
            "(queued audio may be lost if the process exits)."
        )

    if voice_activity_callback is not None:
        try:
            voice_activity_callback(False)
        except Exception:
            pass


def run_system_audio_transcription_loop(
    listener: ScreenAudioListener,
    whisper_handler: WhisperHandler,
    translator: Translator,
    stop_event: threading.Event,
    *,
    end_silence_ms: float = 450.0,
    min_speech_ms: float = 200.0,
    max_utterance_ms: float | None = None,
    translate_to_english: bool = True,
    whisper_throttle_sec: float = 0.0,
    screen_debug_rms: bool = False,
    game_transcript_callback: Callable[[str], None] | None = None,
    game_translation_callback: Callable[[str, float], None] | None = None,
    game_summary_callback: Callable[[str], None] | None = None,
) -> None:
    """
    Screen/speaker (WASAPI loopback) path: utterance segment, Whisper, translate to English, print only.

    ``max_utterance_ms`` caps segment length when RMS never drops below the gate (noise floor).
    """
    detector = UtteranceDetector(
        sample_rate=listener.sample_rate,
        end_silence_ms=end_silence_ms,
        min_speech_ms=min_speech_ms,
        max_utterance_ms=max_utterance_ms,
    )
    game_context_window = max(0, int(os.getenv("GAME_SUMMARY_CONTEXT_WINDOW", "5")))
    recent_game_utterances: deque[str] = deque(maxlen=game_context_window)
    game_summary_batch_target = max(1, int(os.getenv("GAME_SUMMARY_BATCH_SIZE", "10")))
    pending_summary_lines: list[str] = []
    pending_summary_keys: set[str] = set()
    read_index = 0
    _last_game_whisper_mono = 0.0
    _scr_dbg_last = 0.0

    def handle_finished_segment(segment: np.ndarray) -> None:
        nonlocal _last_game_whisper_mono
        try:
            if whisper_throttle_sec > 0:
                now = time.monotonic()
                if now - _last_game_whisper_mono < whisper_throttle_sec:
                    return
                _last_game_whisper_mono = now
            text = whisper_handler.transcribe(segment)
            if not text:
                return
            if transcript_should_skip_translation(text):
                return
            tprint(f"[game / speakers ASR] {text}")
            if game_transcript_callback is not None:
                try:
                    game_transcript_callback(text)
                except Exception:
                    pass
            if game_transcript_is_already_english(text):
                if verbose_audio_debug():
                    tprint("[game] langid: already English â€” skipping translate API.")
                english = text.strip()
            else:
                english = translator.translate_to_english(text)
                if not english:
                    tprint("[game translate] Empty response from API.")
                    return
            if game_summary_callback is not None:
                try:
                    normalized = " ".join(english.strip().lower().split())
                    if normalized and normalized not in pending_summary_keys:
                        pending_summary_keys.add(normalized)
                        pending_summary_lines.append(english.strip())
                    if len(pending_summary_lines) >= game_summary_batch_target:
                        summary = translator.summarize_speaker_batch(
                            pending_summary_lines,
                            previous_utterances=list(recent_game_utterances),
                        )
                        if summary:
                            game_summary_callback(summary)
                        pending_summary_lines.clear()
                        pending_summary_keys.clear()
                except Exception:
                    pass
            recent_game_utterances.append(english)
            if not translate_to_english:
                return
            tprint(f"[game -> English] {english}")
            if game_translation_callback is not None:
                try:
                    utterance_sec = float(segment.size) / float(listener.sample_rate)
                    game_translation_callback(english, utterance_sec)
                except Exception:
                    pass
        except Exception:
            tprint("[error] System-audio path failed:")
            raise

    def process_pairs(pairs: list[tuple[np.ndarray, bool]]) -> None:
        for chunk, is_voice in pairs:
            segment = detector.feed(chunk, is_voice)
            if segment is not None:
                try:
                    handle_finished_segment(segment)
                except Exception:
                    with print_lock:
                        traceback.print_exc()

    while not stop_event.is_set():
        time.sleep(0.01)
        if screen_debug_rms:
            now = time.monotonic()
            if now - _scr_dbg_last >= 1.0:
                _scr_dbg_last = now
                lr = listener.last_block_rms()
                thr = listener.voice_rms_threshold
                tprint(
                    f"[screen debug] loopback_rms={lr:.6f} voice_gate={lr >= thr} "
                    f"(threshold={thr:g})"
                )
        pairs, read_index = listener.consume_blocks_from(read_index)
        process_pairs(pairs)

    pairs, read_index = listener.consume_blocks_from(read_index)
    process_pairs(pairs)
    tail = detector.flush()
    if tail is not None:
        try:
            handle_finished_segment(tail)
        except Exception:
            with print_lock:
                traceback.print_exc()
