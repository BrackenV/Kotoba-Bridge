"""CLI entry: workers, capture lifecycle, optional device overrides."""

from __future__ import annotations

import os
from collections.abc import Callable

import openai
import sys
import threading
import subprocess

from vrc_rt.audio_listener import AudioListener
from vrc_rt.app_config import load_app_config
from vrc_rt.devices import (
    describe_sounddevice_input,
    normalize_input_device_index,
    print_input_devices,
    print_playback_devices_soundcard,
    prompt_game_audio_speaker_hint,
    resolve_game_audio_speaker_hint,
)
from vrc_rt.audio_idle import IdleDots
from vrc_rt.deepgram_api import DeepgramHandler
from vrc_rt.logging_util import verbose_audio_debug
from vrc_rt.osc_handler import OSCConnectionHandler
from vrc_rt.pipelines import (
    run_system_audio_transcription_loop,
    run_utterance_transcription_loop,
)
from vrc_rt.screen_audio import ScreenAudioListener
from vrc_rt.silero_vad import build_silero_vad_from_env, build_silero_vad_from_env_prefix
from vrc_rt.translator import Translator
from vrc_rt.voice_profile import load_profile
from vrc_rt.whisper_api import WhisperHandler
from vrc_rt.network_errors import build_network_error_message


def _mic_input_device_from_env() -> int | None:
    """
    Use the host default recording device (``None``) unless ``MIC_DEVICE_INDEX`` is set in ``.env``.

    Pick your mic in Windows sound settings; no interactive device index prompt.
    """
    raw = (os.getenv("MIC_DEVICE_INDEX") or "").strip()
    if not raw:
        return None
    try:
        return normalize_input_device_index(int(raw))
    except ValueError:
        print(f"[mic] Invalid MIC_DEVICE_INDEX={raw!r} — using default input device.")
        return None


def _mic_max_utterance_ms_from_env() -> float | None:
    """
    Cap utterance length so a segment still completes if room noise keeps the mic gate
    always \"on\" (no silence → no utterance end). Default 20s; set MIC_MAX_UTTERANCE_MS=0 to disable.
    """
    raw = (os.getenv("MIC_MAX_UTTERANCE_MS") or "").strip().lower()
    if raw in ("0", "off", "false", "no"):
        return None
    if not raw:
        return 20000.0
    try:
        v = float(raw)
        if v <= 0:
            return None
        return max(3000.0, v)
    except ValueError:
        return 20000.0


def _screen_max_utterance_ms_from_env() -> float | None:
    """
    Cap loopback utterance length when background noise keeps RMS above the gate so the
    segment still completes. Default 20s; set SCREEN_MAX_UTTERANCE_MS=0 to disable.
    """
    raw = (os.getenv("SCREEN_MAX_UTTERANCE_MS") or "").strip().lower()
    if raw in ("0", "off", "false", "no"):
        return None
    if not raw:
        return 20000.0
    try:
        v = float(raw)
        if v <= 0:
            return None
        return max(3000.0, v)
    except ValueError:
        return 20000.0


def _default_mic_target_language() -> str:
    """Default target language for mic→VRChat translation (``MIC_TARGET_LANGUAGE`` or Japanese)."""
    return (os.getenv("MIC_TARGET_LANGUAGE") or "Japanese").strip()


def _end_silence_ms_from_env() -> float:
    """
    Milliseconds of silence after speech before an utterance block is finalized.

    Set ``END_SILENCE_MS`` in ``.env`` (default 450). Used when the GUI does not override.
    """
    raw = (os.getenv("END_SILENCE_MS") or "").strip()
    if not raw:
        return 450.0
    try:
        return max(50.0, min(10000.0, float(raw)))
    except ValueError:
        return 450.0


def _voice_profile_filter_enabled_from_env() -> bool:
    """Default mic voice-profile filter toggle (VOICE_PROFILE_ENABLED, default off)."""
    return (os.getenv("VOICE_PROFILE_ENABLED") or "").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def _voice_profile_strictness_from_env() -> float:
    """Default tolerance multiplier for profile match (VOICE_PROFILE_STRICTNESS, default 1.0)."""
    raw = (os.getenv("VOICE_PROFILE_STRICTNESS") or "").strip()
    if not raw:
        return 1.0
    try:
        return max(0.25, min(4.0, float(raw)))
    except ValueError:
        return 1.0


def _run_session(
    *,
    voice_activity_callback: Callable[[bool], None] | None = None,
    session_audio_ready_callback: Callable[[], None] | None = None,
    network_error_callback: Callable[[str], None] | None = None,
    mic_backlog_callback: Callable[[int], None] | None = None,
    mic_transcript_callback: Callable[[str], None] | None = None,
    mic_translation_callback: Callable[[str], None] | None = None,
    mic_context_callback: Callable[[str, str], None] | None = None,
    game_transcript_callback: Callable[[str], None] | None = None,
    game_translation_callback: Callable[[str, float], None] | None = None,
    game_summary_callback: Callable[[str], None] | None = None,
    mic_target_language: str | None = None,
    mic_device_index_override: int | None = None,
    game_speaker_hint_override: str | None = None,
    end_silence_ms: float | None = None,
    use_voice_profile_filter: bool | None = None,
    voice_profile_strictness: float | None = None,
    stop_event: threading.Event | None = None,
    skip_console_prompts: bool = False,
) -> None:
    """
    Run capture + mic/screen pipelines until ``stop_event`` is set (GUI) or the user presses
    Enter (console). When ``skip_console_prompts`` is True, language/devices come from parameters
    and ``stop_event`` must be provided.

    ``end_silence_ms``: silence duration before an utterance closes (mic + game); ``None`` uses
    ``END_SILENCE_MS`` from ``.env`` or 450 ms.
    ``use_voice_profile_filter`` and ``voice_profile_strictness`` control optional mic profile
    matching to reduce non-user noise/voices.
    """
    # ``.env`` is loaded in ``run()`` before this runs.
    if not skip_console_prompts:
        if verbose_audio_debug() or os.getenv("MIC_LIST_DEVICES", "").strip().lower() in (
            "1",
            "true",
            "yes",
        ):
            print_input_devices()
        print_playback_devices_soundcard()
    elif verbose_audio_debug():
        print_input_devices()
        print_playback_devices_soundcard()

    if skip_console_prompts and stop_event is None:
        raise ValueError("stop_event is required when skip_console_prompts=True (GUI mode).")

    _end_ms = float(end_silence_ms) if end_silence_ms is not None else _end_silence_ms_from_env()
    _end_ms = max(50.0, min(10000.0, _end_ms))
    _vp_enabled = (
        bool(use_voice_profile_filter)
        if use_voice_profile_filter is not None
        else _voice_profile_filter_enabled_from_env()
    )
    _vp_strict = (
        float(voice_profile_strictness)
        if voice_profile_strictness is not None
        else _voice_profile_strictness_from_env()
    )
    _vp_strict = max(0.25, min(4.0, _vp_strict))
    _vp = load_profile() if _vp_enabled else None
    if _vp_enabled and _vp is None:
        print(
            "[voice-profile] Enabled but no saved profile found. "
            "Continuing with RMS-only gating."
        )

    _mic_activity_detector = None
    try:
        _mic_activity_detector = build_silero_vad_from_env()
        if _mic_activity_detector is not None:
            print("[mic] Using Silero VAD as primary speech detector.\n")
    except Exception as e:
        print(f"[mic] Silero VAD unavailable ({e}); falling back to RMS speech gate.\n")
    _screen_activity_detector = None
    try:
        _screen_activity_detector = build_silero_vad_from_env_prefix(
            enabled_key="SCREEN_USE_SILERO_VAD",
            threshold_key="SCREEN_VAD_THRESHOLD",
            start_frames_key="SCREEN_VAD_START_FRAMES",
            end_frames_key="SCREEN_VAD_END_FRAMES",
            min_rms_floor_key="SCREEN_VAD_MIN_RMS_FLOOR",
            enabled_default="1",
            threshold_default="0.55",
            start_frames_default="3",
            end_frames_default="5",
            min_rms_floor_default="0.0",
        )
        if _screen_activity_detector is not None:
            print("[screen] Using Silero VAD as primary speech detector.\n")
    except Exception as e:
        print(f"[screen] Silero VAD unavailable ({e}); falling back to RMS speech gate.\n")

    handler = OSCConnectionHandler(typing_anim_flag=True)
    idle_dots = IdleDots(handler)
    if mic_device_index_override is not None:
        mic_device_index = normalize_input_device_index(int(mic_device_index_override))
    else:
        mic_device_index = _mic_input_device_from_env()
    mic_ch = max(1, int(os.getenv("MIC_CHANNELS", "1")))
    # Default 0.022: strong gate — only blocks above this count as \"voice\" (tune in .env).
    mic_vrms = float(os.getenv("MIC_VOICE_RMS_THRESHOLD", "0.022"))
    print(
        f"Microphone: {describe_sounddevice_input(mic_device_index)}\n"
        "  (Windows default input — choose the mic in Sound settings; optional override: "
        "MIC_DEVICE_INDEX in .env; list devices: MIC_LIST_DEVICES=1 or VERBOSE_AUDIO_DEBUG=1)\n"
    )
    audio_listener = AudioListener(
        voice_rms_threshold=mic_vrms,
        input_device=mic_device_index,
        channels=mic_ch,
        voice_profile=_vp,
        use_voice_profile_filter=_vp_enabled,
        voice_profile_strictness=_vp_strict,
        voice_activity_detector=_mic_activity_detector,
    )

    screen_audio_enabled = os.getenv("ENABLE_SCREEN_AUDIO", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "",
    )
    screen_listener: ScreenAudioListener | None = None

    cfg = load_app_config()
    api_key = cfg.openai_api_key.strip()
    if not api_key:
        raise ValueError("OpenAI API key is missing. Add it in the app UI API tab and save.")
    shared_client = openai.OpenAI(api_key=api_key)
    def _notify_network_error() -> None:
        if network_error_callback is not None:
            try:
                network_error_callback(build_network_error_message())
            except Exception:
                pass
    _api_model = (cfg.whisper_api_model or "whisper-1").strip()
    _deepgram_model = (cfg.deepgram_model or "nova-3").strip()
    if verbose_audio_debug():
        print(
            f"Transcription: Deepgram ({_deepgram_model!r}) for mic, "
            f"OpenAI API ({_api_model!r}) for screen. "
            f"GAME_WHISPER_THROTTLE_SEC default 0.65s (0 = off). "
            "Optional language hints are configurable in the UI API tab.\n"
        )
    else:
        print(
            f"Transcription: mic -> Deepgram ({_deepgram_model!r}), "
            f"speakers -> OpenAI ({_api_model!r}).\n"
        )
    whisper_handler = WhisperHandler(
        client=shared_client,
        api_model=_api_model,
        language=cfg.whisper_api_language.strip(),
        network_error_callback=_notify_network_error,
    )
    mic_transcriber = DeepgramHandler(
        api_key=cfg.deepgram_api_key.strip(),
        model=_deepgram_model,
        language=cfg.deepgram_language.strip(),
        network_error_callback=_notify_network_error,
    )
    translator = Translator(
        model=(cfg.openai_translation_model or "gpt-5.4-nano").strip(),
        client=shared_client,
        network_error_callback=_notify_network_error,
    )
    _game_translate = os.getenv("GAME_TRANSLATE_TO_ENGLISH", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "",
    )
    _game_whisper_gap = float(os.getenv("GAME_WHISPER_THROTTLE_SEC", "0.65"))
    _screen_max_ut = _screen_max_utterance_ms_from_env()
    _v = verbose_audio_debug()
    _mic_debug = _v and os.getenv("MIC_DEBUG_RMS", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    _screen_debug = _v and os.getenv("SCREEN_DEBUG_RMS", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )

    _default_mic_lang = _default_mic_target_language()
    if skip_console_prompts:
        mic_tl = (mic_target_language or "").strip() or _default_mic_lang
    else:
        _lang_input = input(
            "\nLanguage to translate your speech into for VRChat "
            f"(what you want to 'speak as'; default: {_default_mic_lang!r}, Enter = default):\n> "
        ).strip()
        mic_tl = _lang_input if _lang_input else _default_mic_lang
    if not skip_console_prompts:
        print(f"Mic translations will go to: {mic_tl}\n")
    elif verbose_audio_debug():
        print(f"[session] Mic translations → {mic_tl}\n")

    if screen_audio_enabled and sys.platform == "win32":
        try:
            import soundcard  # noqa: F401  # dependency for WASAPI loopback
            if skip_console_prompts:
                ov = (game_speaker_hint_override or "").strip() or None
                hint = ov if ov is not None else resolve_game_audio_speaker_hint()
            else:
                manual_spk = prompt_game_audio_speaker_hint()
                if manual_spk is not None:
                    hint = manual_spk
                else:
                    hint = resolve_game_audio_speaker_hint()
                    _from_env = (os.getenv("GAME_AUDIO_SPEAKER_HINT") or "").strip()
                    if verbose_audio_debug() and hint and not _from_env:
                        print(
                            "[screen-audio] Automatic loopback: playback name contains "
                            f"{hint!r}. Set GAME_AUDIO_SPEAKER_HINT in .env or pick an index "
                            "at the prompt to override; GAME_AUDIO_AUTO_STEAM_STREAMING=0 "
                            "uses Windows default playback when you press Enter.\n"
                        )
            # Loopback is often noisier than a close mic; default RMS gate stricter than the old
            # 0.006 so ambience/music beds don't read as continuous speech (tune in .env).
            screen_listener = ScreenAudioListener(
                host_sample_rate=int(os.getenv("SCREEN_AUDIO_HOST_SR", "48000")),
                voice_rms_threshold=float(
                    os.getenv("SCREEN_AUDIO_VOICE_THRESHOLD", "0.012")
                ),
                speaker_name_hint=hint,
                voice_activity_detector=_screen_activity_detector,
            )
        except ImportError:
            print(
                "ENABLE_SCREEN_AUDIO is on but `soundcard` is not installed. "
                "Run: pip install soundcard"
            )
    elif screen_audio_enabled and sys.platform != "win32":
        print("Screen/speaker loopback path is only wired for Windows; mic-only mode.")

    stop = threading.Event()

    mic_worker = threading.Thread(
        target=run_utterance_transcription_loop,
        args=(audio_listener, mic_transcriber, translator, handler, stop),
        kwargs={
            "target_language": mic_tl,
            "end_silence_ms": _end_ms,
            "min_speech_ms": 200.0,
            "chatbox_send_delay_sec": float(os.getenv("CHATBOX_SEND_DELAY_SEC", "0.1")),
            "mic_debug_rms": _mic_debug,
            "idle_dots": idle_dots,
            "mic_max_utterance_ms": _mic_max_utterance_ms_from_env(),
            "voice_activity_callback": voice_activity_callback,
            "mic_backlog_callback": mic_backlog_callback,
            "mic_transcript_callback": mic_transcript_callback,
            "mic_translation_callback": mic_translation_callback,
            "mic_context_callback": mic_context_callback,
        },
        daemon=True,
        name="mic-pipeline",
    )

    game_worker: threading.Thread | None = None
    if screen_listener is not None:
        game_worker = threading.Thread(
            target=run_system_audio_transcription_loop,
            args=(screen_listener, whisper_handler, translator, stop),
            kwargs={
                "end_silence_ms": _end_ms,
                "min_speech_ms": 200.0,
                "max_utterance_ms": _screen_max_ut,
                "translate_to_english": _game_translate,
                "whisper_throttle_sec": _game_whisper_gap,
                "screen_debug_rms": _screen_debug,
                "game_transcript_callback": game_transcript_callback,
                "game_translation_callback": game_translation_callback,
                "game_summary_callback": game_summary_callback,
            },
            daemon=True,
            name="screen-audio-pipeline",
        )

    if not skip_console_prompts:
        input(
            "Press Enter to start (mic"
            + (" + screen/speaker audio (WASAPI loopback)" if game_worker else "")
            + ")..."
        )
    audio_listener.record_microphone()
    if screen_listener is not None:
        screen_listener.record_loopback()
    mic_worker.start()
    if game_worker is not None:
        game_worker.start()
    if session_audio_ready_callback is not None:
        try:
            session_audio_ready_callback()
        except Exception:
            pass

    if stop_event is not None:
        stop_event.wait()
    else:
        input("Press Enter to stop...\n")
    stop.set()
    audio_listener.stop_microphone()
    if screen_listener is not None:
        screen_listener.stop_loopback()

    mic_worker.join(timeout=120.0)
    if game_worker is not None:
        game_worker.join(timeout=120.0)


def run() -> None:
    """CLI entry: open the mic status window when PySide6 is available, then run."""
    skip_gui = os.getenv("VRC_RT_GUI", "").strip().lower() in (
        "0",
        "false",
        "no",
    ) or "--no-gui" in sys.argv
    if not skip_gui:
        try:
            from vrc_rt.mic_status_ui import run_with_mic_status_window

            run_with_mic_status_window(_run_session)
            return
        except Exception as e:
            if sys.platform == "win32" and getattr(sys, "frozen", False):
                args = [sys.executable, *sys.argv[1:], "--no-gui"]
                env = os.environ.copy()
                env["VRC_RT_GUI_FALLBACK_REASON"] = str(e)
                try:
                    subprocess.Popen(
                        args,
                        env=env,
                        close_fds=True,
                        creationflags=(
                            subprocess.CREATE_NEW_CONSOLE
                            | subprocess.CREATE_NEW_PROCESS_GROUP
                        ),
                    )
                    return
                except Exception:
                    pass
            print(
                "PySide6 GUI unavailable - running without the mic status window.\n",
                e,
            )
    _fallback_reason = (os.getenv("VRC_RT_GUI_FALLBACK_REASON") or "").strip()
    if _fallback_reason:
        print(
            "GUI startup failed, so the app opened in console mode instead.\n"
            f"Reason: {_fallback_reason}\n"
        )
    _run_session(
        voice_activity_callback=None,
        mic_backlog_callback=None,
    )


if __name__ == "__main__":
    run()
