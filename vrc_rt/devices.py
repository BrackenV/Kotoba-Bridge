"""PortAudio device listing, mic/playback selection, and loopback hints."""

from __future__ import annotations

import os
import sys

import sounddevice as sd

from vrc_rt.logging_util import verbose_audio_debug


def print_input_devices() -> None:
    """Print host devices with input channels (mics, Stereo Mix, loopback, etc.)."""
    print("\n--- Devices with input channels (index = first column) ---")
    try:
        hostapis = sd.query_hostapis()
    except Exception:
        hostapis = ()
    for i, d in enumerate(sd.query_devices()):
        if int(d.get("max_input_channels", 0) or 0) > 0:
            sr = d.get("default_samplerate", "?")
            ha_i = int(d.get("hostapi", 0) or 0)
            try:
                ha_name = hostapis[ha_i]["name"] if ha_i < len(hostapis) else "?"
            except (TypeError, IndexError, KeyError):
                ha_name = "?"
            print(
                f"  {i}: {d['name']!r} "
                f"(in_ch={d['max_input_channels']}, default_sr={sr}, api={ha_name})"
            )
    try:
        din, _ = sd.default.device
        print(f"  [PortAudio default INPUT index: {din}]")
    except Exception:
        pass
    print("--- End device list ---\n")


def input_hostapi_priority(hostapi_idx: object) -> int:
    """
    Sort key for capture devices: lower is better (prefer WASAPI over MME, etc.).
    """
    try:
        hostapis = sd.query_hostapis()
        h = str(hostapis[int(hostapi_idx)]["name"]).lower()
    except Exception:
        return 9
    if "wasapi" in h:
        return 0
    if "wdm" in h:
        return 1
    if "directsound" in h:
        return 2
    if "mme" in h:
        return 3
    return 9


def guess_steam_streaming_mic_input_index() -> int | None:
    """
    Prefer **Microphone (Steam Streaming …)** — common working capture for VRChat / SteamVR
    when the Oculus virtual endpoint is silent.
    """
    if sys.platform != "win32":
        return None
    best: tuple[int, int] | None = None
    for i, d in enumerate(sd.query_devices()):
        if int(d.get("max_input_channels", 0) or 0) < 1:
            continue
        low = str(d.get("name", "")).lower()
        if "steam" not in low or "microphone" not in low:
            continue
        pri = input_hostapi_priority(d.get("hostapi", 0))
        key = (pri, i)
        if best is None or key < best:
            best = key
    return None if best is None else best[1]


def normalize_input_device_index(device: int | None) -> int | None:
    """
    Return a valid input device index, or ``None`` to use the host default.

    Rejects out-of-range indices and devices with no input channels (PaInvalidDevice).
    """
    if device is None:
        return None
    try:
        devices = sd.query_devices()
    except Exception:
        return None
    n = len(devices)
    if device < 0 or device >= n:
        print(
            f"[mic] Device index {device} is invalid (valid range 0–{max(0, n - 1)}). "
            "Using host default input."
        )
        return None
    info = devices[device]
    if int(info.get("max_input_channels", 0) or 0) < 1:
        print(
            f"[mic] Device {device} ({info.get('name', '?')!r}) has no input channels. "
            "Using host default input."
        )
        return None
    return device


def describe_sounddevice_input(device: int | None) -> str:
    """Human-readable label for the selected capture device index."""
    if device is None:
        try:
            default_in, _ = sd.default.device
            info = sd.query_devices(default_in)
            return f"host default (index {default_in}: {info.get('name', '?')!r})"
        except Exception:
            return "host default"
    try:
        info = sd.query_devices(device)
        return f"index {device}: {info.get('name', '?')!r}"
    except Exception:
        return f"index {device}"


def resolve_mic_device_auto(device: int | None) -> int | None:
    """
    When the user did not enter a device index (host default / unset .env), pick a capture
    device in order: ``MIC_DEVICE_HINT`` substring → Steam Streaming mic (optional) → Oculus WASAPI.
    """
    if device is not None:
        return device
    hint = (os.getenv("MIC_DEVICE_HINT") or "").strip()
    if hint:
        hl = hint.lower()
        best: tuple[int, int] | None = None
        for i, d in enumerate(sd.query_devices()):
            if int(d.get("max_input_channels", 0) or 0) < 1:
                continue
            if hl not in str(d.get("name", "")).lower():
                continue
            pri = input_hostapi_priority(d.get("hostapi", 0))
            key = (pri, i)
            if best is None or key < best:
                best = key
        if best is not None:
            idx = best[1]
            validated = normalize_input_device_index(idx)
            if validated is not None:
                if verbose_audio_debug():
                    print(
                        f"[mic] MIC_DEVICE_HINT {hint!r} -> index {validated} "
                        f"({describe_sounddevice_input(validated)})."
                    )
                return validated
    if os.getenv("MIC_AUTO_STEAM_MIC", "1").strip().lower() not in ("0", "false", "no"):
        gs = guess_steam_streaming_mic_input_index()
        if gs is not None:
            validated = normalize_input_device_index(gs)
            if validated is not None:
                if verbose_audio_debug():
                    print(
                        f"[mic] Steam Streaming Microphone -> index {validated} "
                        f"({describe_sounddevice_input(validated)}). "
                        "Set MIC_AUTO_STEAM_MIC=0 to skip; use MIC_CHANNELS=8 if open fails."
                    )
                return validated
    return prefer_oculus_headset_mic_if_default(None)


def guess_oculus_headset_mic_input_index() -> int | None:
    """
    Pick the PortAudio index most likely to be the Quest / Oculus headset microphone
    on a low-latency host API. Windows **host default** is often **MME**, which is
    frequently **silent or near-silent** for Oculus Virtual Audio Device even when
    WASAPI/WDM capture works.
    """
    if sys.platform != "win32":
        return None

    best: tuple[int, int, int] | None = None

    for i, d in enumerate(sd.query_devices()):
        if int(d.get("max_input_channels", 0) or 0) < 1:
            continue
        raw_name = str(d.get("name", ""))
        low = raw_name.lower()
        if "oculus" not in low and "oculusvad" not in low:
            continue
        if "microphone" not in low and "headset" not in low:
            continue
        if "speaker" in low and "microphone" not in low:
            continue
        pri = input_hostapi_priority(d.get("hostapi", 0))
        name_rank = 0 if "headset microphone" in low else 1
        key = (pri, name_rank, i)
        if best is None or key < best:
            best = key
    return None if best is None else best[2]


def prefer_oculus_headset_mic_if_default(device: int | None) -> int | None:
    """
    When the user relies on **host default** (no index / .env), substitute the WASAPI/WDM
    Oculus headset mic if found. Set ``MIC_AUTO_WASAPI_OCULUS=0`` to disable.
    """
    if device is not None:
        return device
    if os.getenv("MIC_AUTO_WASAPI_OCULUS", "1").strip().lower() in ("0", "false", "no"):
        return None
    guessed = guess_oculus_headset_mic_input_index()
    if guessed is None:
        return None
    validated = normalize_input_device_index(guessed)
    if validated is None:
        return None
    if verbose_audio_debug():
        print(
            f"[mic] Host default is often quiet on Oculus — using index {validated} "
            f"({describe_sounddevice_input(validated)}). "
            "Set MIC_AUTO_WASAPI_OCULUS=0 or enter a device index to override."
        )
    return validated


def input_device_native_sample_rate(device: int | None) -> int:
    """
    Return the device's default sample rate from PortAudio (required for many
    Windows WASAPI mics — e.g. Oculus reports 48000 Hz and rejects 16000 Hz opens).
    """
    try:
        if device is None:
            default_in, _ = sd.default.device
            info = sd.query_devices(default_in)
        else:
            info = sd.query_devices(device)
        sr = float(info.get("default_samplerate") or 48000)
        return max(8000, min(192000, int(round(sr))))
    except Exception:
        return 48000


def stream_samplerate_candidates(device: int | None) -> list[int]:
    """
    Ordered sample rates to try when opening a capture stream.

    Native rate first, then common fallbacks (Oculus / WASAPI often need 48000).
    """
    native = input_device_native_sample_rate(device)
    ordered = (native, 48000, 44100, 16000)
    seen: set[int] = set()
    out: list[int] = []
    for sr in ordered:
        if sr not in seen:
            seen.add(sr)
            out.append(sr)
    return out


def wasapi_input_extra_settings() -> object | None:
    """Enable WASAPI shared-mode conversion when PortAudio supports it (helps some devices)."""
    if sys.platform != "win32":
        return None
    try:
        return sd.WasapiSettings(auto_convert=True)
    except (AttributeError, TypeError):
        return None


def input_device_host_api_is_wasapi(device: int | None) -> bool:
    """True if this device index uses the Windows WASAPI PortAudio host (not MME/DirectSound)."""
    try:
        if device is None:
            default_in, _ = sd.default.device
            info = sd.query_devices(int(default_in))
        else:
            info = sd.query_devices(int(device))
        hostapi = info.get("hostapi")
        if hostapi is None:
            return False
        return "wasapi" in str(sd.query_hostapis(int(hostapi)).get("name", "")).lower()
    except Exception:
        return False


def prompt_microphone_device_index() -> int | None:
    """
    Legacy interactive prompt for an input device index.

    The main realtime app uses the **host default** mic instead; prefer ``MIC_DEVICE_INDEX``
    in ``.env`` if you need a specific device.
    """
    env_raw = (os.getenv("MIC_DEVICE_INDEX") or "").strip()
    default_hint = (
        f" (Enter = use MIC_DEVICE_INDEX from .env = {env_raw}, or host default if unset)"
        if env_raw
        else (
            " (Enter = host default — auto-picks Steam Streaming mic or Oculus WASAPI when found; "
            "or set MIC_DEVICE_HINT / MIC_DEVICE_INDEX in .env)"
        )
    )
    raw = input(
        f"\nMicrophone device index for YOUR voice (headset/USB mic){default_hint}:\n> "
    ).strip()
    if not raw:
        if env_raw:
            try:
                return int(env_raw)
            except ValueError:
                print(f"Invalid MIC_DEVICE_INDEX in .env: {env_raw!r} — using host default.")
                return None
        return None
    try:
        return int(raw)
    except ValueError:
        print(f"Not a number: {raw!r} — using host default.")
        return None


def print_playback_devices_soundcard() -> None:
    """List Windows output devices with indices for manual loopback selection."""
    if sys.platform != "win32":
        return
    try:
        import soundcard as sc
    except ImportError:
        print("(Install `soundcard` to list playback devices for screen-audio hint.)\n")
        return
    print(
        "--- Playback devices (index = first column; used for screen loopback prompt) ---"
    )
    try:
        for i, sp in enumerate(sc.all_speakers()):
            print(f"  {i}: {sp.name!r}")
    except Exception as e:
        print(f"  (could not enumerate: {e})")
    print("--- End playback devices ---\n")


def prompt_game_audio_speaker_hint() -> str | None:
    """
    Ask which playback device to capture via WASAPI loopback.

    Returns:
        A string passed to ``soundcard.get_speaker`` (full device name or substring).
        ``None`` means: use ``resolve_game_audio_speaker_hint()`` (.env + auto Steam / default).
    """
    if sys.platform != "win32":
        return None
    try:
        import soundcard as sc
    except ImportError:
        return None
    try:
        speakers = sc.all_speakers()
    except Exception as e:
        print(f"(Could not list playback devices: {e})")
        return None
    if not speakers:
        return None

    env_raw = (os.getenv("GAME_AUDIO_SPEAKER_HINT") or "").strip()
    if env_raw:
        enter_msg = (
            f"Enter = use automatic selection (.env GAME_AUDIO_SPEAKER_HINT={env_raw!r} first, "
            "then Steam default rules)"
        )
    else:
        enter_msg = (
            "Enter = use automatic selection (Steam Streaming speakers if enabled, "
            "else Windows default playback)"
        )
    raw = input(
        "\nScreen / speaker loopback — pick **playback** to tap (see index list above):\n"
        "  • type the **index** number, or\n"
        "  • type a **substring** of the device name (e.g. Steam Streaming), or\n"
        f"  • press Enter for default — {enter_msg}\n> "
    ).strip()
    if not raw:
        return None
    if raw.isdigit():
        idx = int(raw)
        if 0 <= idx < len(speakers):
            name = speakers[idx].name
            print(f"Loopback playback: index {idx} -> {name!r}\n")
            return name
        print(
            f"Invalid index {idx} (valid 0–{len(speakers) - 1}). "
            "Using automatic selection.\n"
        )
        return None
    print(f"Loopback playback: matching names containing {raw!r}\n")
    return raw


def resolve_game_audio_speaker_hint() -> str | None:
    """
    Substring for ``soundcard.get_speaker`` to choose which **playback** device to loop back.

    ``GAME_AUDIO_SPEAKER_HINT`` overrides everything if set.

    When unset, ``GAME_AUDIO_AUTO_STEAM_STREAMING`` (default **on**) uses the substring
    **Steam Streaming**, which matches **Speakers (Steam Streaming Speakers)** — the usual
    VRChat / desktop mix when using Steam VR audio. Set to **0** to use the system default
    speaker instead.
    """
    explicit = (os.getenv("GAME_AUDIO_SPEAKER_HINT") or "").strip()
    if explicit:
        return explicit
    if os.getenv("GAME_AUDIO_AUTO_STEAM_STREAMING", "1").strip().lower() in (
        "0",
        "false",
        "no",
    ):
        return None
    return "Steam Streaming"


def list_input_device_entries() -> list[tuple[int, str]]:
    """
    Return ``(portaudio_index, label)`` for each device that has input channels.

    Used by the session UI to populate a microphone dropdown.
    """
    out: list[tuple[int, str]] = []
    try:
        for i, d in enumerate(sd.query_devices()):
            if int(d.get("max_input_channels", 0) or 0) > 0:
                name = str(d.get("name", "?"))
                out.append((i, f"{i}: {name}"))
    except Exception:
        pass
    return out


def list_loopback_playback_names() -> list[str]:
    """
    Return playback device names from ``soundcard`` for WASAPI loopback selection.

    Empty if ``soundcard`` is missing or not on Windows.
    """
    if sys.platform != "win32":
        return []
    try:
        import soundcard as sc
    except ImportError:
        return []
    try:
        return [sp.name for sp in sc.all_speakers()]
    except Exception:
        return []
