"""PySide6 session window: settings, mic VAD/backlog, mic + speaker transcript panes."""

from __future__ import annotations

import json
import os
import sys
import threading
import traceback
import html
from collections import deque
from collections.abc import Callable
from pathlib import Path

import numpy as np
import sounddevice as sd

from PySide6.QtCore import QEasingCurve, QObject, QPropertyAnimation, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QColor, QCloseEvent, QPainter
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QMessageBox,
    QDoubleSpinBox,
    QGraphicsOpacityEffect,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from vrc_rt.devices import list_input_device_entries, list_loopback_playback_names
from vrc_rt.app_config import AppConfig, load_app_config, save_app_config
from vrc_rt.runtime_paths import app_runtime_dir
from vrc_rt.voice_profile import (
    build_profile_from_audio,
    load_profile,
    profile_path,
    save_profile,
)


def _session_defaults_path() -> Path:
    """Path for persisted session defaults (UI tunables/device choices)."""
    return app_runtime_dir() / "session_defaults.json"


def _load_openai_ui_config() -> AppConfig:
    """Load OpenAI-related config values saved from the UI."""
    return load_app_config()


class LoadingThrobber(QWidget):
    """Simple three-dot loading indicator for startup transitions."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._active_index = 0
        self._timer = QTimer(self)
        self._timer.setInterval(220)
        self._timer.timeout.connect(self._on_tick)
        self.setFixedSize(54, 18)

    def start(self) -> None:
        self._active_index = 0
        self._timer.start()
        self.update()

    def stop(self) -> None:
        self._timer.stop()
        self.update()

    @Slot()
    def _on_tick(self) -> None:
        self._active_index = (self._active_index + 1) % 3
        self.update()

    def paintEvent(self, event) -> None:  # type: ignore[override]
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        active = QColor("#ecf0f1")
        inactive = QColor("#6b7280")
        y = self.height() / 2.0
        for idx, x in enumerate((9.0, 27.0, 45.0)):
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(active if idx == self._active_index else inactive)
            radius = 5.0 if idx == self._active_index else 3.5
            painter.drawEllipse(int(x - radius), int(y - radius), int(radius * 2), int(radius * 2))


class StartupLoadingOverlay(QWidget):
    """Compact loading panel shown under the mic status box while startup completes."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(
            "background-color: rgba(17, 24, 39, 238);"
            "border: 1px solid rgba(148, 163, 184, 90);"
            "border-radius: 14px;"
        )
        self._opacity = QGraphicsOpacityEffect(self)
        self._opacity.setOpacity(1.0)
        self.setGraphicsEffect(self._opacity)
        self._fade = QPropertyAnimation(self._opacity, b"opacity", self)
        self._fade.setDuration(380)
        self._fade.setEasingCurve(QEasingCurve.Type.InOutCubic)
        self._fade.finished.connect(self._on_fade_finished)
        self._fading_out = False

        card_layout = QVBoxLayout(self)
        card_layout.setContentsMargins(18, 16, 18, 16)
        card_layout.setSpacing(8)

        title = QLabel("Starting session")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("color: #f8fafc; font-size: 14px; font-weight: 600;")
        card_layout.addWidget(title)

        self._throbber = LoadingThrobber()
        card_layout.addWidget(self._throbber, alignment=Qt.AlignmentFlag.AlignHCenter)

        msg = QLabel("Loading AI models and voice recognition models, please wait a moment.")
        msg.setWordWrap(True)
        msg.setAlignment(Qt.AlignmentFlag.AlignCenter)
        msg.setStyleSheet("color: #cbd5e1; font-size: 12px;")
        card_layout.addWidget(msg)
        self.hide()

    def show_loading(self) -> None:
        self._fading_out = False
        self._fade.stop()
        self._opacity.setOpacity(1.0)
        self._throbber.start()
        self.show()

    def fade_out(self) -> None:
        if not self.isVisible() or self._fading_out:
            return
        self._fading_out = True
        self._throbber.stop()
        self._fade.stop()
        self._fade.setStartValue(float(self._opacity.opacity()))
        self._fade.setEndValue(0.0)
        self._fade.start()

    def force_hide(self) -> None:
        self._fade.stop()
        self._throbber.stop()
        self._fading_out = False
        self._opacity.setOpacity(0.0)
        self.hide()

    @Slot()
    def _on_fade_finished(self) -> None:
        if self._fading_out:
            self.hide()
            self._opacity.setOpacity(1.0)
            self._fading_out = False

class GameTranslationTypewriter(QObject):
    """
    Queues speaker English lines and types them one character at a time into a text edit.

    Pacing spreads over each clip's audio duration (seconds). New lines wait until the
    current line finishes typing. ``speed_getter`` returns a multiplier (>1 = faster).
    """

    def __init__(
        self,
        edit: QPlainTextEdit,
        speed_getter: Callable[[], float],
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._edit = edit
        self._speed_getter = speed_getter
        self._queue: deque[tuple[str, float]] = deque()
        self._line: str = ""
        self._pos: int = 0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._on_tick)

    @Slot(str, float)
    def enqueue(self, text: str, utterance_duration_sec: float) -> None:
        """Add a translated line; typing starts when the previous line has finished."""
        line = (text or "").strip()
        if not line:
            return
        self._queue.append((line, max(0.05, float(utterance_duration_sec))))
        if not self._timer.isActive():
            self._start_next_line()

    def _start_next_line(self) -> None:
        """Pop the next line from the queue and begin the timer for per-character output."""
        if not self._queue:
            return
        self._line, dur_sec = self._queue.popleft()
        self._pos = 0
        n = max(len(self._line), 1)
        try:
            speed = max(0.1, float(self._speed_getter()))
        except Exception:
            speed = 1.0
        ms_total = max(400.0, min(120_000.0, dur_sec * 1000.0)) / speed
        ms_per = ms_total / float(n)
        ms_per = max(2.0, min(120.0, ms_per))
        self._timer.setInterval(int(ms_per))
        self._timer.start()

    def _on_tick(self) -> None:
        """Insert one character, or finish the line and start the next queued line."""
        if self._pos >= len(self._line):
            self._edit.insertPlainText("\n")
            self._timer.stop()
            self._line = ""
            self._pos = 0
            if self._queue:
                self._start_next_line()
            self._scroll_bottom()
            return
        ch = self._line[self._pos]
        self._edit.insertPlainText(ch)
        self._pos += 1
        self._scroll_bottom()

    def _scroll_bottom(self) -> None:
        """Keep the caret at the end of the log while typing."""
        sb = self._edit.verticalScrollBar()
        sb.setValue(sb.maximum())

    def flush_and_stop(self) -> None:
        """
        Stop the animation and print any partial or queued text immediately (e.g. session end).

        Ensures nothing stays stuck in the queue when capture stops.
        """
        self._timer.stop()
        if self._pos < len(self._line):
            self._edit.insertPlainText(self._line[self._pos :])
        self._line = ""
        self._pos = 0
        while self._queue:
            t, _ = self._queue.popleft()
            self._edit.insertPlainText(t + "\n")
        self._scroll_bottom()

    def reset_for_new_session(self) -> None:
        """Clear the widget and internal state when starting a new run."""
        self._timer.stop()
        self._queue.clear()
        self._line = ""
        self._pos = 0
        self._edit.clear()


def _default_end_silence_ms_spin() -> int:
    """
    Initial value for the utterance silence spinbox; matches ``END_SILENCE_MS`` in ``.env``
    and ``vrc_rt.main._end_silence_ms_from_env`` (default 450 ms).
    """
    raw = (os.getenv("END_SILENCE_MS") or "").strip()
    if not raw:
        return 450
    try:
        v = float(raw)
        return int(max(50, min(10000, round(v))))
    except ValueError:
        return 450


def _default_typewriter_speed() -> float:
    """Initial speaker typewriter multiplier; ``GAME_TYPEWRITER_SPEED`` in ``.env`` (default 1.0)."""
    raw = (os.getenv("GAME_TYPEWRITER_SPEED") or "").strip()
    if not raw:
        return 1.0
    try:
        return max(0.1, min(20.0, float(raw)))
    except ValueError:
        return 1.0


def _default_voice_profile_enabled() -> bool:
    """Initial UI toggle state for mic profile filter (VOICE_PROFILE_ENABLED, default off)."""
    return (os.getenv("VOICE_PROFILE_ENABLED") or "").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def _default_voice_profile_strictness() -> float:
    """Initial profile strictness/tolerance multiplier (VOICE_PROFILE_STRICTNESS, default 1.0)."""
    raw = (os.getenv("VOICE_PROFILE_STRICTNESS") or "").strip()
    if not raw:
        return 1.0
    try:
        return max(0.25, min(4.0, float(raw)))
    except ValueError:
        return 1.0


class VoiceProfileDialog(QDialog):
    """Separate panel to record and save a mic voice profile from multiple phrases."""

    _record_done = Signal(bool, str)

    def __init__(self, mic_device_getter: Callable[[], int | None], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._mic_device_getter = mic_device_getter
        self._recording = False
        self.setWindowTitle("Record voice profile")
        self.setMinimumWidth(520)
        layout = QVBoxLayout(self)
        layout.addWidget(
            QLabel(
                "Read these five lines naturally while recording:\n"
                "1) Hello everyone, nice to meet you.\n"
                "2) I am speaking clearly so the mic filter learns my voice.\n"
                "3) Could you repeat that one more time, please?\n"
                "4) Thanks, I will translate what I hear in just a moment.\n"
                "5) Let us keep chatting and have a great time.\n\n"
                "The app stores voice frequency characteristics and can then filter non-matching speech/noise."
            )
        )
        self._status = QLabel(self._profile_status_text())
        self._status.setWordWrap(True)
        layout.addWidget(self._status)
        self._btn_record = QPushButton("Record profile (20s)")
        self._btn_record.clicked.connect(self._on_record)
        layout.addWidget(self._btn_record)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._record_done.connect(self._on_record_done)

    def _profile_status_text(self) -> str:
        p = profile_path()
        if load_profile() is None:
            return f"Profile: not found ({p})"
        return f"Profile: loaded ({p})"

    @Slot()
    def _on_record(self) -> None:
        if self._recording:
            return
        self._recording = True
        self._btn_record.setEnabled(False)
        self._status.setText("Recording... speak all five calibration lines now.")
        dev = self._mic_device_getter()
        threading.Thread(
            target=self._record_worker,
            args=(dev,),
            daemon=True,
            name="voice-profile-record",
        ).start()

    def _record_worker(self, mic_dev: int | None) -> None:
        try:
            sr = 16000
            seconds = 20.0
            n = max(1, int(round(sr * seconds)))
            data = sd.rec(
                n,
                samplerate=sr,
                channels=1,
                dtype=np.float32,
                device=mic_dev,
            )
            sd.wait()
            audio = np.asarray(data, dtype=np.float32).reshape(-1)
            prof = build_profile_from_audio(audio, sr)
            save_profile(prof)
            self._record_done.emit(
                True,
                f"Saved. centroid={prof['centroid_mean_hz']:.1f}Hz, "
                f"peak={prof['peak_mean_hz']:.1f}Hz, frames={int(prof['frames_used'])}.",
            )
        except Exception as e:
            self._record_done.emit(False, f"Recording failed: {e}")

    @Slot(bool, str)
    def _on_record_done(self, ok: bool, msg: str) -> None:
        self._recording = False
        self._btn_record.setEnabled(True)
        prefix = "Voice profile saved. " if ok else "Voice profile error. "
        self._status.setText(prefix + msg + "\n" + self._profile_status_text())


class SessionEmitter(QObject):
    """Thread-safe: pipeline threads emit lines; UI updates via Qt signals."""

    session_audio_ready = Signal()
    network_error = Signal(str)
    voice_changed = Signal(bool)
    backlog_changed = Signal(int)
    mic_transcript = Signal(str)
    mic_translation = Signal(str)
    mic_context_preview = Signal(str, str)
    game_transcript = Signal(str)
    game_translation = Signal(str, float)
    game_summary = Signal(str)
    session_finished = Signal()

    def notify_voice(self, speaking: bool) -> None:
        """Current block voice gate (from RMS vs threshold)."""
        self.voice_changed.emit(speaking)

    def notify_backlog(self, pending: int) -> None:
        """Utterances queued for ASR + translate + send (including in flight)."""
        self.backlog_changed.emit(pending)

    def notify_session_audio_ready(self) -> None:
        """Signals that capture/workers are running and audio can start flowing."""
        self.session_audio_ready.emit()

    def notify_network_error(self, message: str) -> None:
        """Forward an internet/API connectivity error to the UI."""
        self.network_error.emit(message)


class SessionWindow(QWidget):
    """
    Three-column layout: heard logs (left), session settings + mic status (center),
    translation logs (right). Mic and speakers each use a vertical pair of tall panes
    on the left and right.
    """

    def __init__(
        self,
        emitter: SessionEmitter,
        run_session_fn: Callable[..., None],
    ) -> None:
        super().__init__()
        self._emitter = emitter
        self._run_session_fn = run_session_fn
        self._stop_event: threading.Event | None = None
        self._session_thread: threading.Thread | None = None
        self._vad_speaking_visual: bool = False
        self._startup_overlay: StartupLoadingOverlay | None = None
        self._network_error_visible: bool = False
        self._summary_panel_open: bool = False

        self.setWindowTitle("VRChat realtime translation")
        self.setMinimumSize(1080, 830)

        root = QHBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)

        # --- Left: heard (mic + speakers), full height, side by side with translations ---
        left_split = QSplitter(Qt.Orientation.Vertical)
        mic_heard_box = QGroupBox("Mic — heard (transcript)")
        mic_heard_l = QVBoxLayout(mic_heard_box)
        self._mic_heard = QPlainTextEdit()
        self._mic_heard.setReadOnly(True)
        self._mic_heard.setPlaceholderText("Deepgram output for your mic…")
        mic_heard_l.addWidget(self._mic_heard)

        game_heard_box = QGroupBox("Speakers — heard (transcript)")
        game_heard_l = QVBoxLayout(game_heard_box)
        self._game_heard = QPlainTextEdit()
        self._game_heard.setReadOnly(True)
        self._game_heard.setPlaceholderText("Whisper output from speaker capture…")
        game_heard_l.addWidget(self._game_heard)

        left_split.addWidget(mic_heard_box)
        left_split.addWidget(game_heard_box)
        left_split.setStretchFactor(0, 1)
        left_split.setStretchFactor(1, 1)

        self._speaker_summary_panel = QGroupBox("Speakers - likely meaning summary")
        summary_l = QVBoxLayout(self._speaker_summary_panel)
        self._game_summary = QPlainTextEdit()
        self._game_summary.setReadOnly(True)
        self._game_summary.setPlaceholderText(
            "A cleaner summary of what the speaker most likely meant will appear here..."
        )
        summary_l.addWidget(self._game_summary)
        self._speaker_summary_panel.setMinimumWidth(260)
        self._speaker_summary_panel.setVisible(False)

        # --- Center: session controls + VAD (fixed-ish width, vertically centered) ---
        center = QWidget()
        center.setMinimumWidth(280)
        center.setMaximumWidth(440)
        center_l = QVBoxLayout(center)
        center_l.addStretch(1)

        tabs = QTabWidget()
        session_tab = QWidget()
        session_tab_layout = QVBoxLayout(session_tab)
        session_tab_layout.setContentsMargins(0, 0, 0, 0)
        settings = QGroupBox("Session")
        form = QFormLayout(settings)
        _default_lang = (os.getenv("MIC_TARGET_LANGUAGE") or "Japanese").strip()
        self._lang_edit = QLineEdit(_default_lang)
        self._lang_edit.setPlaceholderText("Target language for your mic (e.g. Japanese)")
        form.addRow("Translate mic to:", self._lang_edit)

        self._mic_combo = QComboBox()
        self._mic_combo.setMinimumWidth(240)
        self._populate_mic_combo()
        form.addRow("Microphone:", self._mic_combo)

        self._spk_combo = QComboBox()
        self._spk_combo.setMinimumWidth(240)
        self._populate_spk_combo()
        screen_on = os.getenv("ENABLE_SCREEN_AUDIO", "1").strip().lower() not in (
            "0",
            "false",
            "no",
            "",
        )
        if sys.platform == "win32" and screen_on:
            form.addRow("Speaker loopback:", self._spk_combo)
        else:
            self._spk_combo.setEnabled(False)
            _why = (
                " (ENABLE_SCREEN_AUDIO=0)"
                if not screen_on
                else " (Windows only)"
            )
            form.addRow("Speaker loopback:", QLabel(f"Unavailable{_why}"))

        self._end_silence_spin = QSpinBox()
        self._end_silence_spin.setRange(50, 10000)
        self._end_silence_spin.setSingleStep(50)
        self._end_silence_spin.setSuffix(" ms")
        self._end_silence_spin.setValue(_default_end_silence_ms_spin())
        self._end_silence_spin.setToolTip(
            "Duration of silence required to close the current speech block and send it to "
            "the transcription backend (Deepgram for mic, Whisper for speaker capture). "
            "Increase if sentences split too early; "
            "decrease to flush sooner. Same as END_SILENCE_MS in .env for the default value."
        )
        form.addRow("Silence ends sentence:", self._end_silence_spin)

        self._typewriter_speed_spin = QDoubleSpinBox()
        self._typewriter_speed_spin.setRange(0.1, 10.0)
        self._typewriter_speed_spin.setSingleStep(0.1)
        self._typewriter_speed_spin.setDecimals(2)
        self._typewriter_speed_spin.setSuffix(" ×")
        self._typewriter_speed_spin.setValue(_default_typewriter_speed())
        self._typewriter_speed_spin.setToolTip(
            "Multiplier for speaker English typewriter pacing (1.0 = match each clip’s length). "
            "Higher = faster typing; lower = slower. Applies when each new line starts typing. "
            "Default from GAME_TYPEWRITER_SPEED in .env."
        )
        form.addRow("Speaker typewriter speed:", self._typewriter_speed_spin)

        self._voice_profile_check = QCheckBox("Use mic voice profile filter")
        self._voice_profile_check.setChecked(_default_voice_profile_enabled())
        self._voice_profile_check.setToolTip(
            "When enabled, mic blocks must pass RMS and match the saved voice profile."
        )
        form.addRow(self._voice_profile_check)

        self._voice_profile_strictness_spin = QDoubleSpinBox()
        self._voice_profile_strictness_spin.setRange(0.25, 4.0)
        self._voice_profile_strictness_spin.setSingleStep(0.1)
        self._voice_profile_strictness_spin.setDecimals(2)
        self._voice_profile_strictness_spin.setSuffix(" ×")
        self._voice_profile_strictness_spin.setValue(_default_voice_profile_strictness())
        self._voice_profile_strictness_spin.setToolTip(
            "Tolerance multiplier for profile match. Higher is more permissive."
        )
        form.addRow("Voice profile tolerance:", self._voice_profile_strictness_spin)

        self._btn_voice_profile = QPushButton("Open voice profile panel")
        self._btn_voice_profile.clicked.connect(self._open_voice_profile_dialog)
        form.addRow(self._btn_voice_profile)

        self._btn_actions_toggle = QPushButton("Actions ▾")
        self._btn_actions_toggle.setCheckable(True)
        self._btn_actions_toggle.setChecked(False)
        form.addRow(self._btn_actions_toggle)

        self._actions_panel = QWidget()
        actions_l = QVBoxLayout(self._actions_panel)
        actions_l.setContentsMargins(0, 0, 0, 0)
        actions_l.setSpacing(6)
        self._btn_start = QPushButton("Start")
        self._btn_stop = QPushButton("Stop")
        self._btn_stop.setEnabled(False)
        self._btn_refresh = QPushButton("Refresh devices")
        self._btn_clear_text = QPushButton("Clear text")
        self._btn_save_defaults = QPushButton("Save defaults")
        actions_l.addWidget(self._btn_start)
        actions_l.addWidget(self._btn_stop)
        actions_l.addWidget(self._btn_refresh)
        actions_l.addWidget(self._btn_clear_text)
        actions_l.addWidget(self._btn_save_defaults)
        self._actions_panel.setVisible(False)
        form.addRow(self._actions_panel)
        session_tab_layout.addWidget(settings)
        tabs.addTab(session_tab, "Settings")

        api_tab = QWidget()
        api_tab_layout = QVBoxLayout(api_tab)
        api_tab_layout.setContentsMargins(0, 0, 0, 0)
        api_group = QGroupBox("APIs")
        api_form = QFormLayout(api_group)
        cfg = _load_openai_ui_config()
        self._api_key_edit = QLineEdit()
        self._api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self._api_key_edit.setPlaceholderText("sk-...")
        self._api_key_edit.setText(cfg.openai_api_key)
        self._api_key_edit.setToolTip(
            "Stored locally in OSC/app_config.json. Do not share this key."
        )
        api_form.addRow("OpenAI API key:", self._api_key_edit)
        self._translation_model_edit = QLineEdit()
        self._translation_model_edit.setPlaceholderText("gpt-5.4-nano")
        self._translation_model_edit.setText(cfg.openai_translation_model or "gpt-5.4-nano")
        self._translation_model_edit.setToolTip("Model used for text translation.")
        api_form.addRow("OpenAI translation model:", self._translation_model_edit)
        self._deepgram_api_key_edit = QLineEdit()
        self._deepgram_api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self._deepgram_api_key_edit.setPlaceholderText("Deepgram API key")
        self._deepgram_api_key_edit.setText(cfg.deepgram_api_key)
        self._deepgram_api_key_edit.setToolTip(
            "Stored locally in OSC/app_config.json. Used only for microphone transcription."
        )
        api_form.addRow("Deepgram API key:", self._deepgram_api_key_edit)
        self._deepgram_model_edit = QLineEdit()
        self._deepgram_model_edit.setPlaceholderText("nova-3")
        self._deepgram_model_edit.setText(cfg.deepgram_model or "nova-3")
        self._deepgram_model_edit.setToolTip("Model used for microphone speech transcription.")
        api_form.addRow("Deepgram mic model:", self._deepgram_model_edit)
        self._deepgram_language_edit = QLineEdit()
        self._deepgram_language_edit.setPlaceholderText("Optional, e.g. en, ja")
        self._deepgram_language_edit.setText(cfg.deepgram_language or "en")
        self._deepgram_language_edit.setToolTip("Optional microphone transcription language hint.")
        api_form.addRow("Deepgram mic language:", self._deepgram_language_edit)
        self._whisper_model_edit = QLineEdit()
        self._whisper_model_edit.setPlaceholderText("whisper-1")
        self._whisper_model_edit.setText(cfg.whisper_api_model or "whisper-1")
        self._whisper_model_edit.setToolTip("Model used for speaker/loopback speech transcription.")
        api_form.addRow("Whisper speaker model:", self._whisper_model_edit)
        self._whisper_language_edit = QLineEdit()
        self._whisper_language_edit.setPlaceholderText("Optional, e.g. en, ja")
        self._whisper_language_edit.setText(cfg.whisper_api_language or "")
        self._whisper_language_edit.setToolTip("Optional speaker transcription language hint.")
        api_form.addRow("Whisper speaker language:", self._whisper_language_edit)
        self._btn_save_api_key = QPushButton("Save API settings")
        self._btn_save_api_key.clicked.connect(self._on_save_api_key)
        api_form.addRow(self._btn_save_api_key)
        api_tab_layout.addWidget(api_group)
        api_tab_layout.addStretch(1)
        tabs.addTab(api_tab, "API")
        self._btn_summary_toggle = QPushButton("Summary")
        self._btn_summary_toggle.setCheckable(True)
        self._btn_summary_toggle.setMaximumWidth(84)
        self._btn_summary_toggle.setToolTip(
            "Show or hide the speaker meaning summary panel on the left."
        )
        tabs.setCornerWidget(self._btn_summary_toggle, Qt.Corner.TopRightCorner)
        center_l.addWidget(tabs)

        status = QGroupBox("Mic status")
        status_l = QVBoxLayout(status)
        self._vad_label = QLabel("Voice activity: —")
        self._vad_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._vad_label.setMinimumHeight(48)
        self._queue_label = QLabel("Sentences queued: 0")
        self._queue_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._context_label = QLabel(
            "<b>Mic translator context</b><br>"
            "<span style='color:#95a5a6;'>Remembered previous utterances appear here.</span>"
        )
        self._context_label.setWordWrap(True)
        self._context_label.setTextFormat(Qt.TextFormat.RichText)
        self._context_label.setStyleSheet(
            "background-color: #1f2933; color: #ecf0f1; "
            "padding: 8px; border-radius: 6px;"
        )
        status_l.addWidget(self._vad_label)
        status_l.addWidget(self._queue_label)
        status_l.addWidget(self._context_label)
        center_l.addWidget(status)
        self._startup_overlay = StartupLoadingOverlay(center)
        center_l.addWidget(self._startup_overlay)
        center_l.addStretch(1)

        # --- Right: translations (mic + speakers) ---
        right_split = QSplitter(Qt.Orientation.Vertical)
        mic_tr_box = QGroupBox("Mic — translation (VRChat)")
        mic_tr_l = QVBoxLayout(mic_tr_box)
        self._mic_tr = QPlainTextEdit()
        self._mic_tr.setReadOnly(True)
        self._mic_tr.setPlaceholderText("Translated lines sent to VRChat…")
        mic_tr_l.addWidget(self._mic_tr)

        game_tr_box = QGroupBox("Speakers — translation (English)")
        game_tr_l = QVBoxLayout(game_tr_box)
        self._game_tr = QPlainTextEdit()
        self._game_tr.setReadOnly(True)
        self._game_tr.setPlaceholderText(
            "English lines type in one character at a time (paced to each clip); "
            "new lines wait in a queue…"
        )
        game_tr_l.addWidget(self._game_tr)
        self._game_typewriter = GameTranslationTypewriter(
            self._game_tr,
            speed_getter=lambda: float(self._typewriter_speed_spin.value()),
            parent=self,
        )

        right_split.addWidget(mic_tr_box)
        right_split.addWidget(game_tr_box)
        right_split.setStretchFactor(0, 1)
        right_split.setStretchFactor(1, 1)

        main_split = QSplitter(Qt.Orientation.Horizontal)
        self._main_split = main_split
        main_split.addWidget(left_split)
        main_split.addWidget(center)
        main_split.addWidget(right_split)
        main_split.addWidget(self._speaker_summary_panel)
        main_split.setStretchFactor(0, 2)
        main_split.setStretchFactor(1, 0)
        main_split.setStretchFactor(2, 2)
        main_split.setStretchFactor(3, 1)
        main_split.setSizes([420, 340, 420, 0])
        root.addWidget(main_split, stretch=1)

        emitter.session_audio_ready.connect(self._on_session_audio_ready)
        emitter.network_error.connect(self._on_network_error)
        emitter.voice_changed.connect(self._apply_vad)
        emitter.backlog_changed.connect(self._apply_backlog)
        emitter.mic_transcript.connect(self._append_mic_heard)
        emitter.mic_translation.connect(self._append_mic_tr)
        emitter.mic_context_preview.connect(self._apply_mic_context_preview)
        emitter.game_transcript.connect(self._append_game_heard)
        emitter.game_translation.connect(self._game_typewriter.enqueue)
        emitter.game_summary.connect(self._append_game_summary)
        emitter.session_finished.connect(self._on_session_finished)

        self._btn_start.clicked.connect(self._on_start)
        self._btn_stop.clicked.connect(self._on_stop)
        self._btn_refresh.clicked.connect(self._on_refresh_devices)
        self._btn_clear_text.clicked.connect(self._on_clear_text)
        self._btn_save_defaults.clicked.connect(self._on_save_defaults)
        self._btn_actions_toggle.toggled.connect(self._toggle_actions_panel)
        self._btn_summary_toggle.toggled.connect(self._toggle_summary_panel)

        self._load_session_defaults()

        self._set_vad_visual(False)
        self._apply_backlog(0)

    @Slot(bool)
    def _toggle_actions_panel(self, expanded: bool) -> None:
        """Expand/collapse the actions panel so controls stay readable on narrow layouts."""
        self._actions_panel.setVisible(bool(expanded))
        self._btn_actions_toggle.setText("Actions ▴" if expanded else "Actions ▾")

    def _populate_mic_combo(self) -> None:
        """Fill the mic dropdown from PortAudio."""
        self._mic_combo.clear()
        self._mic_combo.addItem("Host default (use Sound settings / .env)", None)
        for idx, label in list_input_device_entries():
            self._mic_combo.addItem(label, idx)

    def _populate_spk_combo(self) -> None:
        """Fill loopback playback dropdown from soundcard (Windows)."""
        self._spk_combo.clear()
        self._spk_combo.addItem("Automatic (.env / Steam rules)", None)
        for name in list_loopback_playback_names():
            self._spk_combo.addItem(name, name)

    def _selected_mic_device(self) -> int | None:
        """Current mic device selection from the dropdown (None = host default)."""
        d = self._mic_combo.currentData()
        return int(d) if d is not None else None

    def _collect_session_defaults(self) -> dict[str, object]:
        """Capture current UI session settings for persistence."""
        return {
            "mic_target_language": self._lang_edit.text().strip(),
            "mic_device_index": self._selected_mic_device(),
            "speaker_hint": self._spk_combo.currentData(),
            "end_silence_ms": int(self._end_silence_spin.value()),
            "speaker_typewriter_speed": float(self._typewriter_speed_spin.value()),
            "use_voice_profile_filter": bool(self._voice_profile_check.isChecked()),
            "voice_profile_tolerance": float(self._voice_profile_strictness_spin.value()),
            "speaker_summary_panel_open": bool(self._summary_panel_open),
        }

    def _save_session_defaults(self) -> None:
        """Write current session defaults to ``session_defaults.json``."""
        p = _session_defaults_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(self._collect_session_defaults(), indent=2),
            encoding="utf-8",
        )

    def _load_session_defaults(self) -> None:
        """Load persisted defaults if available; otherwise keep env-based defaults."""
        p = _session_defaults_path()
        if not p.exists():
            return
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return
            lang = str(raw.get("mic_target_language", "") or "").strip()
            if lang:
                self._lang_edit.setText(lang)
            _select_data(self._mic_combo, raw.get("mic_device_index", None))
            _select_data(self._spk_combo, raw.get("speaker_hint", None))
            self._end_silence_spin.setValue(
                max(50, min(10000, int(raw.get("end_silence_ms", self._end_silence_spin.value()))))
            )
            self._typewriter_speed_spin.setValue(
                max(0.1, min(10.0, float(raw.get("speaker_typewriter_speed", self._typewriter_speed_spin.value()))))
            )
            self._voice_profile_check.setChecked(
                bool(raw.get("use_voice_profile_filter", self._voice_profile_check.isChecked()))
            )
            self._voice_profile_strictness_spin.setValue(
                max(
                    0.25,
                    min(
                        4.0,
                        float(
                            raw.get(
                                "voice_profile_tolerance",
                                self._voice_profile_strictness_spin.value(),
                            )
                        ),
                    ),
                )
            )
            self._btn_summary_toggle.setChecked(bool(raw.get("speaker_summary_panel_open", False)))
        except Exception:
            pass

    @Slot()
    def _open_voice_profile_dialog(self) -> None:
        """Open a separate panel to record/update the mic voice profile."""
        dlg = VoiceProfileDialog(self._selected_mic_device, parent=self)
        dlg.exec()

    @Slot()
    def _on_save_defaults(self) -> None:
        """Persist current UI session defaults to disk."""
        self._save_session_defaults()

    @Slot()
    def _on_save_api_key(self) -> None:
        """Save API settings entered in UI to app_config.json for subsequent runs."""
        raw = self._api_key_edit.text().strip()
        if not raw:
            QMessageBox.warning(self, "Missing API key", "Enter an OpenAI API key before saving.")
            return
        dg_raw = self._deepgram_api_key_edit.text().strip()
        if not dg_raw:
            QMessageBox.warning(self, "Missing API key", "Enter a Deepgram API key before saving.")
            return
        try:
            save_app_config(
                AppConfig(
                    openai_api_key=raw,
                    openai_translation_model=self._translation_model_edit.text().strip() or "gpt-5.4-nano",
                    whisper_api_model=self._whisper_model_edit.text().strip() or "whisper-1",
                    whisper_api_language=self._whisper_language_edit.text().strip(),
                    deepgram_api_key=dg_raw,
                    deepgram_model=self._deepgram_model_edit.text().strip() or "nova-3",
                    deepgram_language=self._deepgram_language_edit.text().strip() or "en",
                )
            )
            QMessageBox.information(
                self,
                "Saved",
                "API settings have been saved to app_config.json.",
            )
        except Exception as e:
            QMessageBox.critical(self, "Save failed", f"Could not write app_config.json:\n{e}")

    @Slot()
    def _on_clear_text(self) -> None:
        """Clear transcript/translation panes while preserving all session parameter inputs."""
        self._mic_heard.clear()
        self._mic_tr.clear()
        self._game_heard.clear()
        self._game_summary.clear()
        self._game_typewriter.reset_for_new_session()
        self._apply_mic_context_preview("", "")

    @Slot()
    def _on_refresh_devices(self) -> None:
        """Reload capture and playback lists without restarting the app."""
        cur_mic = self._mic_combo.currentData()
        cur_spk = self._spk_combo.currentData()
        self._populate_mic_combo()
        self._populate_spk_combo()
        _select_data(self._mic_combo, cur_mic)
        _select_data(self._spk_combo, cur_spk)

    @Slot()
    def _on_start(self) -> None:
        """Start the realtime session in a background thread."""
        if self._session_thread is not None and self._session_thread.is_alive():
            return
        lang = self._lang_edit.text().strip() or (os.getenv("MIC_TARGET_LANGUAGE") or "Japanese").strip()
        mic_dev = self._selected_mic_device()
        spk_hint = self._spk_combo.currentData()
        self._save_session_defaults()
        self._stop_event = threading.Event()
        self._btn_start.setEnabled(False)
        self._btn_stop.setEnabled(True)
        self._lang_edit.setEnabled(False)
        self._mic_combo.setEnabled(False)
        self._spk_combo.setEnabled(False)
        self._end_silence_spin.setEnabled(False)
        self._voice_profile_check.setEnabled(False)
        self._voice_profile_strictness_spin.setEnabled(False)
        self._btn_voice_profile.setEnabled(False)
        self._btn_clear_text.setEnabled(False)
        self._btn_save_defaults.setEnabled(False)
        self._game_typewriter.reset_for_new_session()
        self._apply_mic_context_preview("", "")
        if self._startup_overlay is not None:
            self._startup_overlay.show_loading()
        em = self._emitter
        run_fn = self._run_session_fn
        stop_ev = self._stop_event

        def worker() -> None:
            try:
                run_fn(
                    session_audio_ready_callback=em.notify_session_audio_ready,
                    network_error_callback=em.notify_network_error,
                    voice_activity_callback=em.notify_voice,
                    mic_backlog_callback=em.notify_backlog,
                    mic_transcript_callback=em.mic_transcript.emit,
                    mic_translation_callback=em.mic_translation.emit,
                    mic_context_callback=em.mic_context_preview.emit,
                    game_transcript_callback=em.game_transcript.emit,
                    game_translation_callback=em.game_translation.emit,
                    game_summary_callback=em.game_summary.emit,
                    mic_target_language=lang,
                    mic_device_index_override=mic_dev,
                    game_speaker_hint_override=spk_hint,
                    end_silence_ms=float(self._end_silence_spin.value()),
                    use_voice_profile_filter=self._voice_profile_check.isChecked(),
                    voice_profile_strictness=float(self._voice_profile_strictness_spin.value()),
                    stop_event=stop_ev,
                    skip_console_prompts=True,
                )
            except Exception:
                traceback.print_exc()
            finally:
                em.session_finished.emit()

        self._session_thread = threading.Thread(target=worker, name="vrc-rt-session", daemon=True)
        self._session_thread.start()

    @Slot()
    def _on_session_audio_ready(self) -> None:
        """Fade out the startup overlay once capture and workers are live."""
        if self._startup_overlay is not None:
            self._startup_overlay.fade_out()

    @Slot(str)
    def _on_network_error(self, message: str) -> None:
        """Show a clear UI error when internet/API connectivity fails."""
        if self._startup_overlay is not None:
            self._startup_overlay.force_hide()
        if self._network_error_visible:
            return
        self._network_error_visible = True
        try:
            QMessageBox.critical(self, "Network error", message)
        finally:
            self._network_error_visible = False

    @Slot()
    def _on_stop(self) -> None:
        """Signal the session thread to shut down capture and workers."""
        if self._stop_event is not None:
            self._stop_event.set()

    @Slot()
    def _on_session_finished(self) -> None:
        """Re-enable controls after the session thread returns."""
        if self._startup_overlay is not None:
            self._startup_overlay.force_hide()
        self._game_typewriter.flush_and_stop()
        self._btn_start.setEnabled(True)
        self._btn_stop.setEnabled(False)
        self._lang_edit.setEnabled(True)
        self._mic_combo.setEnabled(True)
        self._end_silence_spin.setEnabled(True)
        self._voice_profile_check.setEnabled(True)
        self._voice_profile_strictness_spin.setEnabled(True)
        self._btn_voice_profile.setEnabled(True)
        self._btn_clear_text.setEnabled(True)
        self._btn_save_defaults.setEnabled(True)
        screen_on = os.getenv("ENABLE_SCREEN_AUDIO", "1").strip().lower() not in (
            "0",
            "false",
            "no",
            "",
        )
        self._spk_combo.setEnabled(sys.platform == "win32" and screen_on)
        self._stop_event = None
        self._session_thread = None

    def closeEvent(self, event: QCloseEvent) -> None:
        """Stop capture and wait for the worker so PortAudio/soundcard shut down cleanly."""
        if (
            self._stop_event is not None
            and self._session_thread is not None
            and self._session_thread.is_alive()
        ):
            self._stop_event.set()
            self._session_thread.join(timeout=120.0)
        super().closeEvent(event)

    @Slot(bool)
    def _apply_vad(self, speaking: bool) -> None:
        """Reflect current combined voice activity (RMS + profile match when enabled)."""
        self._set_vad_visual(speaking)

    def _set_vad_visual(self, speaking: bool) -> None:
        """Render the activity label only when the visual state actually changes."""
        if self._vad_speaking_visual == speaking:
            return
        self._vad_speaking_visual = speaking
        if speaking:
            self._vad_label.setText("Voice activity: ON")
            self._vad_label.setStyleSheet(
                "background-color: #27ae60; color: white; "
                "font-size: 13px; padding: 12px; border-radius: 6px;"
            )
        else:
            self._vad_label.setText("Voice activity: OFF")
            self._vad_label.setStyleSheet(
                "background-color: #7f8c8d; color: white; "
                "font-size: 13px; padding: 12px; border-radius: 6px;"
            )

    @Slot(int)
    def _apply_backlog(self, n: int) -> None:
        self._queue_label.setText(
            f"Sentences queued (ASR/translate): {max(0, int(n))}"
        )

    @Slot(str)
    def _append_mic_heard(self, text: str) -> None:
        self._mic_heard.appendPlainText(text)

    @Slot(str)
    def _append_mic_tr(self, text: str) -> None:
        self._mic_tr.appendPlainText(text)

    @Slot(str)
    def _append_game_heard(self, text: str) -> None:
        self._game_heard.appendPlainText(text)

    @Slot(str)
    def _append_game_summary(self, text: str) -> None:
        self._game_summary.setPlainText(text or "")

    @Slot(bool)
    def _toggle_summary_panel(self, expanded: bool) -> None:
        """Show/hide the speaker meaning summary panel on the right side."""
        self._summary_panel_open = bool(expanded)
        self._speaker_summary_panel.setVisible(self._summary_panel_open)
        if not self._summary_panel_open:
            self._main_split.setSizes([420, 340, 420, 0])
            return
        sizes = self._main_split.sizes()
        if len(sizes) != 4:
            self._main_split.setSizes([420, 340, 360, 320])
            return
        self._main_split.setSizes(
            [
                max(320, sizes[0]),
                max(300, sizes[1]),
                max(320, sizes[2]),
                max(280, sizes[3] or 320),
            ]
        )

    @Slot(str, str)
    def _apply_mic_context_preview(self, previous_text: str, current_text: str) -> None:
        """Render remembered mic utterances and current utterance with distinct colors."""
        prev_lines = [ln.strip() for ln in (previous_text or "").splitlines() if ln.strip()]
        if prev_lines:
            prev_html = "<br>".join(
                f"<span style='color:#95a5a6;'>&bull; {html.escape(line)}</span>"
                for line in prev_lines
            )
        else:
            prev_html = "<span style='color:#95a5a6;'>(No remembered prior utterances yet)</span>"
        current_html = (
            f"<span style='color:#7dd3fc;'>{html.escape((current_text or '').strip())}</span>"
            if (current_text or "").strip()
            else "<span style='color:#7dd3fc;'>(No current utterance)</span>"
        )
        self._context_label.setText(
            "<b>Mic translator context</b><br>"
            "<span style='color:#95a5a6;'>Remembered:</span><br>"
            f"{prev_html}<br><br>"
            "<span style='color:#7dd3fc;'>Current utterance:</span><br>"
            f"{current_html}"
        )

def _select_data(combo: QComboBox, value: object) -> None:
    """Restore selection by item ``data`` after repopulating a combo box."""
    if value is None:
        for i in range(combo.count()):
            if combo.itemData(i) is None:
                combo.setCurrentIndex(i)
                return
        return
    for i in range(combo.count()):
        if combo.itemData(i) == value:
            combo.setCurrentIndex(i)
            return


def run_with_mic_status_window(
    run_session_fn: Callable[..., None],
) -> None:
    """
    Run the Qt event loop on the main thread. The user starts/stops capture from the window.

    Passes callbacks from ``SessionEmitter`` into ``run_session_fn`` when **Start** is clicked.
    """
    app = QApplication.instance() or QApplication(sys.argv)
    emitter = SessionEmitter()
    win = SessionWindow(emitter, run_session_fn)
    win.show()
    sys.exit(app.exec())
