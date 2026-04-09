"""Chatbox idle dots while speech is captured and until translation is sent."""

from __future__ import annotations

import os
import threading
import time

from vrc_rt.osc_handler import OSCConnectionHandler


def _idle_dots_step_sec() -> float:
    """Seconds between each dot OSC send; longer = less spam / rate-limit risk."""
    raw = (os.getenv("IDLE_DOTS_STEP_SEC") or "").strip()
    if raw:
        try:
            return max(0.2, float(raw))
        except ValueError:
            pass
    return 2.5


class IdleDots:
    """
    While processing is ongoing, cycles ``.`` → ``..`` → ``...`` appended to the last
    completed chatbox line so the previous translation stays visible (VRChat replaces
    the whole bubble on each OSC send).

    ``send_final_message`` updates the stored line; the dot animation then builds on
    that text until the next line is sent.

    Set ``IDLE_DOTS_STEP_SEC`` in ``.env`` (seconds between dot updates; default 2.5)
    if OSC/chatbox rate limits or times out on rapid messages.
    """

    def __init__(
        self,
        osc_handler: OSCConnectionHandler,
        *,
        step_sec: float | None = None,
    ) -> None:
        self._osc = osc_handler
        self._step_sec = float(step_sec) if step_sec is not None else _idle_dots_step_sec()
        self._pattern: tuple[str, ...] = (".", "..", "...")
        self._send_lock = threading.Lock()
        self._active = False
        self._thread: threading.Thread | None = None
        # Last translation successfully sent; dots are ``_last_public_line + '.'`` etc.
        self._last_public_line: str = ""

    def start_for_speech(self) -> None:
        """Begin (or resume) the dot animation when voice activity turns on."""
        with self._send_lock:
            self._active = True
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(
                target=self._loop,
                name="idle-dots",
                daemon=True,
            )
            self._thread.start()

    def stop_before_chatbox_send(self) -> None:
        """
        Stop cycling dots when there will be no translated line (errors / skip).

        Re-sends the last completed line without trailing dots so the bubble does not
        stay on ``…`` or bare dots.
        """
        with self._send_lock:
            self._active = False
            self._osc.send_text_to_chatbox(self._last_public_line)

    def send_final_message(self, text: str) -> None:
        """
        Atomically stop the dot loop, send ``text`` to the chatbox, and store it as
        the prefix for future idle-dot frames.

        Use this instead of ``stop`` + ``osc_handler.send_text_to_chatbox`` so the
        idle thread cannot send another dot after translation.
        """
        with self._send_lock:
            self._active = False
            self._osc.send_text_to_chatbox(text)
            self._last_public_line = text

    def clear_chatbox_empty(self) -> None:
        """
        Stop dots, clear stored public line, and send an empty message so VRChat
        clears the bubble.

        Uses the same lock as other chatbox sends.
        """
        with self._send_lock:
            self._active = False
            self._last_public_line = ""
            self._osc.send_text_to_chatbox("")

    def _loop(self) -> None:
        """Background loop: while ``_active``, repeat ``last_line + dot`` pattern."""
        while True:
            with self._send_lock:
                active = self._active
            if not active:
                time.sleep(0.15)
                continue
            for dot in self._pattern:
                with self._send_lock:
                    if not self._active:
                        break
                    display = self._last_public_line + dot
                    self._osc.send_text_to_chatbox(display)
                time.sleep(self._step_sec)
