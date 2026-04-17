"""Helpers for recognizing OpenAI/network connectivity failures."""

from __future__ import annotations

import socket

import openai


_NETWORK_MESSAGE_SNIPPETS: tuple[str, ...] = (
    "connection error",
    "network is unreachable",
    "name or service not known",
    "temporary failure in name resolution",
    "nodename nor servname provided",
    "getaddrinfo failed",
    "remote name could not be resolved",
    "server disconnected",
    "connection refused",
    "timed out",
)


def is_likely_network_error(exc: BaseException) -> bool:
    """Return True when an exception most likely reflects internet/connectivity failure."""
    if isinstance(exc, (openai.APIConnectionError, openai.APITimeoutError, socket.gaierror, TimeoutError, OSError)):
        msg = str(exc).lower()
        if isinstance(exc, OSError) and msg and not any(s in msg for s in _NETWORK_MESSAGE_SNIPPETS):
            return False
        return True
    text = str(exc).lower()
    if any(s in text for s in _NETWORK_MESSAGE_SNIPPETS):
        return True
    cause = getattr(exc, "__cause__", None)
    if cause is not None and cause is not exc:
        return is_likely_network_error(cause)
    context = getattr(exc, "__context__", None)
    if context is not None and context is not exc:
        return is_likely_network_error(context)
    return False


def build_network_error_message() -> str:
    """User-facing copy for internet-related OpenAI failures."""
    return (
        "Network error: Deepgram/OpenAI could not reach the internet.\n\n"
        "Please check your connection and try again."
    )
