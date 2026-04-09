"""Rules for skipping low-value ASR before translation."""

from __future__ import annotations

import re

# Tokens that are only stalling / hesitation when every word in the clip is one of these.
# Do not add words that often start real sentences (e.g. "well", "so") unless standing alone is safe.
_FILLER_EXACT: frozenset[str] = frozenset(
    {
        "uh",
        "uhh",
        "uh-huh",
        "uhhuh",
        "um",
        "umm",
        "uhm",
        "erm",
        "er",
        "err",
        "eh",
        "ah",
        "oh",
        "hmm",
        "hm",
        "mm",
        "mhm",
        "mhmm",
        "mmhmm",
        "e",
        "ugh",
        "pff",
        "psh",
        "tsk",
    }
)


def _strip_token_edges(token: str) -> str:
    """Lowercase token and trim leading/trailing punctuation (keep internal apostrophes out)."""
    return re.sub(r"^[^\w]+|[^\w]+$", "", token, flags=re.UNICODE).lower()


def _token_is_solitary_filler(token: str) -> bool:
    """
    Return True if ``token`` is a hesitation/filler sound (including stretched uh/um).
    """
    base = _strip_token_edges(token)
    if not base:
        return True
    if base in _FILLER_EXACT:
        return True
    if re.fullmatch(r"u+h+", base):
        return True
    if re.fullmatch(r"u+m+", base):
        return True
    if re.fullmatch(r"e+r+m+", base):
        return True
    if re.fullmatch(r"e+r+h+", base):
        return True
    if re.fullmatch(r"e+r+", base) and len(base) <= 6:
        return True
    if re.fullmatch(r"a+h+", base):
        return True
    if re.fullmatch(r"o+h+", base):
        return True
    if re.fullmatch(r"h+m+", base):
        return True
    if re.fullmatch(r"h+a+h+", base):
        return True
    if re.fullmatch(r"h+e+h+", base):
        return True
    return False


def _transcript_is_only_filler_words(text: str) -> bool:
    """
    Return True when every whitespace-separated piece is filler-only (uh, um, erm, e, …).

    Mixed real words (e.g. \"um the door\") return False so translation still runs.
    """
    parts = text.split()
    if not parts:
        return True
    for part in parts:
        if not _token_is_solitary_filler(part):
            return False
    return True


def _transcript_is_solitary_you(text: str) -> bool:
    """
    Return True when the transcript is a single token that is only \"you\" (ASR noise).

    Phrases like \"you know\" or \"see you\" still go through — only one word, letters you.
    """
    parts = text.strip().split()
    if len(parts) != 1:
        return False
    letters = re.sub(r"[^a-zA-Z]", "", parts[0]).lower()
    return letters == "you"


# Known ASR junk: Korean TV news sign-on often hallucinated on silence or loopback bleed.
_KNOWN_NOISE_SUBSTRINGS: tuple[str, ...] = (
    "mbc 뉴스 이덕영",
)


def _transcript_matches_known_noise_substring(text: str) -> bool:
    """
    Return True when the line matches recurring non-speech artifacts (news template, etc.).

    Uses casefold() so Latin parts (e.g. MBC) match regardless of casing.
    """
    folded = text.casefold()
    return any(s in folded for s in _KNOWN_NOISE_SUBSTRINGS)


def transcript_should_skip_translation(text: str) -> bool:
    """
    Return True if Whisper output should not be sent to the translation API (mic + game paths).

    Skips: any 'thank you'; lone \"you\"; utterances that are nothing but hesitation
    tokens (uh, um, erm, e, …); and known ASR noise phrases (e.g. Korean news bleed).
    """
    stripped = text.strip()
    if not stripped:
        return True
    if "thank you" in stripped.lower():
        return True
    if _transcript_is_solitary_you(stripped):
        return True
    if _transcript_is_only_filler_words(stripped):
        return True
    if _transcript_matches_known_noise_substring(stripped):
        return True
    return False
