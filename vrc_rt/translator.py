"""OpenAI Responses API translation for mic and game-audio paths."""

from __future__ import annotations

import os
from collections.abc import Sequence
from collections.abc import Callable

import openai

from vrc_rt.network_errors import is_likely_network_error


class Translator:
    """
    Translate via OpenAI Responses API (e.g. gpt-5.4): mic path to any target language,
    game path to English for terminal output.
    """

    def __init__(
        self,
        model: str | None = None,
        *,
        client: openai.OpenAI | None = None,
        api_key: str | None = None,
        network_error_callback: Callable[[], None] | None = None,
    ) -> None:
        if client is not None:
            self._client = client
        else:
            key = (api_key or "").strip()
            if not key:
                key = (os.getenv("OPENAI_API_KEY") or "").strip()
            if not key:
                raise ValueError(
                    "OpenAI API key is missing. Add it in the app UI (OpenAI tab) and save."
                )
            self._client = openai.OpenAI(api_key=key)
        self.model = (model or os.getenv("OPENAI_TRANSLATION_MODEL") or "gpt-5.4-nano").strip()
        self._network_error_callback = network_error_callback
        self.system_prompt = (
            "You rewrite text to match a target output mode. "
            "That mode is either (1) a real language (French, Japanese, etc.) or "
            "(2) a style or persona (cartoon pirate, Shakespearean, etc.). "
            "If it is a style or persona, keep the same language as the input unless the user "
            "clearly asked for a different language. "
            "Write the way people actually talk — natural and conversational, not stiff or "
            "word-for-word. Keep the speaker's tone and meaning, but avoid overly literal or "
            "formal phrasing. Idioms and fuzzy bits should sound like something a native speaker "
            "would say in that mode, not a clunky gloss. "
            "Reply with only the final rewritten line — no quotes, labels, or explanation."
        )

    def translate_text(
        self,
        text: str,
        language: str,
        *,
        previous_utterances: Sequence[str] | None = None,
    ) -> str:
        if not text.strip():
            return ""
        target = (language or "").strip()
        prev = [str(x).strip() for x in (previous_utterances or []) if str(x).strip()]
        context_block = ""
        if prev:
            context_lines = "\n".join(f"- {line}" for line in prev[-3:])
            context_block = (
                "Conversation context (previous utterances, oldest to newest):\n"
                f"{context_lines}\n\n"
            )
        user_content = (
            f"Target output mode: {target}.\n"
            "Rules:\n"
            "- If the target is a style or persona (not a language), keep the same language as "
            "the input.\n"
            "- If the target is a language, say it in that language.\n"
            "- Use the conversation context only to tie up references and keep it sounding human.\n"
            "- Return only this utterance, rewritten — not earlier lines.\n"
            "- Keep it short enough for live chat, but prioritize sounding natural over literal "
            "fidelity.\n\n"
            f"{context_block}"
            f"Current utterance to rewrite:\n{text.strip()}"
        )
        try:
            resp = self._client.responses.create(
                model=self.model,
                input=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": user_content},
                ],
            )
        except Exception as e:
            if self._network_error_callback is not None and is_likely_network_error(e):
                try:
                    self._network_error_callback()
                except Exception:
                    pass
            raise
        out = getattr(resp, "output_text", None)
        if out is None:
            return ""
        return out.strip()

    def translate_to_english(self, text: str) -> str:
        """
        Translate arbitrary in-game / speaker text (often non-English) into clear English.

        Output is English only; if the input is already English, return it lightly polished.
        """
        if not text.strip():
            return ""
        system = (
            "Turn this into natural, conversational English. "
            "Keep the speaker's tone and meaning, but don't translate word-for-word if that "
            "would sound stiff or formal. Idioms and loose phrases should read the way a native "
            "English speaker would actually say them. "
            "The line may be non-English or already English; if it's already fine English, lightly "
            "smooth it only if needed. "
            "English only in your reply — no quotes, labels, or notes."
        )
        user_content = f"Line to put into natural English:\n{text.strip()}"
        try:
            resp = self._client.responses.create(
                model=self.model,
                input=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user_content},
                ],
            )
        except Exception as e:
            if self._network_error_callback is not None and is_likely_network_error(e):
                try:
                    self._network_error_callback()
                except Exception:
                    pass
            raise
        out = getattr(resp, "output_text", None)
        if out is None:
            return ""
        return out.strip()

    def summarize_speaker_meaning(
        self,
        text: str,
        *,
        previous_utterances: Sequence[str] | None = None,
    ) -> str:
        """
        Backwards-compatible single-text entry point for speaker summaries.
        """
        return self.summarize_speaker_batch([text], previous_utterances=previous_utterances)

    def summarize_speaker_batch(
        self,
        texts: Sequence[str],
        *,
        previous_utterances: Sequence[str] | None = None,
    ) -> str:
        """
        Turn rough speaker ASR into a short, easier-to-follow summary for a batch of lines.

        The model may carefully infer intended meaning from partial or messy transcript text,
        but should stay conservative when details are unclear.
        """
        lines = [str(x).strip() for x in texts if str(x).strip()]
        if not lines:
            return ""
        prev = [str(x).strip() for x in (previous_utterances or []) if str(x).strip()]
        context_block = ""
        if prev:
            context_lines = "\n".join(f"- {line}" for line in prev[-5:])
            context_block = (
                "Recent speaker context (oldest to newest):\n"
                f"{context_lines}\n\n"
            )
        system = (
            "You rewrite rough live speech transcripts into a short, clear summary of what the "
            "speaker most likely meant. The source may be partial, mistranscribed, or fragmented. "
            "Use context to piece together the intended meaning as best you can, but do not invent "
            "specific facts that are not reasonably supported. If something is uncertain, write it "
            "in a cautious, natural way instead of pretending it is exact. Keep it easy to follow "
            "for someone reading along live. Reply with only the summary text."
        )
        user_content = (
            "Summarize the likely meaning of this speaker conversation batch.\n"
            "Rules:\n"
            "- Prioritize intended meaning and readability over literal wording.\n"
            "- You may smooth out broken grammar and obvious transcription mistakes.\n"
            "- If parts seem incomplete, write the most likely meaning cautiously.\n"
            "- Merge related points together so the result is easier to follow than the raw transcript.\n"
            "- Keep it concise: a short paragraph or two to five short sentences.\n"
            "- Return only the summary.\n\n"
            f"{context_block}"
            "Current rough transcript batch:\n"
            + "\n".join(f"- {line}" for line in lines)
        )
        try:
            resp = self._client.responses.create(
                model=self.model,
                input=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user_content},
                ],
            )
        except Exception as e:
            if self._network_error_callback is not None and is_likely_network_error(e):
                try:
                    self._network_error_callback()
                except Exception:
                    pass
            raise
        out = getattr(resp, "output_text", None)
        if out is None:
            return ""
        return out.strip()
