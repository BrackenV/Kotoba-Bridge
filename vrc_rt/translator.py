"""OpenAI Responses API translation for mic and game-audio paths."""

from __future__ import annotations

import os
from collections.abc import Sequence

import openai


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
        self.system_prompt = (
            "You rewrite text according to a target output mode. "
            "The target output mode can be either: "
            "(1) a real language (French, Japanese, etc.), or "
            "(2) a style/persona (cartoon pirate, Shakespearean, etc.). "
            "If it is a style/persona, keep the output in the same language as the input unless "
            "the user explicitly requests a language change. "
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
            "- If the target output mode is a style/persona (not a language), keep output in the "
            "same language as the input.\n"
            "- If the target output mode is a language, translate into that language.\n"
            "- Use conversation context only to resolve references and keep flow natural.\n"
            "- Output only the rewritten current utterance, not any prior lines.\n"
            "- Preserve meaning and keep it concise for spoken chat.\n\n"
            f"{context_block}"
            f"Current utterance to rewrite:\n{text.strip()}"
        )
        resp = self._client.responses.create(
            model=self.model,
            input=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_content},
            ],
        )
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
            "You translate user-originated text into clear, natural English. "
            "The input may be Japanese or any other language, or already English. "
            "Reply with English only — no quotes, labels, or notes."
        )
        user_content = f"Text to render in English:\n{text.strip()}"
        resp = self._client.responses.create(
            model=self.model,
            input=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_content},
            ],
        )
        out = getattr(resp, "output_text", None)
        if out is None:
            return ""
        return out.strip()
