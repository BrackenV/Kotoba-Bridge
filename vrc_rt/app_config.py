"""Persistent application configuration stored in project-local JSON."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from vrc_rt.runtime_paths import app_runtime_dir


def app_config_path() -> Path:
    """Return the project-local app config path."""
    return app_runtime_dir() / "app_config.json"


@dataclass(slots=True)
class AppConfig:
    """Serializable app configuration used by UI and runtime."""

    openai_api_key: str = ""
    openai_translation_model: str = "gpt-5.4-nano"
    whisper_api_model: str = "whisper-1"
    whisper_api_language: str = ""


def load_app_config() -> AppConfig:
    """Load app config from disk, returning defaults if missing/corrupt."""
    p = app_config_path()
    if not p.exists():
        return AppConfig()
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return AppConfig()
        return AppConfig(
            openai_api_key=str(raw.get("openai_api_key", "") or "").strip(),
            openai_translation_model=str(
                raw.get("openai_translation_model", "gpt-5.4-nano") or "gpt-5.4-nano"
            ).strip(),
            whisper_api_model=str(raw.get("whisper_api_model", "whisper-1") or "whisper-1").strip(),
            whisper_api_language=str(raw.get("whisper_api_language", "") or "").strip(),
        )
    except Exception:
        return AppConfig()


def save_app_config(cfg: AppConfig) -> None:
    """Write app config to disk."""
    p = app_config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(
            {
                "openai_api_key": cfg.openai_api_key.strip(),
                "openai_translation_model": cfg.openai_translation_model.strip() or "gpt-5.4-nano",
                "whisper_api_model": cfg.whisper_api_model.strip() or "whisper-1",
                "whisper_api_language": cfg.whisper_api_language.strip(),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
