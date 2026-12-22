"""Eval settings. These are separate from the API server's Settings."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from bootleg_honcho.config import Settings


class EvalSettings(BaseSettings):
    """Environment overrides for ``make eval``. Unset values fall back to the app settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    eval_models: str = ""
    eval_judge_model: str = ""
    eval_embed_model: str = ""
    eval_output_dir: str = "eval-results"
    eval_embed_match_threshold: float = 0.75
    eval_answer_match_threshold: float = 0.70
    eval_dedup_threshold: float | None = None
    eval_ollama_base_url: str = ""


def split_models(raw: str) -> list[str]:
    return [part.strip() for part in raw.split(",") if part.strip()]


def resolve_models(
    *,
    cli_models: str | None,
    eval_settings: EvalSettings,
    app_settings: Settings,
) -> list[str]:
    raw = cli_models if cli_models is not None else eval_settings.eval_models
    if not raw:
        raw = app_settings.ollama_chat_model
    models = split_models(raw)
    if not models:
        raise SystemExit(
            "No chat models configured. Set --models, EVAL_MODELS, or OLLAMA_CHAT_MODEL."
        )
    return models


def resolve_judge_model(
    *,
    cli_judge: str | None,
    eval_settings: EvalSettings,
    models: list[str],
) -> str:
    chosen = cli_judge if cli_judge is not None else eval_settings.eval_judge_model
    if chosen.strip():
        return chosen.strip()
    return models[0]


def resolve_embed_model(
    *,
    cli_embed: str | None,
    eval_settings: EvalSettings,
    app_settings: Settings,
) -> str:
    chosen = cli_embed if cli_embed is not None else eval_settings.eval_embed_model
    if chosen.strip():
        return chosen.strip()
    return app_settings.ollama_embed_model


def resolve_dedup_threshold(eval_settings: EvalSettings, app_settings: Settings) -> float:
    if eval_settings.eval_dedup_threshold is None:
        return app_settings.deriver_dedup_threshold
    return eval_settings.eval_dedup_threshold


def resolve_base_url(
    *,
    cli_base_url: str | None,
    eval_settings: EvalSettings,
    app_settings: Settings,
) -> str:
    chosen = cli_base_url if cli_base_url is not None else eval_settings.eval_ollama_base_url
    if chosen.strip():
        return chosen.strip()
    return app_settings.ollama_base_url


def resolve_output_dir(cli_output: str | None, eval_settings: EvalSettings) -> Path:
    raw = cli_output if cli_output is not None else eval_settings.eval_output_dir
    return Path(raw)
