"""Application configuration loaded from environment variables and .env."""

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for Bootleg Honcho."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Database
    database_url: str = "postgresql+asyncpg://stephanieshasteen@localhost:5432/bootleg_honcho"

    # Provider selection
    llm_provider: Literal["ollama", "openai", "anthropic"] = "ollama"
    embedding_provider: Literal["ollama", "openai"] = "ollama"

    # Ollama (local default)
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_chat_model: str = "qwen3:8b"
    ollama_embed_model: str = "nomic-embed-text"
    ollama_think: bool = False
    ollama_timeout_seconds: float = 120.0

    # Embeddings
    embedding_dimensions: int = 768

    # OpenAI (optional)
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_chat_model: str = "gpt-4o-mini"
    openai_embed_model: str = "text-embedding-3-small"

    # Anthropic (optional)
    anthropic_api_key: str = ""
    anthropic_base_url: str = "https://api.anthropic.com/v1"
    anthropic_chat_model: str = "claude-3-5-sonnet-latest"

    # Background Deriver
    deriver_enabled: bool = True
    deriver_poll_interval_seconds: float = 1.0
    deriver_dedup_threshold: float = 0.88
    deriver_batch_size: int = 10

    # Logging
    log_level: str = "INFO"
