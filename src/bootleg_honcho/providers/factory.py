"""Factory functions for constructing configured LLM and embedding providers."""

from bootleg_honcho.config import Settings
from bootleg_honcho.providers.anthropic import AnthropicLLMProvider
from bootleg_honcho.providers.base import EmbeddingProvider, LLMProvider
from bootleg_honcho.providers.ollama import (
    OllamaEmbeddingProvider,
    OllamaLLMProvider,
)
from bootleg_honcho.providers.openai import (
    OpenAIEmbeddingProvider,
    OpenAILLMProvider,
)


def create_llm_provider(settings: Settings) -> LLMProvider:
    """Instantiate the configured LLM provider."""
    if settings.llm_provider == "ollama":
        return OllamaLLMProvider(
            base_url=settings.ollama_base_url,
            model=settings.ollama_chat_model,
            think=settings.ollama_think,
            timeout=settings.ollama_timeout_seconds,
        )
    if settings.llm_provider == "openai":
        return OpenAILLMProvider(
            api_key=settings.openai_api_key,
            model=settings.openai_chat_model,
            base_url=settings.openai_base_url,
        )
    if settings.llm_provider == "anthropic":
        return AnthropicLLMProvider(
            api_key=settings.anthropic_api_key,
            model=settings.anthropic_chat_model,
            base_url=settings.anthropic_base_url,
        )
    raise ValueError(f"Unsupported LLM provider: {settings.llm_provider}")


def create_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Instantiate the configured embedding provider."""
    if settings.embedding_provider == "ollama":
        return OllamaEmbeddingProvider(
            base_url=settings.ollama_base_url,
            model=settings.ollama_embed_model,
            dimensions=settings.embedding_dimensions,
            timeout=settings.ollama_timeout_seconds,
        )
    if settings.embedding_provider == "openai":
        return OpenAIEmbeddingProvider(
            api_key=settings.openai_api_key,
            model=settings.openai_embed_model,
            dimensions=settings.embedding_dimensions,
            base_url=settings.openai_base_url,
        )
    raise ValueError(f"Unsupported embedding provider: {settings.embedding_provider}")
