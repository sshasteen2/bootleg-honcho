"""Tests for pluggable provider factory and JSON parsing."""

import pytest

from bootleg_honcho.config import Settings
from bootleg_honcho.providers.anthropic import AnthropicLLMProvider
from bootleg_honcho.providers.factory import (
    create_embedding_provider,
    create_llm_provider,
)
from bootleg_honcho.providers.ollama import (
    OllamaEmbeddingProvider,
    OllamaLLMProvider,
    extract_json_object,
)
from bootleg_honcho.providers.openai import (
    OpenAIEmbeddingProvider,
    OpenAILLMProvider,
)


def test_default_factory_returns_ollama_qwen() -> None:
    settings = Settings(_env_file=None)
    llm = create_llm_provider(settings)
    emb = create_embedding_provider(settings)
    assert isinstance(llm, OllamaLLMProvider)
    assert llm.model == "qwen3:8b"
    assert llm.think is False
    assert isinstance(emb, OllamaEmbeddingProvider)
    assert emb.model == "nomic-embed-text"
    assert emb.dimensions == 768


def test_openai_and_anthropic_selection() -> None:
    openai_settings = Settings(
        _env_file=None,
        llm_provider="openai",
        embedding_provider="openai",
        openai_api_key="sk-test",
    )
    assert isinstance(create_llm_provider(openai_settings), OpenAILLMProvider)
    assert isinstance(create_embedding_provider(openai_settings), OpenAIEmbeddingProvider)

    anthropic_settings = Settings(
        _env_file=None,
        llm_provider="anthropic",
        anthropic_api_key="sk-ant-test",
    )
    assert isinstance(create_llm_provider(anthropic_settings), AnthropicLLMProvider)


def test_missing_cloud_api_key_raises() -> None:
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        create_llm_provider(Settings(_env_file=None, llm_provider="openai", openai_api_key=""))
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        create_llm_provider(
            Settings(_env_file=None, llm_provider="anthropic", anthropic_api_key="")
        )


def test_extract_json_strips_think_tags_and_fences() -> None:
    fence = chr(96) * 3
    raw = (
        "<think>reasoning...</think>\n"
        f"{fence}json\n"
        '{"observations": [{"content": "Likes hiking"}]}\n'
        f"{fence}"
    )
    parsed = extract_json_object(raw)
    assert parsed["observations"][0]["content"] == "Likes hiking"
