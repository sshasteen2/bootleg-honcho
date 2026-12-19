"""Shared test fixtures using InMemoryStorageBackend and deterministic fake providers."""

import hashlib
import math
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from bootleg_honcho.config import Settings
from bootleg_honcho.main import create_app
from bootleg_honcho.providers.base import EmbeddingProvider, LLMProvider
from bootleg_honcho.storage.memory import InMemoryStorageBackend


class FakeEmbeddingProvider(EmbeddingProvider):
    """Deterministic bag-of-words hashed embedding provider for offline tests."""

    def __init__(self, dims: int = 32) -> None:
        self._dims = dims

    @property
    def dimensions(self) -> int:
        return self._dims

    async def embed(self, text: str) -> list[float]:
        vec = [0.0] * self._dims
        tokens = [t.strip(".,!?;:'()").lower() for t in text.split() if t.strip()]
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = digest[0] % self._dims
            sign = 1.0 if digest[1] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


class FakeLLMProvider(LLMProvider):
    """Deterministic fake LLM that extracts facts from keywords and answers dialectically."""

    async def complete_json(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.1,
    ) -> dict[str, Any]:
        msg = user.split("New message from", 1)[-1].split(":", 1)[-1].strip()
        lower = msg.lower()
        observations: list[dict[str, Any]] = []
        if "hik" in lower:
            observations.append(
                {
                    "content": "Stephanie loves hiking outdoors.",
                    "kind": "explicit",
                    "confidence": 0.95,
                }
            )
        if "texas" in lower:
            observations.append(
                {
                    "content": "Stephanie lives in Texas.",
                    "kind": "explicit",
                    "confidence": 0.95,
                }
            )
        if "data science" in lower:
            observations.append(
                {
                    "content": "Stephanie is studying data science.",
                    "kind": "explicit",
                    "confidence": 0.92,
                }
            )
        return {"observations": observations}

    async def complete(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.2,
    ) -> str:
        if "Observations:" in user and "Question:" not in user:
            lines = [
                line.lstrip("- ").strip()
                for line in user.split("Observations:", 1)[1].splitlines()
                if line.strip()
            ]
            return "Summary: " + " ".join(lines)

        obs_section = ""
        if "Relevant observations:" in user:
            obs_section = user.split("Relevant observations:", 1)[1].split(
                "Relevant raw messages:", 1
            )[0]
        return f"Based on memory: {obs_section.strip()}"


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    storage = InMemoryStorageBackend()
    llm = FakeLLMProvider()
    embeddings = FakeEmbeddingProvider()
    settings = Settings(deriver_enabled=False)
    app = create_app(
        settings=settings,
        storage=storage,
        llm=llm,
        embeddings=embeddings,
    )
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
            ac.app = app  # type: ignore[attr-defined]
            yield ac
