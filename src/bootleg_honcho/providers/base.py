"""Abstract interfaces for LLM and embedding providers."""

from abc import ABC, abstractmethod
from typing import Any


class LLMProvider(ABC):
    """Interface for chat / reasoning LLM providers."""

    @abstractmethod
    async def complete(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.2,
    ) -> str:
        """Generate a plain-text completion."""

    @abstractmethod
    async def complete_json(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.1,
    ) -> dict[str, Any]:
        """Generate a structured JSON object completion."""

    async def close(self) -> None:  # noqa: B027
        """Release any underlying HTTP clients."""


class EmbeddingProvider(ABC):
    """Interface for text embedding providers."""

    @property
    @abstractmethod
    def dimensions(self) -> int:
        """Dimensionality of returned embedding vectors."""

    @abstractmethod
    async def embed(self, text: str) -> list[float]:
        """Return an embedding vector for a single string."""

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Return embedding vectors for multiple strings."""
        return [await self.embed(t) for t in texts]

    async def close(self) -> None:  # noqa: B027
        """Release any underlying HTTP clients."""
