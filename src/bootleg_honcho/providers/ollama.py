"""Local Ollama LLM and embedding providers."""

import json
import re
from typing import Any

import httpx

from bootleg_honcho.providers.base import EmbeddingProvider, LLMProvider


def extract_json_object(raw: str) -> dict[str, Any]:
    """Parse a JSON object from an LLM response, tolerating code fences or think tags."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        parsed = json.loads(match.group(0))
        if isinstance(parsed, dict):
            return parsed
    raise ValueError(f"Model did not return a valid JSON object: {raw[:300]}")


class OllamaLLMProvider(LLMProvider):
    """Ollama chat completion provider (defaults to Qwen3)."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "qwen3:8b",
        think: bool = False,
        timeout: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.think = think
        self._client = httpx.AsyncClient(base_url=self.base_url, timeout=timeout)

    async def _chat(
        self,
        *,
        system: str,
        user: str,
        temperature: float,
        json_mode: bool,
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "think": self.think,
            "options": {"temperature": temperature},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if json_mode:
            payload["format"] = "json"
        resp = await self._client.post("/api/chat", json=payload)
        resp.raise_for_status()
        data = resp.json()
        return str(data["message"]["content"]).strip()

    async def complete(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.2,
    ) -> str:
        raw = await self._chat(system=system, user=user, temperature=temperature, json_mode=False)
        return re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()

    async def complete_json(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.1,
    ) -> dict[str, Any]:
        raw = await self._chat(system=system, user=user, temperature=temperature, json_mode=True)
        return extract_json_object(raw)

    async def close(self) -> None:
        await self._client.aclose()


class OllamaEmbeddingProvider(EmbeddingProvider):
    """Ollama embedding provider (defaults to nomic-embed-text, 768 dims)."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "nomic-embed-text",
        dimensions: int = 768,
        timeout: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._dimensions = dimensions
        self._client = httpx.AsyncClient(base_url=self.base_url, timeout=timeout)

    @property
    def dimensions(self) -> int:
        return self._dimensions

    async def embed(self, text: str) -> list[float]:
        vectors = await self.embed_batch([text])
        return vectors[0]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        resp = await self._client.post(
            "/api/embed",
            json={"model": self.model, "input": texts},
        )
        resp.raise_for_status()
        data = resp.json()
        return [[float(v) for v in vec] for vec in data["embeddings"]]

    async def close(self) -> None:
        await self._client.aclose()
