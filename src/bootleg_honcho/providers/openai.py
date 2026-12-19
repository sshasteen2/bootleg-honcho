"""OpenAI LLM and embedding providers (configured via OPENAI_API_KEY)."""

import json
from typing import Any

import httpx

from bootleg_honcho.providers.base import EmbeddingProvider, LLMProvider


class OpenAILLMProvider(LLMProvider):
    """OpenAI Chat Completions provider."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 60.0,
    ) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY must be set when using LLM_PROVIDER=openai")
        self.model = model
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
        )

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
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        resp = await self._client.post("/chat/completions", json=payload)
        resp.raise_for_status()
        data = resp.json()
        return str(data["choices"][0]["message"]["content"]).strip()

    async def complete(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.2,
    ) -> str:
        return await self._chat(system=system, user=user, temperature=temperature, json_mode=False)

    async def complete_json(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.1,
    ) -> dict[str, Any]:
        raw = await self._chat(system=system, user=user, temperature=temperature, json_mode=True)
        return json.loads(raw)

    async def close(self) -> None:
        await self._client.aclose()


class OpenAIEmbeddingProvider(EmbeddingProvider):
    """OpenAI Embeddings provider."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "text-embedding-3-small",
        dimensions: int = 1536,
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 60.0,
    ) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY must be set when using EMBEDDING_PROVIDER=openai")
        self.model = model
        self._dimensions = dimensions
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
        )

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
            "/embeddings",
            json={"model": self.model, "input": texts, "dimensions": self._dimensions},
        )
        resp.raise_for_status()
        data = resp.json()
        return [[float(v) for v in item["embedding"]] for item in data["data"]]

    async def close(self) -> None:
        await self._client.aclose()
