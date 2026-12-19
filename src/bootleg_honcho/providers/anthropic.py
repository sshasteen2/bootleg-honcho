"""Anthropic Claude LLM provider (configured via ANTHROPIC_API_KEY)."""

from typing import Any

import httpx

from bootleg_honcho.providers.base import LLMProvider
from bootleg_honcho.providers.ollama import extract_json_object


class AnthropicLLMProvider(LLMProvider):
    """Anthropic Messages API provider."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "claude-3-5-sonnet-latest",
        base_url: str = "https://api.anthropic.com/v1",
        timeout: float = 60.0,
    ) -> None:
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY must be set when using LLM_PROVIDER=anthropic")
        self.model = model
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
            },
            timeout=timeout,
        )

    async def complete(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.2,
    ) -> str:
        resp = await self._client.post(
            "/messages",
            json={
                "model": self.model,
                "max_tokens": 2048,
                "temperature": temperature,
                "system": system,
                "messages": [{"role": "user", "content": user}],
            },
        )
        resp.raise_for_status()
        data = resp.json()
        blocks = [b["text"] for b in data["content"] if b.get("type") == "text"]
        return "\n".join(blocks).strip()

    async def complete_json(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.1,
    ) -> dict[str, Any]:
        raw = await self.complete(
            system=f"{system}\n\nRespond ONLY with a valid JSON object.",
            user=user,
            temperature=temperature,
        )
        return extract_json_object(raw)

    async def close(self) -> None:
        await self._client.aclose()
