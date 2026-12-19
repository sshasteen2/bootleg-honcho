"""Dialectic chat service: answer natural-language questions about a peer grounded in memory."""

from uuid import UUID

from bootleg_honcho.domain.models import DialecticRequest, DialecticResponse
from bootleg_honcho.providers.base import EmbeddingProvider, LLMProvider
from bootleg_honcho.storage.base import StorageBackend

DIALECTIC_SYSTEM_PROMPT = (
    "You are the dialectic reasoning endpoint of an AI agent memory layer "
    "(inspired by Honcho).\n"
    "An agent is asking a question about a specific peer.\n"
    "Answer clearly and concisely using ONLY the peer summary, retrieved observations, "
    "and raw messages provided.\n"
    "If the memory does not contain enough information to answer, say so honestly "
    "instead of guessing."
)


class DialecticService:
    """Vector retrieval + LLM synthesis over a peer's observations and messages."""

    def __init__(
        self,
        *,
        storage: StorageBackend,
        llm: LLMProvider,
        embeddings: EmbeddingProvider,
    ) -> None:
        self.storage = storage
        self.llm = llm
        self.embeddings = embeddings

    async def ask(
        self,
        workspace_id: UUID,
        peer_id: UUID,
        request: DialecticRequest,
    ) -> DialecticResponse | None:
        peer = await self.storage.get_peer(workspace_id, peer_id)
        if peer is None:
            return None

        query_vec = await self.embeddings.embed(request.query)

        observations = await self.storage.search_observations(
            workspace_id,
            query_vec,
            peer_id=peer_id,
            limit=request.top_k_observations,
        )
        messages = (
            await self.storage.search_messages(
                workspace_id,
                query_vec,
                peer_id=peer_id,
                limit=request.top_k_messages,
            )
            if request.top_k_messages > 0
            else []
        )

        obs_text = (
            "\n".join(
                f"- ({item.observation.kind}, sim={item.score:.2f}) {item.observation.content}"
                for item in observations
            )
            or "(none)"
        )
        msg_text = (
            "\n".join(f"- (sim={item.score:.2f}) {item.message.content}" for item in messages)
            or "(none)"
        )

        user_prompt = (
            f"Peer: {peer.name} (role: {peer.role})\n"
            f"Peer summary: {peer.summary or '(none yet)'}\n\n"
            f"Relevant observations:\n{obs_text}\n\n"
            f"Relevant raw messages:\n{msg_text}\n\n"
            f"Question: {request.query}"
        )

        answer = await self.llm.complete(
            system=DIALECTIC_SYSTEM_PROMPT,
            user=user_prompt,
            temperature=0.2,
        )

        return DialecticResponse(
            peer_id=peer_id,
            query=request.query,
            answer=answer,
            observations=observations,
            messages=messages,
        )
