"""Semantic vector search across observations and messages."""

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException

from bootleg_honcho.dependencies import get_embeddings, get_storage
from bootleg_honcho.domain.models import SearchRequest, SearchResponse
from bootleg_honcho.providers.base import EmbeddingProvider
from bootleg_honcho.storage.base import StorageBackend

router = APIRouter(prefix="/workspaces/{workspace_id}/search", tags=["search"])


@router.post("", response_model=SearchResponse)
async def semantic_search(
    workspace_id: UUID,
    body: SearchRequest,
    storage: StorageBackend = Depends(get_storage),
    embeddings: EmbeddingProvider = Depends(get_embeddings),
) -> SearchResponse:
    if await storage.get_workspace(workspace_id) is None:
        raise HTTPException(status_code=404, detail="Workspace not found")

    query_vec = await embeddings.embed(body.query)
    observations = (
        await storage.search_observations(
            workspace_id, query_vec, peer_id=body.peer_id, limit=body.limit
        )
        if body.scope in ("observations", "all")
        else []
    )
    messages = (
        await storage.search_messages(
            workspace_id,
            query_vec,
            peer_id=body.peer_id,
            session_id=body.session_id,
            limit=body.limit,
        )
        if body.scope in ("messages", "all")
        else []
    )
    return SearchResponse(
        query=body.query,
        observations=observations,
        messages=messages,
    )
