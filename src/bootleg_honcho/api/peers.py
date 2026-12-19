"""Peer CRUD, representation, and dialectic chat endpoints."""

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status

from bootleg_honcho.dependencies import (
    get_dialectic_service,
    get_representation_service,
    get_storage,
)
from bootleg_honcho.domain.models import (
    DialecticRequest,
    DialecticResponse,
    Peer,
    PeerCreate,
    PeerRepresentation,
    PeerUpdate,
)
from bootleg_honcho.services.dialectic import DialecticService
from bootleg_honcho.services.representation import RepresentationService
from bootleg_honcho.storage.base import StorageBackend

router = APIRouter(prefix="/workspaces/{workspace_id}/peers", tags=["peers"])


async def _require_workspace(workspace_id: UUID, storage: StorageBackend) -> None:
    if await storage.get_workspace(workspace_id) is None:
        raise HTTPException(status_code=404, detail="Workspace not found")


@router.post("", response_model=Peer, status_code=status.HTTP_201_CREATED)
async def create_peer(
    workspace_id: UUID,
    body: PeerCreate,
    storage: StorageBackend = Depends(get_storage),
) -> Peer:
    await _require_workspace(workspace_id, storage)
    return await storage.create_peer(workspace_id, body)


@router.get("", response_model=list[Peer])
async def list_peers(
    workspace_id: UUID,
    storage: StorageBackend = Depends(get_storage),
) -> list[Peer]:
    await _require_workspace(workspace_id, storage)
    return await storage.list_peers(workspace_id)


@router.get("/{peer_id}", response_model=Peer)
async def get_peer(
    workspace_id: UUID,
    peer_id: UUID,
    storage: StorageBackend = Depends(get_storage),
) -> Peer:
    peer = await storage.get_peer(workspace_id, peer_id)
    if peer is None:
        raise HTTPException(status_code=404, detail="Peer not found")
    return peer


@router.patch("/{peer_id}", response_model=Peer)
async def update_peer(
    workspace_id: UUID,
    peer_id: UUID,
    body: PeerUpdate,
    storage: StorageBackend = Depends(get_storage),
) -> Peer:
    peer = await storage.update_peer(workspace_id, peer_id, body)
    if peer is None:
        raise HTTPException(status_code=404, detail="Peer not found")
    return peer


@router.delete("/{peer_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_peer(
    workspace_id: UUID,
    peer_id: UUID,
    storage: StorageBackend = Depends(get_storage),
) -> None:
    deleted = await storage.delete_peer(workspace_id, peer_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Peer not found")


@router.get("/{peer_id}/representation", response_model=PeerRepresentation)
async def get_peer_representation(
    workspace_id: UUID,
    peer_id: UUID,
    limit: int = Query(default=50, ge=1, le=200),
    service: RepresentationService = Depends(get_representation_service),
) -> PeerRepresentation:
    rep = await service.get_representation(workspace_id, peer_id, limit=limit)
    if rep is None:
        raise HTTPException(status_code=404, detail="Peer not found")
    return rep


@router.post("/{peer_id}/chat", response_model=DialecticResponse)
async def dialectic_chat(
    workspace_id: UUID,
    peer_id: UUID,
    body: DialecticRequest,
    service: DialecticService = Depends(get_dialectic_service),
) -> DialecticResponse:
    result = await service.ask(workspace_id, peer_id, body)
    if result is None:
        raise HTTPException(status_code=404, detail="Peer not found")
    return result
