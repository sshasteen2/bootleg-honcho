"""Session CRUD and message ingestion endpoints."""

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status

from bootleg_honcho.dependencies import get_storage
from bootleg_honcho.domain.models import (
    Message,
    MessageCreate,
    Session,
    SessionCreate,
    SessionUpdate,
)
from bootleg_honcho.storage.base import StorageBackend

router = APIRouter(prefix="/workspaces/{workspace_id}/sessions", tags=["sessions"])


async def _require_workspace(workspace_id: UUID, storage: StorageBackend) -> None:
    if await storage.get_workspace(workspace_id) is None:
        raise HTTPException(status_code=404, detail="Workspace not found")


@router.post("", response_model=Session, status_code=status.HTTP_201_CREATED)
async def create_session(
    workspace_id: UUID,
    body: SessionCreate,
    storage: StorageBackend = Depends(get_storage),
) -> Session:
    await _require_workspace(workspace_id, storage)
    return await storage.create_session(workspace_id, body)


@router.get("", response_model=list[Session])
async def list_sessions(
    workspace_id: UUID,
    storage: StorageBackend = Depends(get_storage),
) -> list[Session]:
    await _require_workspace(workspace_id, storage)
    return await storage.list_sessions(workspace_id)


@router.get("/{session_id}", response_model=Session)
async def get_session(
    workspace_id: UUID,
    session_id: UUID,
    storage: StorageBackend = Depends(get_storage),
) -> Session:
    sess = await storage.get_session(workspace_id, session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return sess


@router.patch("/{session_id}", response_model=Session)
async def update_session(
    workspace_id: UUID,
    session_id: UUID,
    body: SessionUpdate,
    storage: StorageBackend = Depends(get_storage),
) -> Session:
    sess = await storage.update_session(workspace_id, session_id, body)
    if sess is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return sess


@router.delete("/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_session(
    workspace_id: UUID,
    session_id: UUID,
    storage: StorageBackend = Depends(get_storage),
) -> None:
    deleted = await storage.delete_session(workspace_id, session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Session not found")


@router.post(
    "/{session_id}/messages",
    response_model=Message,
    status_code=status.HTTP_201_CREATED,
)
async def add_message(
    workspace_id: UUID,
    session_id: UUID,
    body: MessageCreate,
    storage: StorageBackend = Depends(get_storage),
) -> Message:
    sess = await storage.get_session(workspace_id, session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail="Session not found")
    peer = await storage.get_peer(workspace_id, body.peer_id)
    if peer is None:
        raise HTTPException(status_code=404, detail="Peer not found in workspace")

    msg = await storage.create_message(workspace_id, session_id, body)
    await storage.enqueue_deriver_job(
        workspace_id=workspace_id,
        session_id=session_id,
        message_id=msg.id,
        peer_id=body.peer_id,
    )
    return msg


@router.get("/{session_id}/messages", response_model=list[Message])
async def list_messages(
    workspace_id: UUID,
    session_id: UUID,
    limit: int = Query(default=100, ge=1, le=500),
    storage: StorageBackend = Depends(get_storage),
) -> list[Message]:
    sess = await storage.get_session(workspace_id, session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return await storage.list_messages(workspace_id, session_id, limit=limit)
