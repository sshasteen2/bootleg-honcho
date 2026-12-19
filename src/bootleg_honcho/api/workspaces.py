"""Workspace CRUD endpoints."""

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status

from bootleg_honcho.dependencies import get_storage
from bootleg_honcho.domain.models import (
    DeriverStatus,
    Workspace,
    WorkspaceCreate,
    WorkspaceUpdate,
)
from bootleg_honcho.storage.base import StorageBackend

router = APIRouter(prefix="/workspaces", tags=["workspaces"])


@router.post("", response_model=Workspace, status_code=status.HTTP_201_CREATED)
async def create_workspace(
    body: WorkspaceCreate,
    storage: StorageBackend = Depends(get_storage),
) -> Workspace:
    return await storage.create_workspace(body)


@router.get("", response_model=list[Workspace])
async def list_workspaces(
    storage: StorageBackend = Depends(get_storage),
) -> list[Workspace]:
    return await storage.list_workspaces()


@router.get("/{workspace_id}", response_model=Workspace)
async def get_workspace(
    workspace_id: UUID,
    storage: StorageBackend = Depends(get_storage),
) -> Workspace:
    ws = await storage.get_workspace(workspace_id)
    if ws is None:
        raise HTTPException(status_code=404, detail="Workspace not found")
    return ws


@router.patch("/{workspace_id}", response_model=Workspace)
async def update_workspace(
    workspace_id: UUID,
    body: WorkspaceUpdate,
    storage: StorageBackend = Depends(get_storage),
) -> Workspace:
    ws = await storage.update_workspace(workspace_id, body)
    if ws is None:
        raise HTTPException(status_code=404, detail="Workspace not found")
    return ws


@router.delete("/{workspace_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_workspace(
    workspace_id: UUID,
    storage: StorageBackend = Depends(get_storage),
) -> None:
    deleted = await storage.delete_workspace(workspace_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Workspace not found")


@router.get("/{workspace_id}/deriver/status", response_model=DeriverStatus)
async def get_deriver_status(
    workspace_id: UUID,
    storage: StorageBackend = Depends(get_storage),
) -> DeriverStatus:
    ws = await storage.get_workspace(workspace_id)
    if ws is None:
        raise HTTPException(status_code=404, detail="Workspace not found")
    return await storage.get_deriver_status(workspace_id)
