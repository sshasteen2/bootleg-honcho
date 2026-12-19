"""Top-level API router."""

from fastapi import APIRouter

from bootleg_honcho.api import peers, search, sessions, workspaces

v1_router = APIRouter(prefix="/v1")
v1_router.include_router(workspaces.router)
v1_router.include_router(peers.router)
v1_router.include_router(sessions.router)
v1_router.include_router(search.router)
