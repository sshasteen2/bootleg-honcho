"""FastAPI application factory and lifecycle management."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from bootleg_honcho import __version__
from bootleg_honcho.api.router import v1_router
from bootleg_honcho.config import Settings
from bootleg_honcho.providers.base import EmbeddingProvider, LLMProvider
from bootleg_honcho.providers.factory import (
    create_embedding_provider,
    create_llm_provider,
)
from bootleg_honcho.services.deriver import DeriverWorker
from bootleg_honcho.storage.base import StorageBackend
from bootleg_honcho.storage.postgres import PostgresStorageBackend


def create_app(
    *,
    settings: Settings | None = None,
    storage: StorageBackend | None = None,
    llm: LLMProvider | None = None,
    embeddings: EmbeddingProvider | None = None,
) -> FastAPI:
    """Create and configure the Bootleg Honcho FastAPI application."""
    cfg = settings or Settings()
    logging.basicConfig(level=getattr(logging, cfg.log_level.upper(), logging.INFO))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app_storage = storage or PostgresStorageBackend(cfg.database_url)
        app_llm = llm or create_llm_provider(cfg)
        app_embeddings = embeddings or create_embedding_provider(cfg)
        deriver = DeriverWorker(
            storage=app_storage,
            llm=app_llm,
            embeddings=app_embeddings,
            poll_interval=cfg.deriver_poll_interval_seconds,
            dedup_threshold=cfg.deriver_dedup_threshold,
            batch_size=cfg.deriver_batch_size,
        )

        app.state.settings = cfg
        app.state.storage = app_storage
        app.state.llm = app_llm
        app.state.embeddings = app_embeddings
        app.state.deriver = deriver

        if cfg.deriver_enabled:
            deriver.start()

        try:
            yield
        finally:
            await deriver.stop()
            await app_llm.close()
            await app_embeddings.close()
            await app_storage.close()

    app = FastAPI(
        title="Bootleg Honcho",
        description="A local-first memory and user-modeling layer for AI agents.",
        version=__version__,
        lifespan=lifespan,
    )

    @app.get("/health", tags=["health"])
    async def health() -> dict[str, str]:
        return {
            "status": "ok",
            "version": __version__,
            "llm_provider": cfg.llm_provider,
            "embedding_provider": cfg.embedding_provider,
        }

    app.include_router(v1_router)
    return app


app = create_app()
