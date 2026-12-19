"""FastAPI dependency accessors backed by app.state."""

from fastapi import Request

from bootleg_honcho.providers.base import EmbeddingProvider, LLMProvider
from bootleg_honcho.services.deriver import DeriverWorker
from bootleg_honcho.services.dialectic import DialecticService
from bootleg_honcho.services.representation import RepresentationService
from bootleg_honcho.storage.base import StorageBackend


def get_storage(request: Request) -> StorageBackend:
    return request.app.state.storage


def get_llm(request: Request) -> LLMProvider:
    return request.app.state.llm


def get_embeddings(request: Request) -> EmbeddingProvider:
    return request.app.state.embeddings


def get_deriver(request: Request) -> DeriverWorker:
    return request.app.state.deriver


def get_representation_service(request: Request) -> RepresentationService:
    return RepresentationService(request.app.state.storage)


def get_dialectic_service(request: Request) -> DialecticService:
    return DialecticService(
        storage=request.app.state.storage,
        llm=request.app.state.llm,
        embeddings=request.app.state.embeddings,
    )
