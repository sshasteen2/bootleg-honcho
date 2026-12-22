"""Abstract storage interface so Postgres, SQLite, or in-memory backends can be swapped."""

from abc import ABC, abstractmethod
from uuid import UUID

from bootleg_honcho.domain.models import (
    DeriverJob,
    DeriverStatus,
    Message,
    MessageCreate,
    Observation,
    ObservationKind,
    Peer,
    PeerCreate,
    PeerUpdate,
    ScoredMessage,
    ScoredObservation,
    Session,
    SessionCreate,
    SessionUpdate,
    Workspace,
    WorkspaceCreate,
    WorkspaceUpdate,
)


class StorageBackend(ABC):
    """Repository interface for all Bootleg Honcho persistence and vector search."""

    # --- Workspaces ---
    @abstractmethod
    async def create_workspace(self, data: WorkspaceCreate) -> Workspace: ...

    @abstractmethod
    async def list_workspaces(self) -> list[Workspace]: ...

    @abstractmethod
    async def get_workspace(self, workspace_id: UUID) -> Workspace | None: ...

    @abstractmethod
    async def update_workspace(
        self, workspace_id: UUID, data: WorkspaceUpdate
    ) -> Workspace | None: ...

    @abstractmethod
    async def delete_workspace(self, workspace_id: UUID) -> bool: ...

    # --- Peers ---
    @abstractmethod
    async def create_peer(self, workspace_id: UUID, data: PeerCreate) -> Peer: ...

    @abstractmethod
    async def list_peers(self, workspace_id: UUID) -> list[Peer]: ...

    @abstractmethod
    async def get_peer(self, workspace_id: UUID, peer_id: UUID) -> Peer | None: ...

    @abstractmethod
    async def update_peer(
        self, workspace_id: UUID, peer_id: UUID, data: PeerUpdate
    ) -> Peer | None: ...

    @abstractmethod
    async def update_peer_summary(
        self, workspace_id: UUID, peer_id: UUID, summary: str
    ) -> Peer | None: ...

    @abstractmethod
    async def delete_peer(self, workspace_id: UUID, peer_id: UUID) -> bool: ...

    # --- Sessions ---
    @abstractmethod
    async def create_session(self, workspace_id: UUID, data: SessionCreate) -> Session: ...

    @abstractmethod
    async def list_sessions(self, workspace_id: UUID) -> list[Session]: ...

    @abstractmethod
    async def get_session(self, workspace_id: UUID, session_id: UUID) -> Session | None: ...

    @abstractmethod
    async def update_session(
        self, workspace_id: UUID, session_id: UUID, data: SessionUpdate
    ) -> Session | None: ...

    @abstractmethod
    async def delete_session(self, workspace_id: UUID, session_id: UUID) -> bool: ...

    # --- Messages ---
    @abstractmethod
    async def create_message(
        self,
        workspace_id: UUID,
        session_id: UUID,
        data: MessageCreate,
        embedding: list[float] | None = None,
    ) -> Message: ...

    @abstractmethod
    async def list_messages(
        self, workspace_id: UUID, session_id: UUID, limit: int = 100
    ) -> list[Message]: ...

    @abstractmethod
    async def list_preceding_messages(
        self,
        workspace_id: UUID,
        session_id: UUID,
        message_id: UUID,
        limit: int = 10,
    ) -> list[Message]:
        """Return up to ``limit`` messages immediately before ``message_id``.

        A message is earlier only when its ``created_at`` is strictly before the
        anchor's, so the anchor and anything posted at the same time or later are
        left out. Results are chronological (oldest of that window first).
        Returns an empty list when ``limit`` is not positive or the anchor is
        missing from this session.
        """
        ...

    @abstractmethod
    async def get_message(self, message_id: UUID) -> Message | None: ...

    @abstractmethod
    async def set_message_embedding(self, message_id: UUID, embedding: list[float]) -> None: ...

    @abstractmethod
    async def search_messages(
        self,
        workspace_id: UUID,
        query_embedding: list[float],
        *,
        peer_id: UUID | None = None,
        session_id: UUID | None = None,
        limit: int = 10,
    ) -> list[ScoredMessage]: ...

    # --- Observations ---
    @abstractmethod
    async def create_observation(
        self,
        *,
        workspace_id: UUID,
        peer_id: UUID,
        source_message_id: UUID | None,
        content: str,
        kind: ObservationKind,
        confidence: float,
        embedding: list[float],
    ) -> Observation: ...

    @abstractmethod
    async def list_observations(
        self, workspace_id: UUID, peer_id: UUID, limit: int = 100
    ) -> list[Observation]: ...

    @abstractmethod
    async def search_observations(
        self,
        workspace_id: UUID,
        query_embedding: list[float],
        *,
        peer_id: UUID | None = None,
        limit: int = 10,
    ) -> list[ScoredObservation]: ...

    # --- Deriver queue ---
    @abstractmethod
    async def enqueue_deriver_job(
        self,
        *,
        workspace_id: UUID,
        session_id: UUID,
        message_id: UUID,
        peer_id: UUID,
    ) -> DeriverJob: ...

    @abstractmethod
    async def claim_pending_deriver_jobs(self, limit: int = 10) -> list[DeriverJob]: ...

    @abstractmethod
    async def complete_deriver_job(self, job_id: UUID) -> None: ...

    @abstractmethod
    async def fail_deriver_job(self, job_id: UUID, error: str) -> None: ...

    @abstractmethod
    async def get_deriver_status(self, workspace_id: UUID) -> DeriverStatus: ...

    async def close(self) -> None:  # noqa: B027
        """Close any database pools or connections."""
