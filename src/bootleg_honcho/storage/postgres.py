"""PostgreSQL + pgvector storage backend using SQLAlchemy 2.x async + asyncpg."""

from datetime import UTC, datetime
from typing import cast
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from bootleg_honcho.domain.models import (
    DeriverJob,
    DeriverStatus,
    JobStatus,
    Message,
    MessageCreate,
    Observation,
    ObservationKind,
    Peer,
    PeerCreate,
    PeerRole,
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
from bootleg_honcho.storage.base import StorageBackend
from bootleg_honcho.storage.orm import (
    DeriverJobORM,
    MessageORM,
    ObservationORM,
    PeerORM,
    SessionORM,
    WorkspaceORM,
)


def _to_workspace(row: WorkspaceORM) -> Workspace:
    return Workspace(
        id=row.id,
        name=row.name,
        metadata=row.metadata_,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _to_peer(row: PeerORM) -> Peer:
    return Peer(
        id=row.id,
        workspace_id=row.workspace_id,
        name=row.name,
        role=cast(PeerRole, row.role),
        summary=row.summary,
        metadata=row.metadata_,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _to_session(row: SessionORM) -> Session:
    return Session(
        id=row.id,
        workspace_id=row.workspace_id,
        name=row.name,
        metadata=row.metadata_,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _to_message(row: MessageORM) -> Message:
    return Message(
        id=row.id,
        workspace_id=row.workspace_id,
        session_id=row.session_id,
        peer_id=row.peer_id,
        content=row.content,
        metadata=row.metadata_,
        created_at=row.created_at,
    )


def _to_observation(row: ObservationORM) -> Observation:
    return Observation(
        id=row.id,
        workspace_id=row.workspace_id,
        peer_id=row.peer_id,
        source_message_id=row.source_message_id,
        content=row.content,
        kind=cast(ObservationKind, row.kind),
        confidence=row.confidence,
        created_at=row.created_at,
    )


def _to_job(row: DeriverJobORM) -> DeriverJob:
    return DeriverJob(
        id=row.id,
        workspace_id=row.workspace_id,
        session_id=row.session_id,
        message_id=row.message_id,
        peer_id=row.peer_id,
        status=cast(JobStatus, row.status),
        error=row.error,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


class PostgresStorageBackend(StorageBackend):
    """Async PostgreSQL + pgvector implementation of StorageBackend."""

    def __init__(self, database_url: str) -> None:
        self._engine: AsyncEngine = create_async_engine(database_url, pool_pre_ping=True)
        self._session_factory: async_sessionmaker[AsyncSession] = async_sessionmaker(
            self._engine, expire_on_commit=False
        )

    async def close(self) -> None:
        await self._engine.dispose()

    # --- Workspaces ---
    async def create_workspace(self, data: WorkspaceCreate) -> Workspace:
        async with self._session_factory() as db:
            row = WorkspaceORM(name=data.name, metadata_=data.metadata)
            db.add(row)
            await db.commit()
            await db.refresh(row)
            return _to_workspace(row)

    async def list_workspaces(self) -> list[Workspace]:
        async with self._session_factory() as db:
            result = await db.execute(select(WorkspaceORM).order_by(WorkspaceORM.created_at.desc()))
            return [_to_workspace(r) for r in result.scalars().all()]

    async def get_workspace(self, workspace_id: UUID) -> Workspace | None:
        async with self._session_factory() as db:
            row = await db.get(WorkspaceORM, workspace_id)
            return _to_workspace(row) if row else None

    async def update_workspace(self, workspace_id: UUID, data: WorkspaceUpdate) -> Workspace | None:
        async with self._session_factory() as db:
            row = await db.get(WorkspaceORM, workspace_id)
            if row is None:
                return None
            if data.name is not None:
                row.name = data.name
            if data.metadata is not None:
                row.metadata_ = data.metadata
            row.updated_at = datetime.now(UTC)
            await db.commit()
            await db.refresh(row)
            return _to_workspace(row)

    async def delete_workspace(self, workspace_id: UUID) -> bool:
        async with self._session_factory() as db:
            row = await db.get(WorkspaceORM, workspace_id)
            if row is None:
                return False
            await db.delete(row)
            await db.commit()
            return True

    # --- Peers ---
    async def create_peer(self, workspace_id: UUID, data: PeerCreate) -> Peer:
        async with self._session_factory() as db:
            row = PeerORM(
                workspace_id=workspace_id,
                name=data.name,
                role=data.role,
                metadata_=data.metadata,
            )
            db.add(row)
            await db.commit()
            await db.refresh(row)
            return _to_peer(row)

    async def list_peers(self, workspace_id: UUID) -> list[Peer]:
        async with self._session_factory() as db:
            result = await db.execute(
                select(PeerORM)
                .where(PeerORM.workspace_id == workspace_id)
                .order_by(PeerORM.created_at.desc())
            )
            return [_to_peer(r) for r in result.scalars().all()]

    async def get_peer(self, workspace_id: UUID, peer_id: UUID) -> Peer | None:
        async with self._session_factory() as db:
            result = await db.execute(
                select(PeerORM).where(PeerORM.id == peer_id, PeerORM.workspace_id == workspace_id)
            )
            row = result.scalar_one_or_none()
            return _to_peer(row) if row else None

    async def update_peer(self, workspace_id: UUID, peer_id: UUID, data: PeerUpdate) -> Peer | None:
        async with self._session_factory() as db:
            result = await db.execute(
                select(PeerORM).where(PeerORM.id == peer_id, PeerORM.workspace_id == workspace_id)
            )
            row = result.scalar_one_or_none()
            if row is None:
                return None
            if data.name is not None:
                row.name = data.name
            if data.role is not None:
                row.role = data.role
            if data.metadata is not None:
                row.metadata_ = data.metadata
            row.updated_at = datetime.now(UTC)
            await db.commit()
            await db.refresh(row)
            return _to_peer(row)

    async def update_peer_summary(
        self, workspace_id: UUID, peer_id: UUID, summary: str
    ) -> Peer | None:
        async with self._session_factory() as db:
            result = await db.execute(
                select(PeerORM).where(PeerORM.id == peer_id, PeerORM.workspace_id == workspace_id)
            )
            row = result.scalar_one_or_none()
            if row is None:
                return None
            row.summary = summary
            row.updated_at = datetime.now(UTC)
            await db.commit()
            await db.refresh(row)
            return _to_peer(row)

    async def delete_peer(self, workspace_id: UUID, peer_id: UUID) -> bool:
        async with self._session_factory() as db:
            result = await db.execute(
                select(PeerORM).where(PeerORM.id == peer_id, PeerORM.workspace_id == workspace_id)
            )
            row = result.scalar_one_or_none()
            if row is None:
                return False
            await db.delete(row)
            await db.commit()
            return True

    # --- Sessions ---
    async def create_session(self, workspace_id: UUID, data: SessionCreate) -> Session:
        async with self._session_factory() as db:
            row = SessionORM(workspace_id=workspace_id, name=data.name, metadata_=data.metadata)
            db.add(row)
            await db.commit()
            await db.refresh(row)
            return _to_session(row)

    async def list_sessions(self, workspace_id: UUID) -> list[Session]:
        async with self._session_factory() as db:
            result = await db.execute(
                select(SessionORM)
                .where(SessionORM.workspace_id == workspace_id)
                .order_by(SessionORM.created_at.desc())
            )
            return [_to_session(r) for r in result.scalars().all()]

    async def get_session(self, workspace_id: UUID, session_id: UUID) -> Session | None:
        async with self._session_factory() as db:
            result = await db.execute(
                select(SessionORM).where(
                    SessionORM.id == session_id,
                    SessionORM.workspace_id == workspace_id,
                )
            )
            row = result.scalar_one_or_none()
            return _to_session(row) if row else None

    async def update_session(
        self, workspace_id: UUID, session_id: UUID, data: SessionUpdate
    ) -> Session | None:
        async with self._session_factory() as db:
            result = await db.execute(
                select(SessionORM).where(
                    SessionORM.id == session_id,
                    SessionORM.workspace_id == workspace_id,
                )
            )
            row = result.scalar_one_or_none()
            if row is None:
                return None
            if data.name is not None:
                row.name = data.name
            if data.metadata is not None:
                row.metadata_ = data.metadata
            row.updated_at = datetime.now(UTC)
            await db.commit()
            await db.refresh(row)
            return _to_session(row)

    async def delete_session(self, workspace_id: UUID, session_id: UUID) -> bool:
        async with self._session_factory() as db:
            result = await db.execute(
                select(SessionORM).where(
                    SessionORM.id == session_id,
                    SessionORM.workspace_id == workspace_id,
                )
            )
            row = result.scalar_one_or_none()
            if row is None:
                return False
            await db.delete(row)
            await db.commit()
            return True

    # --- Messages ---
    async def create_message(
        self,
        workspace_id: UUID,
        session_id: UUID,
        data: MessageCreate,
        embedding: list[float] | None = None,
    ) -> Message:
        async with self._session_factory() as db:
            row = MessageORM(
                workspace_id=workspace_id,
                session_id=session_id,
                peer_id=data.peer_id,
                content=data.content,
                embedding=embedding,
                metadata_=data.metadata,
            )
            db.add(row)
            await db.commit()
            await db.refresh(row)
            return _to_message(row)

    async def list_messages(
        self, workspace_id: UUID, session_id: UUID, limit: int = 100
    ) -> list[Message]:
        async with self._session_factory() as db:
            result = await db.execute(
                select(MessageORM)
                .where(
                    MessageORM.workspace_id == workspace_id,
                    MessageORM.session_id == session_id,
                )
                .order_by(MessageORM.created_at.asc())
                .limit(limit)
            )
            return [_to_message(r) for r in result.scalars().all()]

    async def list_preceding_messages(
        self,
        workspace_id: UUID,
        session_id: UUID,
        message_id: UUID,
        limit: int = 10,
    ) -> list[Message]:
        if limit <= 0:
            return []
        async with self._session_factory() as db:
            anchor = await db.get(MessageORM, message_id)
            if (
                anchor is None
                or anchor.workspace_id != workspace_id
                or anchor.session_id != session_id
            ):
                return []
            # Bind the cutoff as a value. Same-timestamp rows are excluded so a
            # message posted later in the same instant cannot enter the context.
            cutoff = anchor.created_at
            result = await db.execute(
                select(MessageORM)
                .where(
                    MessageORM.workspace_id == workspace_id,
                    MessageORM.session_id == session_id,
                    MessageORM.created_at < cutoff,
                )
                .order_by(MessageORM.created_at.desc(), MessageORM.id.desc())
                .limit(limit)
            )
            rows = [_to_message(row) for row in result.scalars().all()]
        rows.reverse()
        return rows

    async def get_message(self, message_id: UUID) -> Message | None:
        async with self._session_factory() as db:
            row = await db.get(MessageORM, message_id)
            return _to_message(row) if row else None

    async def set_message_embedding(self, message_id: UUID, embedding: list[float]) -> None:
        async with self._session_factory() as db:
            row = await db.get(MessageORM, message_id)
            if row is not None:
                row.embedding = embedding
                await db.commit()

    async def search_messages(
        self,
        workspace_id: UUID,
        query_embedding: list[float],
        *,
        peer_id: UUID | None = None,
        session_id: UUID | None = None,
        limit: int = 10,
    ) -> list[ScoredMessage]:
        async with self._session_factory() as db:
            distance = MessageORM.embedding.cosine_distance(query_embedding)
            stmt = (
                select(MessageORM, (1.0 - distance).label("score"))
                .where(
                    MessageORM.workspace_id == workspace_id,
                    MessageORM.embedding.is_not(None),
                )
                .order_by(distance.asc())
                .limit(limit)
            )
            if peer_id is not None:
                stmt = stmt.where(MessageORM.peer_id == peer_id)
            if session_id is not None:
                stmt = stmt.where(MessageORM.session_id == session_id)
            result = await db.execute(stmt)
            return [
                ScoredMessage(message=_to_message(row), score=round(float(score), 4))
                for row, score in result.all()
            ]

    # --- Observations ---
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
    ) -> Observation:
        async with self._session_factory() as db:
            row = ObservationORM(
                workspace_id=workspace_id,
                peer_id=peer_id,
                source_message_id=source_message_id,
                content=content,
                kind=kind,
                confidence=confidence,
                embedding=embedding,
            )
            db.add(row)
            await db.commit()
            await db.refresh(row)
            return _to_observation(row)

    async def list_observations(
        self, workspace_id: UUID, peer_id: UUID, limit: int = 100
    ) -> list[Observation]:
        async with self._session_factory() as db:
            result = await db.execute(
                select(ObservationORM)
                .where(
                    ObservationORM.workspace_id == workspace_id,
                    ObservationORM.peer_id == peer_id,
                )
                .order_by(ObservationORM.created_at.desc())
                .limit(limit)
            )
            return [_to_observation(r) for r in result.scalars().all()]

    async def search_observations(
        self,
        workspace_id: UUID,
        query_embedding: list[float],
        *,
        peer_id: UUID | None = None,
        limit: int = 10,
    ) -> list[ScoredObservation]:
        async with self._session_factory() as db:
            distance = ObservationORM.embedding.cosine_distance(query_embedding)
            stmt = (
                select(ObservationORM, (1.0 - distance).label("score"))
                .where(ObservationORM.workspace_id == workspace_id)
                .order_by(distance.asc())
                .limit(limit)
            )
            if peer_id is not None:
                stmt = stmt.where(ObservationORM.peer_id == peer_id)
            result = await db.execute(stmt)
            return [
                ScoredObservation(observation=_to_observation(row), score=round(float(score), 4))
                for row, score in result.all()
            ]

    # --- Deriver queue ---
    async def enqueue_deriver_job(
        self,
        *,
        workspace_id: UUID,
        session_id: UUID,
        message_id: UUID,
        peer_id: UUID,
    ) -> DeriverJob:
        async with self._session_factory() as db:
            row = DeriverJobORM(
                workspace_id=workspace_id,
                session_id=session_id,
                message_id=message_id,
                peer_id=peer_id,
                status="pending",
            )
            db.add(row)
            await db.commit()
            await db.refresh(row)
            return _to_job(row)

    async def claim_pending_deriver_jobs(self, limit: int = 10) -> list[DeriverJob]:
        async with self._session_factory() as db:
            stmt = (
                select(DeriverJobORM)
                .where(DeriverJobORM.status == "pending")
                .order_by(DeriverJobORM.created_at.asc())
                .limit(limit)
                .with_for_update(skip_locked=True)
            )
            result = await db.execute(stmt)
            rows = list(result.scalars().all())
            now = datetime.now(UTC)
            for row in rows:
                row.status = "processing"
                row.updated_at = now
            await db.commit()
            return [_to_job(r) for r in rows]

    async def complete_deriver_job(self, job_id: UUID) -> None:
        async with self._session_factory() as db:
            row = await db.get(DeriverJobORM, job_id)
            if row is not None:
                row.status = "completed"
                row.error = None
                row.updated_at = datetime.now(UTC)
                await db.commit()

    async def fail_deriver_job(self, job_id: UUID, error: str) -> None:
        async with self._session_factory() as db:
            row = await db.get(DeriverJobORM, job_id)
            if row is not None:
                row.status = "failed"
                row.error = error[:2000]
                row.updated_at = datetime.now(UTC)
                await db.commit()

    async def get_deriver_status(self, workspace_id: UUID) -> DeriverStatus:
        async with self._session_factory() as db:
            result = await db.execute(
                select(DeriverJobORM.status, func.count(DeriverJobORM.id))
                .where(DeriverJobORM.workspace_id == workspace_id)
                .group_by(DeriverJobORM.status)
            )
            counts = {status: int(cnt) for status, cnt in result.all()}
            return DeriverStatus(
                pending=counts.get("pending", 0),
                processing=counts.get("processing", 0),
                completed=counts.get("completed", 0),
                failed=counts.get("failed", 0),
            )
