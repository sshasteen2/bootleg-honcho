"""In-memory StorageBackend with pure-Python cosine similarity for fast isolated tests."""

import math
from datetime import UTC, datetime
from uuid import UUID, uuid4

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
from bootleg_honcho.storage.base import StorageBackend


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class InMemoryStorageBackend(StorageBackend):
    """In-memory implementation of StorageBackend (great for unit and e2e tests)."""

    def __init__(self) -> None:
        self.workspaces: dict[UUID, Workspace] = {}
        self.peers: dict[UUID, Peer] = {}
        self.sessions: dict[UUID, Session] = {}
        self.messages: dict[UUID, Message] = {}
        self.message_embeddings: dict[UUID, list[float]] = {}
        self.observations: dict[UUID, Observation] = {}
        self.observation_embeddings: dict[UUID, list[float]] = {}
        self.jobs: dict[UUID, DeriverJob] = {}

    # --- Workspaces ---
    async def create_workspace(self, data: WorkspaceCreate) -> Workspace:
        now = datetime.now(UTC)
        ws = Workspace(
            id=uuid4(),
            name=data.name,
            metadata=dict(data.metadata),
            created_at=now,
            updated_at=now,
        )
        self.workspaces[ws.id] = ws
        return ws

    async def list_workspaces(self) -> list[Workspace]:
        return sorted(self.workspaces.values(), key=lambda w: w.created_at, reverse=True)

    async def get_workspace(self, workspace_id: UUID) -> Workspace | None:
        return self.workspaces.get(workspace_id)

    async def update_workspace(self, workspace_id: UUID, data: WorkspaceUpdate) -> Workspace | None:
        ws = self.workspaces.get(workspace_id)
        if ws is None:
            return None
        updated = ws.model_copy(
            update={
                "name": data.name if data.name is not None else ws.name,
                "metadata": data.metadata if data.metadata is not None else ws.metadata,
                "updated_at": datetime.now(UTC),
            }
        )
        self.workspaces[workspace_id] = updated
        return updated

    async def delete_workspace(self, workspace_id: UUID) -> bool:
        if workspace_id not in self.workspaces:
            return False
        del self.workspaces[workspace_id]
        self.peers = {k: v for k, v in self.peers.items() if v.workspace_id != workspace_id}
        self.sessions = {k: v for k, v in self.sessions.items() if v.workspace_id != workspace_id}
        self.messages = {k: v for k, v in self.messages.items() if v.workspace_id != workspace_id}
        self.observations = {
            k: v for k, v in self.observations.items() if v.workspace_id != workspace_id
        }
        self.jobs = {k: v for k, v in self.jobs.items() if v.workspace_id != workspace_id}
        return True

    # --- Peers ---
    async def create_peer(self, workspace_id: UUID, data: PeerCreate) -> Peer:
        now = datetime.now(UTC)
        peer = Peer(
            id=uuid4(),
            workspace_id=workspace_id,
            name=data.name,
            role=data.role,
            summary=None,
            metadata=dict(data.metadata),
            created_at=now,
            updated_at=now,
        )
        self.peers[peer.id] = peer
        return peer

    async def list_peers(self, workspace_id: UUID) -> list[Peer]:
        return sorted(
            [p for p in self.peers.values() if p.workspace_id == workspace_id],
            key=lambda p: p.created_at,
            reverse=True,
        )

    async def get_peer(self, workspace_id: UUID, peer_id: UUID) -> Peer | None:
        peer = self.peers.get(peer_id)
        if peer and peer.workspace_id == workspace_id:
            return peer
        return None

    async def update_peer(self, workspace_id: UUID, peer_id: UUID, data: PeerUpdate) -> Peer | None:
        peer = await self.get_peer(workspace_id, peer_id)
        if peer is None:
            return None
        updated = peer.model_copy(
            update={
                "name": data.name if data.name is not None else peer.name,
                "role": data.role if data.role is not None else peer.role,
                "metadata": data.metadata if data.metadata is not None else peer.metadata,
                "updated_at": datetime.now(UTC),
            }
        )
        self.peers[peer_id] = updated
        return updated

    async def update_peer_summary(
        self, workspace_id: UUID, peer_id: UUID, summary: str
    ) -> Peer | None:
        peer = await self.get_peer(workspace_id, peer_id)
        if peer is None:
            return None
        updated = peer.model_copy(update={"summary": summary, "updated_at": datetime.now(UTC)})
        self.peers[peer_id] = updated
        return updated

    async def delete_peer(self, workspace_id: UUID, peer_id: UUID) -> bool:
        peer = await self.get_peer(workspace_id, peer_id)
        if peer is None:
            return False
        del self.peers[peer_id]
        return True

    # --- Sessions ---
    async def create_session(self, workspace_id: UUID, data: SessionCreate) -> Session:
        now = datetime.now(UTC)
        sess = Session(
            id=uuid4(),
            workspace_id=workspace_id,
            name=data.name,
            metadata=dict(data.metadata),
            created_at=now,
            updated_at=now,
        )
        self.sessions[sess.id] = sess
        return sess

    async def list_sessions(self, workspace_id: UUID) -> list[Session]:
        return sorted(
            [s for s in self.sessions.values() if s.workspace_id == workspace_id],
            key=lambda s: s.created_at,
            reverse=True,
        )

    async def get_session(self, workspace_id: UUID, session_id: UUID) -> Session | None:
        sess = self.sessions.get(session_id)
        if sess and sess.workspace_id == workspace_id:
            return sess
        return None

    async def update_session(
        self, workspace_id: UUID, session_id: UUID, data: SessionUpdate
    ) -> Session | None:
        sess = await self.get_session(workspace_id, session_id)
        if sess is None:
            return None
        updated = sess.model_copy(
            update={
                "name": data.name if data.name is not None else sess.name,
                "metadata": data.metadata if data.metadata is not None else sess.metadata,
                "updated_at": datetime.now(UTC),
            }
        )
        self.sessions[session_id] = updated
        return updated

    async def delete_session(self, workspace_id: UUID, session_id: UUID) -> bool:
        sess = await self.get_session(workspace_id, session_id)
        if sess is None:
            return False
        del self.sessions[session_id]
        return True

    # --- Messages ---
    async def create_message(
        self,
        workspace_id: UUID,
        session_id: UUID,
        data: MessageCreate,
        embedding: list[float] | None = None,
    ) -> Message:
        msg = Message(
            id=uuid4(),
            workspace_id=workspace_id,
            session_id=session_id,
            peer_id=data.peer_id,
            content=data.content,
            metadata=dict(data.metadata),
            created_at=datetime.now(UTC),
        )
        self.messages[msg.id] = msg
        if embedding is not None:
            self.message_embeddings[msg.id] = list(embedding)
        return msg

    def _session_messages(self, workspace_id: UUID, session_id: UUID) -> list[Message]:
        return [
            m
            for m in self.messages.values()
            if m.workspace_id == workspace_id and m.session_id == session_id
        ]

    async def list_messages(
        self, workspace_id: UUID, session_id: UUID, limit: int = 100
    ) -> list[Message]:
        msgs = self._session_messages(workspace_id, session_id)
        return sorted(msgs, key=lambda m: m.created_at)[:limit]

    async def list_preceding_messages(
        self,
        workspace_id: UUID,
        session_id: UUID,
        message_id: UUID,
        limit: int = 10,
    ) -> list[Message]:
        if limit <= 0:
            return []
        anchor = self.messages.get(message_id)
        if anchor is None or anchor.workspace_id != workspace_id or anchor.session_id != session_id:
            return []
        earlier = [
            m
            for m in self._session_messages(workspace_id, session_id)
            if m.created_at < anchor.created_at
        ]
        # id is only a tie-break among messages already strictly earlier than the
        # anchor, matching the Postgres ORDER BY created_at, id.
        earlier.sort(key=lambda m: (m.created_at, m.id))
        return earlier[-limit:]

    async def get_message(self, message_id: UUID) -> Message | None:
        return self.messages.get(message_id)

    async def set_message_embedding(self, message_id: UUID, embedding: list[float]) -> None:
        self.message_embeddings[message_id] = list(embedding)

    async def search_messages(
        self,
        workspace_id: UUID,
        query_embedding: list[float],
        *,
        peer_id: UUID | None = None,
        session_id: UUID | None = None,
        limit: int = 10,
    ) -> list[ScoredMessage]:
        scored: list[ScoredMessage] = []
        for msg in self.messages.values():
            if msg.workspace_id != workspace_id:
                continue
            if peer_id is not None and msg.peer_id != peer_id:
                continue
            if session_id is not None and msg.session_id != session_id:
                continue
            emb = self.message_embeddings.get(msg.id)
            if emb is None:
                continue
            score = round(_cosine_similarity(query_embedding, emb), 4)
            scored.append(ScoredMessage(message=msg, score=score))
        scored.sort(key=lambda s: s.score, reverse=True)
        return scored[:limit]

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
        obs = Observation(
            id=uuid4(),
            workspace_id=workspace_id,
            peer_id=peer_id,
            source_message_id=source_message_id,
            content=content,
            kind=kind,
            confidence=confidence,
            created_at=datetime.now(UTC),
        )
        self.observations[obs.id] = obs
        self.observation_embeddings[obs.id] = list(embedding)
        return obs

    async def list_observations(
        self, workspace_id: UUID, peer_id: UUID, limit: int = 100
    ) -> list[Observation]:
        obs = [
            o
            for o in self.observations.values()
            if o.workspace_id == workspace_id and o.peer_id == peer_id
        ]
        return sorted(obs, key=lambda o: o.created_at, reverse=True)[:limit]

    async def search_observations(
        self,
        workspace_id: UUID,
        query_embedding: list[float],
        *,
        peer_id: UUID | None = None,
        limit: int = 10,
    ) -> list[ScoredObservation]:
        scored: list[ScoredObservation] = []
        for obs in self.observations.values():
            if obs.workspace_id != workspace_id:
                continue
            if peer_id is not None and obs.peer_id != peer_id:
                continue
            emb = self.observation_embeddings.get(obs.id)
            if emb is None:
                continue
            score = round(_cosine_similarity(query_embedding, emb), 4)
            scored.append(ScoredObservation(observation=obs, score=score))
        scored.sort(key=lambda s: s.score, reverse=True)
        return scored[:limit]

    # --- Deriver queue ---
    async def enqueue_deriver_job(
        self,
        *,
        workspace_id: UUID,
        session_id: UUID,
        message_id: UUID,
        peer_id: UUID,
    ) -> DeriverJob:
        now = datetime.now(UTC)
        job = DeriverJob(
            id=uuid4(),
            workspace_id=workspace_id,
            session_id=session_id,
            message_id=message_id,
            peer_id=peer_id,
            status="pending",
            created_at=now,
            updated_at=now,
        )
        self.jobs[job.id] = job
        return job

    async def claim_pending_deriver_jobs(self, limit: int = 10) -> list[DeriverJob]:
        pending = sorted(
            [j for j in self.jobs.values() if j.status == "pending"],
            key=lambda j: j.created_at,
        )[:limit]
        now = datetime.now(UTC)
        claimed: list[DeriverJob] = []
        for job in pending:
            updated = job.model_copy(update={"status": "processing", "updated_at": now})
            self.jobs[job.id] = updated
            claimed.append(updated)
        return claimed

    async def complete_deriver_job(self, job_id: UUID) -> None:
        job = self.jobs.get(job_id)
        if job is not None:
            self.jobs[job_id] = job.model_copy(
                update={"status": "completed", "error": None, "updated_at": datetime.now(UTC)}
            )

    async def fail_deriver_job(self, job_id: UUID, error: str) -> None:
        job = self.jobs.get(job_id)
        if job is not None:
            self.jobs[job_id] = job.model_copy(
                update={"status": "failed", "error": error[:2000], "updated_at": datetime.now(UTC)}
            )

    async def get_deriver_status(self, workspace_id: UUID) -> DeriverStatus:
        jobs = [j for j in self.jobs.values() if j.workspace_id == workspace_id]
        return DeriverStatus(
            pending=sum(1 for j in jobs if j.status == "pending"),
            processing=sum(1 for j in jobs if j.status == "processing"),
            completed=sum(1 for j in jobs if j.status == "completed"),
            failed=sum(1 for j in jobs if j.status == "failed"),
        )
