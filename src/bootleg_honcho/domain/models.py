"""Pydantic domain models and request/response schemas."""

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class WorkspaceCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    metadata: dict[str, Any] = Field(default_factory=dict)


class WorkspaceUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=200)
    metadata: dict[str, Any] | None = None


class Workspace(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime


PeerRole = Literal["user", "agent", "system"]


class PeerCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    role: PeerRole = "user"
    metadata: dict[str, Any] = Field(default_factory=dict)


class PeerUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=200)
    role: PeerRole | None = None
    metadata: dict[str, Any] | None = None


class Peer(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    workspace_id: UUID
    name: str
    role: PeerRole
    summary: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime


class SessionCreate(BaseModel):
    name: str | None = Field(default=None, max_length=200)
    metadata: dict[str, Any] = Field(default_factory=dict)


class SessionUpdate(BaseModel):
    name: str | None = Field(default=None, max_length=200)
    metadata: dict[str, Any] | None = None


class Session(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    workspace_id: UUID
    name: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime


class MessageCreate(BaseModel):
    peer_id: UUID
    content: str = Field(..., min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Message(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    workspace_id: UUID
    session_id: UUID
    peer_id: UUID
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


ObservationKind = Literal["explicit", "deductive", "inductive"]


class Observation(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    workspace_id: UUID
    peer_id: UUID
    source_message_id: UUID | None = None
    content: str
    kind: ObservationKind = "explicit"
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    created_at: datetime


JobStatus = Literal["pending", "processing", "completed", "failed"]


class DeriverJob(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    workspace_id: UUID
    session_id: UUID
    message_id: UUID
    peer_id: UUID
    status: JobStatus = "pending"
    error: str | None = None
    created_at: datetime
    updated_at: datetime


class DeriverStatus(BaseModel):
    pending: int
    processing: int
    completed: int
    failed: int


class PeerRepresentation(BaseModel):
    peer: Peer
    summary: str
    observation_count: int
    observations: list[Observation]


class DialecticRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k_observations: int = Field(default=8, ge=1, le=50)
    top_k_messages: int = Field(default=5, ge=0, le=30)


class ScoredObservation(BaseModel):
    observation: Observation
    score: float


class ScoredMessage(BaseModel):
    message: Message
    score: float


class DialecticResponse(BaseModel):
    peer_id: UUID
    query: str
    answer: str
    observations: list[ScoredObservation]
    messages: list[ScoredMessage]


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    scope: Literal["observations", "messages", "all"] = "all"
    peer_id: UUID | None = None
    session_id: UUID | None = None
    limit: int = Field(default=10, ge=1, le=50)


class SearchResponse(BaseModel):
    query: str
    observations: list[ScoredObservation] = Field(default_factory=list)
    messages: list[ScoredMessage] = Field(default_factory=list)
