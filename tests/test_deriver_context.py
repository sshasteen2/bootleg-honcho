"""Extraction context is the preceding messages, each labeled with its speaker."""

from datetime import UTC, datetime, timedelta
from typing import Any

import httpx

from bootleg_honcho.domain.models import (
    Message,
    MessageCreate,
    Peer,
    PeerCreate,
    SessionCreate,
    WorkspaceCreate,
)
from bootleg_honcho.services.deriver import DeriverWorker
from bootleg_honcho.storage.memory import InMemoryStorageBackend
from tests.conftest import FakeEmbeddingProvider, FakeLLMProvider


class RecordingLLM(FakeLLMProvider):
    """Fake provider that keeps every extraction prompt for assertions."""

    def __init__(self) -> None:
        self.user_prompts: list[str] = []

    async def complete_json(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.1,
    ) -> dict[str, Any]:
        self.user_prompts.append(user)
        return await super().complete_json(system=system, user=user, temperature=temperature)


def _context_block(prompt: str) -> str:
    rest = prompt.split("Recent session messages:\n", 1)[1]
    return rest.split("\n\nNew message from ", 1)[0]


def _speaker(index: int) -> str:
    return "Ada" if index % 2 == 0 else "Bea"


def _line(index: int) -> str:
    return f"- {_speaker(index)}: turn-{index:02d}"


async def _conversation(
    count: int,
) -> tuple[InMemoryStorageBackend, RecordingLLM, DeriverWorker, list[Message], list[Peer]]:
    storage = InMemoryStorageBackend()
    workspace = await storage.create_workspace(WorkspaceCreate(name="lab"))
    ada = await storage.create_peer(workspace.id, PeerCreate(name="Ada", role="user"))
    bea = await storage.create_peer(workspace.id, PeerCreate(name="Bea", role="agent"))
    session = await storage.create_session(workspace.id, SessionCreate(name="turns"))
    peers = [ada, bea]
    base = datetime(2026, 6, 1, tzinfo=UTC)
    messages: list[Message] = []
    for index in range(count):
        author = peers[index % 2]
        created = await storage.create_message(
            workspace.id,
            session.id,
            MessageCreate(peer_id=author.id, content=f"turn-{index:02d}"),
        )
        stored = created.model_copy(update={"created_at": base + timedelta(seconds=index)})
        storage.messages[created.id] = stored
        messages.append(stored)
        await storage.enqueue_deriver_job(
            workspace_id=workspace.id,
            session_id=session.id,
            message_id=stored.id,
            peer_id=author.id,
        )
    llm = RecordingLLM()
    worker = DeriverWorker(storage=storage, llm=llm, embeddings=FakeEmbeddingProvider())
    return storage, llm, worker, messages, peers


async def _process(
    storage: InMemoryStorageBackend, worker: DeriverWorker, message: Message
) -> None:
    job = next(item for item in storage.jobs.values() if item.message_id == message.id)
    await worker._process_job(job)


async def test_long_session_uses_nearest_preceding_messages_with_speakers() -> None:
    storage, llm, worker, messages, _peers = await _conversation(16)

    await _process(storage, worker, messages[12])

    prompt = llm.user_prompts[-1]
    assert _context_block(prompt).splitlines() == [_line(index) for index in range(7, 12)]
    assert "New message from Ada:\nturn-12" in prompt


async def test_context_omits_messages_posted_after_the_current_one() -> None:
    storage, llm, worker, messages, _peers = await _conversation(16)

    await _process(storage, worker, messages[1])
    assert _context_block(llm.user_prompts[-1]).splitlines() == [_line(0)]

    await _process(storage, worker, messages[0])
    prompt = llm.user_prompts[-1]
    assert _context_block(prompt) == "(none)"
    for index in range(1, 16):
        assert f"turn-{index:02d}" not in prompt


async def test_deleted_speaker_is_labeled_unknown() -> None:
    storage, llm, worker, messages, peers = await _conversation(3)
    deleted = await storage.delete_peer(peers[1].workspace_id, peers[1].id)
    assert deleted is True

    await _process(storage, worker, messages[2])

    assert _context_block(llm.user_prompts[-1]).splitlines() == [
        "- Ada: turn-00",
        "- unknown: turn-01",
    ]


async def test_list_messages_stays_oldest_first_and_preceding_window_is_bounded() -> None:
    storage, _llm, _worker, messages, peers = await _conversation(16)
    session_id = messages[0].session_id
    workspace_id = messages[0].workspace_id

    oldest = await storage.list_messages(workspace_id, session_id, limit=10)
    assert [item.content for item in oldest] == [f"turn-{index:02d}" for index in range(10)]

    preceding = await storage.list_preceding_messages(
        workspace_id, session_id, messages[12].id, limit=10
    )
    assert [item.content for item in preceding] == [f"turn-{index:02d}" for index in range(2, 12)]

    other = await storage.create_session(workspace_id, SessionCreate(name="elsewhere"))
    foreign = await storage.create_message(
        workspace_id,
        other.id,
        MessageCreate(peer_id=peers[0].id, content="other-session"),
    )
    storage.messages[foreign.id] = foreign.model_copy(
        update={"created_at": datetime(2026, 5, 1, tzinfo=UTC)}
    )
    scoped = await storage.list_preceding_messages(
        workspace_id, session_id, messages[12].id, limit=10
    )
    assert "other-session" not in [item.content for item in scoped]

    same_time = messages[4].created_at
    storage.messages[messages[3].id] = messages[3].model_copy(update={"created_at": same_time})
    tied = await storage.list_preceding_messages(workspace_id, session_id, messages[4].id, limit=10)
    assert messages[3].id not in [item.id for item in tied]
    assert [item.content for item in tied] == [f"turn-{index:02d}" for index in range(3)]

    empty = await storage.list_preceding_messages(workspace_id, session_id, messages[4].id, limit=0)
    assert empty == []
    assert (
        await storage.list_preceding_messages(workspace_id, other.id, messages[4].id, limit=5) == []
    )


async def test_get_session_messages_returns_oldest_first(client: httpx.AsyncClient) -> None:
    workspace = (await client.post("/v1/workspaces", json={"name": "lab"})).json()
    peer = (
        await client.post(
            f"/v1/workspaces/{workspace['id']}/peers",
            json={"name": "Ada", "role": "user"},
        )
    ).json()
    session = (
        await client.post(
            f"/v1/workspaces/{workspace['id']}/sessions",
            json={"name": "turns"},
        )
    ).json()
    contents = [f"turn-{index:02d}" for index in range(12)]
    for content in contents:
        created = await client.post(
            f"/v1/workspaces/{workspace['id']}/sessions/{session['id']}/messages",
            json={"peer_id": peer["id"], "content": content},
        )
        assert created.status_code == 201

    listed = await client.get(
        f"/v1/workspaces/{workspace['id']}/sessions/{session['id']}/messages",
        params={"limit": 5},
    )
    assert listed.status_code == 200
    assert [item["content"] for item in listed.json()] == contents[:5]
