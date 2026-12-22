"""Observations describe the peer who wrote the message and must quote it."""

from typing import Any

import pytest

from bootleg_honcho.domain.models import (
    Message,
    MessageCreate,
    Peer,
    PeerCreate,
    Session,
    SessionCreate,
    WorkspaceCreate,
)
from bootleg_honcho.providers.base import LLMProvider
from bootleg_honcho.services.deriver import (
    EXTRACTION_SYSTEM_PROMPT,
    DeriverWorker,
    quote_supported_by_message,
)
from bootleg_honcho.storage.memory import InMemoryStorageBackend
from tests.conftest import FakeEmbeddingProvider

# Phrases the extraction prompt has to keep. Rewording that drops one of these
# rules should fail this test on purpose.
_REQUIRED_PROMPT_PHRASES = (
    "same rules whether that peer's role is user or agent",
    "said or knows",
    "other person's traits",
    'Do not start an observation with "The user is"',
    "span copied from the new message",
    "Do not quote the context",
    "joke, sarcasm, hyperbole, or a one-off remark",
    "lasting trait",
    '"quote":',
)


class ScriptedLLM(LLMProvider):
    """Returns observations keyed by the exact text of the new message."""

    def __init__(self, observations_for: dict[str, list[dict[str, Any]]]) -> None:
        self.observations_for = observations_for
        self.systems: list[str] = []
        self.users: list[str] = []
        self.summary_calls = 0

    async def complete_json(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.1,
    ) -> dict[str, Any]:
        self.systems.append(system)
        self.users.append(user)
        matched = ""
        for content in self.observations_for:
            if user.endswith(content) and len(content) > len(matched):
                matched = content
        return {"observations": list(self.observations_for.get(matched, []))}

    async def complete(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.2,
    ) -> str:
        self.summary_calls += 1
        return "Summary grounded in observations."


async def _scene() -> tuple[InMemoryStorageBackend, Peer, Peer, Session]:
    storage = InMemoryStorageBackend()
    workspace = await storage.create_workspace(WorkspaceCreate(name="lab"))
    user = await storage.create_peer(workspace.id, PeerCreate(name="Jordan", role="user"))
    agent = await storage.create_peer(workspace.id, PeerCreate(name="Quinn", role="agent"))
    session = await storage.create_session(workspace.id, SessionCreate(name="chat"))
    return storage, user, agent, session


async def _say(
    storage: InMemoryStorageBackend, session: Session, peer: Peer, content: str
) -> Message:
    message = await storage.create_message(
        session.workspace_id,
        session.id,
        MessageCreate(peer_id=peer.id, content=content),
    )
    await storage.enqueue_deriver_job(
        workspace_id=session.workspace_id,
        session_id=session.id,
        message_id=message.id,
        peer_id=peer.id,
    )
    return message


def _worker(
    storage: InMemoryStorageBackend,
    llm: LLMProvider,
    *,
    dedup_threshold: float = 0.88,
) -> DeriverWorker:
    return DeriverWorker(
        storage=storage,
        llm=llm,
        embeddings=FakeEmbeddingProvider(),
        dedup_threshold=dedup_threshold,
    )


@pytest.mark.parametrize(
    ("quote", "message", "expected"),
    [
        ("I bake sourdough", "I bake sourdough every Sunday.", True),
        ("i BAKE sourdough", "I bake sourdough every Sunday.", True),
        ("I  bake\nsourdough", "I bake sourdough every Sunday.", True),
        ("\u201cI bake sourdough\u201d", "I bake sourdough every Sunday.", True),
        ("I bake sourdough!", "I bake sourdough every Sunday.", True),
        ("I bake sourdough, every Sunday", "I bake sourdough every Sunday.", True),
        ("I bake sourdough\u2026", "I bake sourdough every Sunday.", True),
        ("well known", "The cafe is well-known for soup.", True),
        ("well-known", "The cafe is well known for soup.", True),
        ("pages 3-5", "See pages 3\u20135 for the recipe.", True),
        ("Im a baker", "I\u2019m a baker.", True),
        ("I'm a baker", "I\u2019m a baker.", True),
        ("\uff29 bake", "I bake sourdough every Sunday.", True),
        ("I am 41", "I am 41 today.", True),
        ("41", "I am 41 today.", False),
        ("in", "I work in a bakery.", False),
        ("I am a doctor", "I bake sourdough every Sunday.", False),
        ("", "I bake sourdough every Sunday.", False),
        ("   ", "I bake sourdough every Sunday.", False),
        ("...", "I bake sourdough every Sunday.", False),
        ("I", "I bake sourdough every Sunday.", False),
        ("I bake sourdough on Mars", "I bake sourdough every Sunday.", False),
        ("I bake every Sunday", "I bake sourdough every Sunday.", False),
        ("I bake \u2026 Sunday", "I bake sourdough every Sunday.", False),
        ("I do like soup", "I don't like soup.", False),
        ("live", "I deliver fresh bread.", False),
        ("no", "I am not a doctor.", False),
        ("I am a baker", "I'm a baker.", False),
    ],
)
def test_quote_match_ignores_formatting_and_requires_the_same_tokens(
    quote: str, message: str, expected: bool
) -> None:
    assert quote_supported_by_message(quote, message) is expected


def test_non_string_quote_is_not_support() -> None:
    message = "I bake sourdough every Sunday."
    assert quote_supported_by_message(None, message) is False
    assert quote_supported_by_message(41, message) is False
    assert quote_supported_by_message(["I bake sourdough"], message) is False


async def test_extraction_prompt_is_shared_and_states_attribution_rules() -> None:
    storage, user, agent, session = await _scene()
    await _say(storage, session, user, "I bake sourdough every Sunday.")
    await _say(storage, session, agent, "I can keep notes about recipes.")
    llm = ScriptedLLM({})
    processed = await _worker(storage, llm).process_once()

    assert processed == 2
    assert llm.systems == [EXTRACTION_SYSTEM_PROMPT, EXTRACTION_SYSTEM_PROMPT]
    for phrase in _REQUIRED_PROMPT_PHRASES:
        assert phrase in EXTRACTION_SYSTEM_PROMPT
    assert "Peer name: Jordan (role: user)" in llm.users[0]
    assert "Peer name: Quinn (role: agent)" in llm.users[1]
    assert llm.summary_calls == 0


async def test_keeps_observation_whose_quote_is_in_the_source_message() -> None:
    storage, user, agent, session = await _scene()
    message = await _say(storage, session, user, "I bake sourdough every Sunday in Portland.")
    llm = ScriptedLLM(
        {
            message.content: [
                {
                    "content": "Jordan bakes sourdough every Sunday.",
                    "quote": "I bake sourdough every Sunday",
                    "kind": "explicit",
                    "confidence": 0.93,
                }
            ]
        }
    )
    await _worker(storage, llm).process_once()

    stored = await storage.list_observations(user.workspace_id, user.id)
    assert len(stored) == 1
    assert stored[0].content == "Jordan bakes sourdough every Sunday."
    assert stored[0].kind == "explicit"
    assert stored[0].confidence == 0.93
    assert stored[0].peer_id == user.id
    assert stored[0].source_message_id == message.id
    assert "quote" not in stored[0].model_dump()
    assert await storage.list_observations(agent.workspace_id, agent.id) == []
    refreshed = await storage.get_peer(user.workspace_id, user.id)
    assert refreshed is not None
    assert refreshed.summary == "Summary grounded in observations."
    assert llm.summary_calls == 1


async def test_drops_observation_when_quote_is_missing_or_not_in_the_message() -> None:
    storage, user, _agent, session = await _scene()
    message = await _say(storage, session, user, "I bake sourdough every Sunday in Portland.")
    llm = ScriptedLLM(
        {
            message.content: [
                {
                    "content": "Jordan bakes sourdough every Sunday.",
                    "kind": "explicit",
                    "confidence": 1.0,
                },
                {
                    "content": "Jordan is a doctor.",
                    "quote": "",
                    "kind": "explicit",
                    "confidence": 1.0,
                },
                {
                    "content": "Jordan lives in a hospital.",
                    "quote": "   ",
                    "kind": "deductive",
                    "confidence": 0.99,
                },
                {
                    "content": "Jordan is 41.",
                    "quote": None,
                    "kind": "explicit",
                    "confidence": 1.0,
                },
                {
                    "content": "Jordan's favorite number is 41.",
                    "quote": 41,
                    "kind": "explicit",
                    "confidence": 1.0,
                },
                {
                    "content": "Jordan is a doctor who bakes.",
                    "quote": "I am a doctor",
                    "kind": "explicit",
                    "confidence": 1.0,
                },
                {
                    "content": "Jordan bakes sourdough in Portland.",
                    "quote": "I bake sourdough",
                    "kind": "explicit",
                    "confidence": 0.9,
                },
            ]
        }
    )
    worker = _worker(storage, llm, dedup_threshold=1.01)
    processed = await worker.process_once()

    status = await storage.get_deriver_status(user.workspace_id)
    stored = await storage.list_observations(user.workspace_id, user.id)
    assert processed == 1
    assert status.completed == 1
    assert status.failed == 0
    assert [item.content for item in stored] == ["Jordan bakes sourdough in Portland."]
    assert message.id in storage.message_embeddings
    assert llm.summary_calls == 1


async def test_formatting_differences_in_a_quote_still_store_the_observation() -> None:
    storage, user, _agent, session = await _scene()
    message = await _say(storage, session, user, "I bake sourdough every Sunday.")
    llm = ScriptedLLM(
        {
            message.content: [
                {
                    "content": "Jordan bakes sourdough.",
                    "quote": "\u201cI bake sourdough\u201d",
                    "kind": "explicit",
                    "confidence": 0.9,
                },
                {
                    "content": "Jordan bakes on Sunday.",
                    "quote": "i BAKE\nsourdough every Sunday",
                    "kind": "explicit",
                    "confidence": 0.8,
                },
                {
                    "content": "Jordan mentioned baking sourdough.",
                    "quote": "I bake sourdough!",
                    "kind": "deductive",
                    "confidence": 0.7,
                },
                {
                    "content": "Jordan bakes every single day.",
                    "quote": "I bake every Sunday",
                    "kind": "inductive",
                    "confidence": 0.6,
                },
            ]
        }
    )
    await _worker(storage, llm, dedup_threshold=1.01).process_once()

    stored = await storage.list_observations(user.workspace_id, user.id)
    assert {item.content for item in stored} == {
        "Jordan bakes sourdough.",
        "Jordan bakes on Sunday.",
        "Jordan mentioned baking sourdough.",
    }


async def test_quote_from_context_is_not_support_for_the_other_peer() -> None:
    storage, user, agent, session = await _scene()
    user_message = "I coach youth soccer on Tuesdays."
    agent_message = "Noted, I will remember that."
    await _say(storage, session, user, user_message)
    await _say(storage, session, agent, agent_message)
    llm = ScriptedLLM(
        {
            user_message: [
                {
                    "content": "Jordan coaches youth soccer on Tuesdays.",
                    "quote": "I coach youth soccer on Tuesdays",
                    "kind": "explicit",
                    "confidence": 0.95,
                }
            ],
            agent_message: [
                {
                    "content": "Quinn coaches youth soccer on Tuesdays.",
                    "quote": "I coach youth soccer on Tuesdays.",
                    "kind": "explicit",
                    "confidence": 1.0,
                }
            ],
        }
    )
    await _worker(storage, llm).process_once()

    user_obs = await storage.list_observations(user.workspace_id, user.id)
    agent_obs = await storage.list_observations(agent.workspace_id, agent.id)
    status = await storage.get_deriver_status(user.workspace_id)
    assert [item.content for item in user_obs] == ["Jordan coaches youth soccer on Tuesdays."]
    assert agent_obs == []
    assert status.completed == 2
    assert status.failed == 0
    agent_peer = await storage.get_peer(agent.workspace_id, agent.id)
    assert agent_peer is not None
    assert agent_peer.summary is None
    assert llm.summary_calls == 1


async def test_third_person_fact_needs_a_quote_from_the_writing_peer() -> None:
    storage, user, _agent, session = await _scene()
    message = "My friend Riley just moved to Denver to study geology."
    await _say(storage, session, user, message)
    llm = ScriptedLLM(
        {
            message: [
                {
                    "content": "Jordan lives in Denver.",
                    "quote": "Jordan lives in Denver.",
                    "kind": "explicit",
                    "confidence": 1.0,
                },
                {
                    "content": "Riley studies geology.",
                    "quote": "studies geology",
                    "kind": "explicit",
                    "confidence": 1.0,
                },
                {
                    "content": "Jordan said their friend Riley moved to Denver to study geology.",
                    "quote": "moved to Denver to study geology",
                    "kind": "explicit",
                    "confidence": 0.92,
                },
            ]
        }
    )
    await _worker(storage, llm, dedup_threshold=1.01).process_once()

    stored = await storage.list_observations(user.workspace_id, user.id)
    assert [item.content for item in stored] == [
        "Jordan said their friend Riley moved to Denver to study geology."
    ]
    assert stored[0].peer_id == user.id


async def test_joke_rule_is_sent_and_an_unquoted_joke_is_dropped() -> None:
    storage, user, _agent, session = await _scene()
    message = "Ha, I am basically a professional astronaut. Kidding, I drive a bus."
    await _say(storage, session, user, message)
    llm = ScriptedLLM(
        {
            message: [
                {
                    "content": "Jordan is a professional astronaut.",
                    "quote": "I flew to Mars last year",
                    "kind": "explicit",
                    "confidence": 1.0,
                },
                {
                    "content": "Jordan drives a bus.",
                    "quote": "I drive a bus",
                    "kind": "explicit",
                    "confidence": 0.9,
                },
            ]
        }
    )
    await _worker(storage, llm, dedup_threshold=1.01).process_once()

    assert llm.systems == [EXTRACTION_SYSTEM_PROMPT]
    assert "one-off remark" in llm.systems[0]
    assert "joke" in llm.systems[0]
    stored = await storage.list_observations(user.workspace_id, user.id)
    assert [item.content for item in stored] == ["Jordan drives a bus."]
    assert stored[0].confidence == 0.9
