"""Conversation fixtures for the local memory and chat eval."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ScoreMode = Literal["scored", "baseline"]
MatchMethod = Literal["embedding", "judge"]
FactStatus = Literal["current", "superseded"]
PeerRole = Literal["user", "agent", "system"]

# Skills the fixture set has to cover. `summary` is optional and only used
# when a representation check fits the conversation.
CATEGORIES = frozenset(
    {
        "explicit",
        "multi_session",
        "knowledge_update",
        "contradiction",
        "temporal",
        "abstention",
        "inference",
        "attribution",
        "joke",
        "one_off",
        "dedup",
        "summary",
    }
)

# These stay baseline until issue #16 can mark a fact current or superseded.
UPDATE_CATEGORIES = frozenset({"knowledge_update", "contradiction"})


class FixturePeer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str = Field(min_length=1)
    name: str = Field(min_length=1)
    role: PeerRole = "user"


class FixtureMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    peer: str = Field(min_length=1)
    content: str = Field(min_length=1)


class FixtureSession(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    messages: list[FixtureMessage] = Field(min_length=1)


class ExpectedFact(BaseModel):
    """A fact the deriver should store.

    ``score_mode`` is ``baseline`` for updates and contradictions until #16.
    Flipping that field to ``scored`` is enough to start failing the run on
    them. ``status`` and ``superseded_by`` describe the timeline #16 will
    store, and they stay on the fact either way.
    """

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    peer: str = Field(min_length=1)
    text: str = Field(min_length=1)
    category: str
    score_mode: ScoreMode = "scored"
    match: MatchMethod = "embedding"
    status: FactStatus | None = None
    superseded_by: str | None = None


class AbsentFact(BaseModel):
    """A fact that must not be stored. A hit counts as a false positive."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    peer: str = Field(min_length=1)
    text: str = Field(min_length=1)
    category: str
    score_mode: ScoreMode = "scored"


class DedupExpectation(BaseModel):
    """How many copies of one repeated fact may remain after dedup."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    peer: str = Field(min_length=1)
    text: str = Field(min_length=1)
    category: str = "dedup"
    stated_times: int = Field(ge=2)
    max_copies: int = Field(default=1, ge=1)
    score_mode: ScoreMode = "scored"


class ExpectedQuestion(BaseModel):
    """A dialectic question. Abstention is scored by embedding, not the judge."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    peer: str = Field(min_length=1)
    query: str = Field(min_length=1)
    category: str
    score_mode: ScoreMode = "scored"
    match: MatchMethod = "embedding"
    expected_answer: str | None = None
    expect_abstain: bool = False
    forbidden_answer: str | None = None


class SummaryCheck(BaseModel):
    """A statement the peer representation summary should entail. Always judged."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    peer: str = Field(min_length=1)
    text: str = Field(min_length=1)
    category: str = "summary"
    score_mode: ScoreMode = "scored"


class EvalFixture(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    categories: list[str] = Field(min_length=1)
    notes: str = ""
    peers: list[FixturePeer] = Field(min_length=1)
    sessions: list[FixtureSession] = Field(min_length=1)
    facts: list[ExpectedFact] = Field(default_factory=list)
    absent: list[AbsentFact] = Field(default_factory=list)
    dedup: list[DedupExpectation] = Field(default_factory=list)
    questions: list[ExpectedQuestion] = Field(default_factory=list)
    summary_checks: list[SummaryCheck] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_fixture(self) -> "EvalFixture":
        _check_categories(self.categories, f"fixture {self.id}")
        peers = _peer_keys(self)
        _check_sessions(self, peers)
        _check_ids(self)
        _check_facts(self, peers)
        _check_simple_items(self, peers)
        _check_questions(self, peers)
        if not (self.facts or self.absent or self.dedup or self.questions or self.summary_checks):
            raise ValueError(f"Fixture {self.id} has nothing to score")
        return self


def _peer_keys(fixture: EvalFixture) -> set[str]:
    keys = [peer.key for peer in fixture.peers]
    if len(keys) != len(set(keys)):
        raise ValueError(f"Fixture {fixture.id} has duplicate peer keys")
    return set(keys)


def _check_categories(categories: list[str], where: str) -> None:
    unknown = [category for category in categories if category not in CATEGORIES]
    if unknown:
        raise ValueError(f"{where} has unknown categories: {', '.join(unknown)}")


def _require_peer(peers: set[str], key: str, where: str) -> None:
    if key not in peers:
        raise ValueError(f"{where} references unknown peer {key!r}")


def _check_sessions(fixture: EvalFixture, peers: set[str]) -> None:
    names = [session.name for session in fixture.sessions]
    if len(names) != len(set(names)):
        raise ValueError(f"Fixture {fixture.id} has duplicate session names")
    for session in fixture.sessions:
        for message in session.messages:
            _require_peer(peers, message.peer, f"{fixture.id} session {session.name}")


def _check_ids(fixture: EvalFixture) -> None:
    ids = [
        *[fact.id for fact in fixture.facts],
        *[item.id for item in fixture.absent],
        *[item.id for item in fixture.dedup],
        *[item.id for item in fixture.questions],
        *[item.id for item in fixture.summary_checks],
    ]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Fixture {fixture.id} reuses an item id")


def _check_facts(fixture: EvalFixture, peers: set[str]) -> None:
    by_id = {fact.id: fact for fact in fixture.facts}
    for fact in fixture.facts:
        where = f"{fixture.id} fact {fact.id}"
        _require_peer(peers, fact.peer, where)
        _check_categories([fact.category], where)
        _check_fact_status(fact, by_id, where)


def _check_fact_status(fact: ExpectedFact, by_id: dict[str, ExpectedFact], where: str) -> None:
    if fact.category in UPDATE_CATEGORIES and fact.status is None:
        raise ValueError(f"{where} needs status 'current' or 'superseded'")
    if fact.status is not None and fact.category not in UPDATE_CATEGORIES:
        raise ValueError(f"{where} uses status outside an update or contradiction")
    if fact.status == "current" and fact.superseded_by:
        raise ValueError(f"{where} is current and cannot set superseded_by")
    if fact.status != "superseded":
        return
    if not fact.superseded_by or fact.superseded_by not in by_id:
        raise ValueError(f"{where} must set superseded_by to another fact id")
    if fact.superseded_by == fact.id:
        raise ValueError(f"{where} cannot supersede itself")


def _check_simple_items(fixture: EvalFixture, peers: set[str]) -> None:
    for item in (*fixture.absent, *fixture.dedup, *fixture.summary_checks):
        where = f"{fixture.id} item {item.id}"
        _require_peer(peers, item.peer, where)
        _check_categories([item.category], where)
    for item in fixture.dedup:
        if item.max_copies >= item.stated_times:
            raise ValueError(
                f"{fixture.id} dedup {item.id} must allow fewer copies than stated_times"
            )


def _check_questions(fixture: EvalFixture, peers: set[str]) -> None:
    for question in fixture.questions:
        where = f"{fixture.id} question {question.id}"
        _require_peer(peers, question.peer, where)
        _check_categories([question.category], where)
        if question.expect_abstain:
            if not question.forbidden_answer:
                raise ValueError(f"{where} needs forbidden_answer")
            if question.match != "embedding":
                raise ValueError(f"{where} abstention is scored by embedding similarity")
            continue
        if not question.expected_answer:
            raise ValueError(f"{where} needs expected_answer")


def load_fixtures(directory: Path | None = None) -> list[EvalFixture]:
    """Load every ``*.json`` fixture in ``directory``, in filename order."""
    root = directory or Path(__file__).resolve().parent / "fixtures"
    paths = sorted(root.glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"No eval fixtures in {root}")
    fixtures = [EvalFixture.model_validate_json(path.read_text(encoding="utf-8")) for path in paths]
    ids = [fixture.id for fixture in fixtures]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate fixture ids under {root}")
    return fixtures
