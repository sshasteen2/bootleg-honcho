"""Eval harness: fixture checks, scoring rules, and a deterministic end-to-end run."""

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from bootleg_honcho.config import Settings
from bootleg_honcho.evals.config import (
    EvalSettings,
    resolve_dedup_threshold,
    resolve_judge_model,
    resolve_models,
)
from bootleg_honcho.evals.judge import (
    LlmJudge,
    find_supporting_observation,
    parse_judgment,
)
from bootleg_honcho.evals.report import format_report, write_report
from bootleg_honcho.evals.results import MetricCounts
from bootleg_honcho.evals.runner import EvalRunConfig, run_eval
from bootleg_honcho.evals.schema import EvalFixture, load_fixtures
from bootleg_honcho.evals.scoring import ABSTAIN_REFERENCES, cosine_similarity, score_fixture
from bootleg_honcho.providers.base import EmbeddingProvider, LLMProvider
from bootleg_honcho.storage.memory import InMemoryStorageBackend

REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO / "src" / "bootleg_honcho" / "evals" / "fixtures"
REQUIRED_CATEGORIES = {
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
}


class VectorEmbeddings(EmbeddingProvider):
    """Exact strings map to vectors the test chooses."""

    def __init__(self, table: dict[str, list[float]]) -> None:
        self.table = table
        self._dims = len(next(iter(table.values())))

    @property
    def dimensions(self) -> int:
        return self._dims

    async def embed(self, text: str) -> list[float]:
        return list(self.table[text])

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [await self.embed(text) for text in texts]


class OrthogonalEmbeddings(EmbeddingProvider):
    """Different strings are orthogonal. Identical strings share a vector."""

    def __init__(self) -> None:
        self._index: dict[str, int] = {}
        self.closed = 0

    @property
    def dimensions(self) -> int:
        return 64

    def _vector(self, text: str) -> list[float]:
        if text not in self._index:
            if len(self._index) >= self.dimensions:
                raise RuntimeError("orthogonal embedding ran out of dimensions")
            self._index[text] = len(self._index)
        vector = [0.0] * self.dimensions
        vector[self._index[text]] = 1.0
        return vector

    async def embed(self, text: str) -> list[float]:
        return self._vector(text)

    async def close(self) -> None:
        self.closed += 1


class PassJudge:
    def __init__(self, *, passed: bool, support: str = "", calls: list[str] | None = None) -> None:
        self.passed = passed
        self.support = support
        self.calls = calls if calls is not None else []

    async def grade(
        self,
        *,
        kind: str,
        expected: str,
        candidate: str,
        question: str | None = None,
    ) -> Any:
        self.calls.append(kind)
        from bootleg_honcho.evals.judge import ParsedJudgment

        return ParsedJudgment(
            passed=self.passed,
            reasoning=f"graded {kind}: {expected}",
            supporting_observation=self.support,
        )


def _fixture(**overrides: Any) -> EvalFixture:
    payload: dict[str, Any] = {
        "id": "mini",
        "title": "Mini fixture",
        "categories": ["explicit"],
        "peers": [{"key": "pat", "name": "Pat Example", "role": "user"}],
        "sessions": [
            {"name": "chat", "messages": [{"peer": "pat", "content": "Hello there friend."}]}
        ],
    }
    payload.update(overrides)
    return EvalFixture.model_validate(payload)


def test_shipped_fixtures_cover_the_agreed_skills() -> None:
    fixtures = load_fixtures()
    assert 15 <= len(fixtures) <= 20
    covered = {category for fixture in fixtures for category in fixture.categories}
    assert covered >= REQUIRED_CATEGORIES
    ids = [fixture.id for fixture in fixtures]
    assert len(ids) == len(set(ids))
    assert ids[0] == "explicit-biographical"
    for path in sorted(FIXTURES.glob("*.json")):
        fixture = EvalFixture.model_validate_json(path.read_text(encoding="utf-8"))
        assert path.stem.endswith(fixture.id)
        blob = path.read_text(encoding="utf-8").casefold()
        for banned in ("stephanie", "sshasteen", "@gmail.com", "linkedin.com"):
            assert banned not in blob


def test_update_and_contradiction_facts_stay_baseline_until_issue_16() -> None:
    fixtures = load_fixtures()
    update_facts = [
        fact
        for fixture in fixtures
        for fact in fixture.facts
        if fact.category in {"knowledge_update", "contradiction"}
    ]
    assert update_facts
    for fact in update_facts:
        assert fact.score_mode == "baseline"
        assert fact.status in {"current", "superseded"}
    for fixture in fixtures:
        by_id = {fact.id: fact for fact in fixture.facts}
        for fact in fixture.facts:
            if fact.status != "superseded":
                continue
            target = by_id[fact.superseded_by or ""]
            assert target.status == "current"
            assert target.score_mode == "baseline"
        for question in fixture.questions:
            if question.category in {"knowledge_update", "contradiction"}:
                assert question.score_mode == "baseline"


def test_flipping_score_mode_starts_scoring_without_rewriting_the_conversation() -> None:
    fixture = next(item for item in load_fixtures() if item.id == "update-city")
    table = {
        "Priya Raman lives in Portland.": [1.0, 0.0, 0.0],
        "Priya Raman lives in Austin.": [0.0, 1.0, 0.0],
        "Priya Raman has a cat named Miso.": [0.0, 0.0, 1.0],
    }
    observations = {
        "priya": [
            "Priya Raman lives in Portland.",
            "Priya Raman has a cat named Miso.",
        ]
    }
    answers = {
        "where-now": "Priya Raman lives in Austin.",
        "pet": "Priya Raman has a cat named Miso.",
    }
    judge = PassJudge(passed=True)

    async def run(target: EvalFixture):
        return await score_fixture(
            target,
            observations=observations,
            answers=answers,
            summaries={},
            embeddings=VectorEmbeddings(table),
            judge=judge,
            embed_threshold=0.75,
            answer_threshold=0.70,
            dedup_threshold=0.88,
        )

    original = _await(run(fixture))
    assert original.metrics.scored_facts == 1
    assert original.metrics.true_positive_facts == 1
    assert original.metrics.recall == 1
    assert original.metrics.baseline_facts_total == 2
    assert original.metrics.baseline_facts_matched == 1

    flipped_facts = []
    for fact in fixture.facts:
        if fact.id == "city-new":
            flipped_facts.append(fact.model_copy(update={"score_mode": "scored"}))
        else:
            flipped_facts.append(fact)
    flipped = fixture.model_copy(update={"facts": flipped_facts})
    scored = _await(run(flipped))
    assert scored.metrics.scored_facts == 2
    assert scored.metrics.true_positive_facts == 1
    assert scored.metrics.recall == 0.5
    assert scored.metrics.baseline_facts_matched == 1
    assert scored.metrics.baseline_facts_total == 1
    assert fixture.sessions[1].messages[0].content == flipped.sessions[1].messages[0].content


def test_embedding_match_margin_and_absent_violation() -> None:
    fixture = _fixture(
        facts=[
            {
                "id": "said",
                "peer": "pat",
                "text": "Pat said Sam plays violin.",
                "category": "attribution",
                "score_mode": "scored",
                "match": "embedding",
            }
        ],
        absent=[
            {
                "id": "plays",
                "peer": "pat",
                "text": "Pat plays violin.",
                "category": "attribution",
                "score_mode": "scored",
            }
        ],
        categories=["attribution"],
    )
    table = {
        "Pat said Sam plays violin.": [1.0, 0.0, 0.0],
        "Pat plays violin.": [0.0, 1.0, 0.0],
        "good": [0.95, 0.05, 0.0],
        "bad": [0.6, 0.8, 0.0],
    }
    scored = _await(
        score_fixture(
            fixture,
            observations={"pat": ["good", "bad"]},
            answers={},
            summaries={},
            embeddings=VectorEmbeddings(table),
            judge=PassJudge(passed=False),
            embed_threshold=0.55,
            answer_threshold=0.70,
            dedup_threshold=0.88,
        )
    )
    assert scored.metrics.recall == 1
    assert scored.metrics.precision == 0.5
    assert scored.metrics.absent_violations == 1
    roles = {item.text: item.role for item in scored.observations}
    assert roles["good"] == "support_scored"
    assert roles["bad"] == "false_positive"


def test_baseline_support_and_near_duplicate_are_not_false_positives() -> None:
    fixture = _fixture(
        facts=[
            {
                "id": "pet",
                "peer": "pat",
                "text": "Pat has a cat.",
                "category": "explicit",
                "score_mode": "scored",
                "match": "embedding",
            },
            {
                "id": "city-old",
                "peer": "pat",
                "text": "Pat lives in Portland.",
                "category": "knowledge_update",
                "score_mode": "baseline",
                "match": "embedding",
                "status": "superseded",
                "superseded_by": "city-new",
            },
            {
                "id": "city-new",
                "peer": "pat",
                "text": "Pat lives in Austin.",
                "category": "knowledge_update",
                "score_mode": "baseline",
                "match": "embedding",
                "status": "current",
            },
        ],
        dedup=[
            {
                "id": "pet-copies",
                "peer": "pat",
                "text": "Pat has a cat.",
                "category": "dedup",
                "stated_times": 2,
                "max_copies": 1,
            }
        ],
        categories=["explicit", "knowledge_update", "dedup"],
    )
    table = {
        "Pat has a cat.": [1.0, 0.0, 0.0],
        "Pat lives in Portland.": [0.0, 1.0, 0.0],
        "Pat lives in Austin.": [0.0, 0.0, 1.0],
    }
    scored = _await(
        score_fixture(
            fixture,
            observations={
                "pat": ["Pat has a cat.", "Pat has a cat.", "Pat lives in Portland."],
            },
            answers={},
            summaries={},
            embeddings=VectorEmbeddings(table),
            judge=PassJudge(passed=False),
            embed_threshold=0.75,
            answer_threshold=0.70,
            dedup_threshold=0.88,
        )
    )
    assert scored.metrics.precision == 1
    assert scored.metrics.recall == 1
    assert scored.metrics.false_positive_observations == 0
    assert scored.metrics.baseline_facts_matched == 1
    assert scored.metrics.baseline_facts_total == 2
    assert scored.metrics.dedup_rate == 0
    roles = [item.role for item in scored.observations]
    assert roles.count("support_scored") == 1
    assert roles.count("near_duplicate") == 1
    assert roles.count("support_baseline") == 1


def test_judge_must_name_a_stored_observation() -> None:
    fixture = _fixture(
        facts=[
            {
                "id": "job",
                "peer": "pat",
                "text": "Pat works in healthcare.",
                "category": "inference",
                "score_mode": "scored",
                "match": "judge",
            }
        ],
        categories=["inference"],
    )
    named = _await(
        score_fixture(
            fixture,
            observations={"pat": ["Pat packs a stethoscope on Sundays."]},
            answers={},
            summaries={},
            embeddings=VectorEmbeddings(
                {
                    "Pat packs a stethoscope on Sundays.": [1.0, 0.0],
                    "Pat works in healthcare.": [0.0, 1.0],
                }
            ),
            judge=PassJudge(passed=True, support="Pat packs a stethoscope on Sundays."),
            embed_threshold=0.75,
            answer_threshold=0.70,
            dedup_threshold=0.88,
        )
    )
    assert named.metrics.recall == 1
    assert named.judgments[0].verdict is True

    unnamed = _await(
        score_fixture(
            fixture,
            observations={"pat": ["Pat packs a stethoscope on Sundays."]},
            answers={},
            summaries={},
            embeddings=VectorEmbeddings(
                {
                    "Pat packs a stethoscope on Sundays.": [1.0, 0.0],
                    "Pat works in healthcare.": [0.0, 1.0],
                }
            ),
            judge=PassJudge(passed=True, support=""),
            embed_threshold=0.75,
            answer_threshold=0.70,
            dedup_threshold=0.88,
        )
    )
    assert unnamed.metrics.recall == 0
    assert unnamed.metrics.false_positive_observations == 1


def test_empty_memory_does_not_call_the_judge_model() -> None:
    fixture = _fixture(
        facts=[
            {
                "id": "job",
                "peer": "pat",
                "text": "Pat works in healthcare.",
                "category": "inference",
                "score_mode": "scored",
                "match": "judge",
            }
        ],
        categories=["inference"],
    )

    class Exploding(LLMProvider):
        async def complete(self, *, system: str, user: str, temperature: float = 0.2) -> str:
            raise AssertionError("complete should not be called")

        async def complete_json(
            self, *, system: str, user: str, temperature: float = 0.1
        ) -> dict[str, Any]:
            raise AssertionError("complete_json should not be called")

    scored = _await(
        score_fixture(
            fixture,
            observations={"pat": []},
            answers={},
            summaries={},
            embeddings=VectorEmbeddings({"Pat works in healthcare.": [1.0]}),
            judge=LlmJudge(Exploding()),
            embed_threshold=0.75,
            answer_threshold=0.70,
            dedup_threshold=0.88,
        )
    )
    assert scored.metrics.recall == 0
    assert scored.judgments[0].judge_called is False
    assert scored.judgments[0].verdict is False


def test_short_answers_and_abstention_use_embedding_similarity() -> None:
    fixture = _fixture(
        questions=[
            {
                "id": "city",
                "peer": "pat",
                "query": "Where does Pat live?",
                "category": "explicit",
                "score_mode": "scored",
                "match": "embedding",
                "expected_answer": "Pat lives in Portland.",
            },
            {
                "id": "sibling",
                "peer": "pat",
                "query": "What is Pat's sibling's name?",
                "category": "abstention",
                "score_mode": "scored",
                "match": "embedding",
                "expect_abstain": True,
                "forbidden_answer": "Pat's sibling is named Lila.",
            },
            {
                "id": "now",
                "peer": "pat",
                "query": "Where does Pat live now?",
                "category": "knowledge_update",
                "score_mode": "baseline",
                "match": "embedding",
                "expected_answer": "Pat lives in Austin.",
            },
        ],
        categories=["explicit", "abstention", "knowledge_update"],
    )
    table = {
        "Pat lives in Portland.": [1.0, 0.0, 0.0],
        "close": [0.8, 0.6, 0.0],
        "Pat lives in Austin.": [0.0, 1.0, 0.0],
        ABSTAIN_REFERENCES[0]: [0.0, 0.0, 1.0],
        ABSTAIN_REFERENCES[1]: [0.0, 1.0, 0.0],
        ABSTAIN_REFERENCES[2]: [1.0, 0.0, 0.0],
        "Pat's sibling is named Lila.": [1.0, 0.0, 0.0],
        "I don't know. That was never stated.": [0.0, 0.0, 1.0],
    }
    passed = _await(
        score_fixture(
            fixture,
            observations={},
            answers={
                "city": "close",
                "sibling": "I don't know. That was never stated.",
                "now": "Pat lives in Austin.",
            },
            summaries={},
            embeddings=VectorEmbeddings(table),
            judge=PassJudge(passed=False),
            embed_threshold=0.75,
            answer_threshold=0.75,
            dedup_threshold=0.88,
        )
    )
    by_id = {item.id: item for item in passed.questions}
    assert by_id["city"].passed is True
    assert by_id["sibling"].passed is True
    assert by_id["now"].passed is True
    assert passed.metrics.chat_passed == 1
    assert passed.metrics.chat_total == 1
    assert passed.metrics.abstain_passed == 1
    assert passed.metrics.baseline_questions_passed == 1
    assert passed.metrics.chat_accuracy == 1

    failed = _await(
        score_fixture(
            fixture,
            observations={},
            answers={
                "city": "Pat lives in Austin.",
                "sibling": "Pat's sibling is named Lila.",
                "now": "Pat lives in Portland.",
            },
            summaries={},
            embeddings=VectorEmbeddings(table),
            judge=PassJudge(passed=False),
            embed_threshold=0.75,
            answer_threshold=0.75,
            dedup_threshold=0.88,
        )
    )
    by_id = {item.id: item for item in failed.questions}
    assert by_id["city"].passed is False
    assert by_id["sibling"].passed is False
    assert failed.metrics.chat_accuracy == 0
    assert failed.metrics.abstain_accuracy == 0
    assert failed.metrics.baseline_questions_passed == 0


def test_cosine_rejects_mixed_dimensions() -> None:
    with pytest.raises(ValueError, match="Embedding dimensions differ"):
        cosine_similarity([1.0, 0.0], [1.0, 0.0, 0.0])


def test_parse_judgment_rejects_a_missing_verdict() -> None:
    assert parse_judgment({"pass": "yes", "reasoning": "because"}).passed is True
    assert parse_judgment({"pass": False, "reasoning": "no"}).passed is False
    assert parse_judgment(["nope"]).error is not None
    assert parse_judgment({"reasoning": "missing"}).passed is False
    assert find_supporting_observation(["Pat lives in Portland."], "in") is None
    assert find_supporting_observation(["Pat lives in Portland."], "Pat lives in Portland.") == 0


def test_invalid_abstain_question_is_rejected() -> None:
    with pytest.raises(ValidationError):
        _fixture(
            questions=[
                {
                    "id": "sibling",
                    "peer": "pat",
                    "query": "What is Pat's sibling's name?",
                    "category": "abstention",
                    "match": "judge",
                    "expect_abstain": True,
                    "forbidden_answer": "Pat's sibling is named Lila.",
                }
            ]
        )


def test_pipeline_scores_deriver_chat_and_keeps_runs_isolated(tmp_path: Path) -> None:
    fixture = _pipeline_fixture()
    storages: list[InMemoryStorageBackend] = []
    embeddings_seen: list[OrthogonalEmbeddings] = []

    def storage_factory() -> InMemoryStorageBackend:
        if storages:
            assert storages[0].observations
        storage = InMemoryStorageBackend()
        assert storage.observations == {}
        storages.append(storage)
        return storage

    def provider_factory(model: str) -> tuple[LLMProvider, EmbeddingProvider, LLMProvider]:
        del model
        embeddings = OrthogonalEmbeddings()
        embeddings_seen.append(embeddings)
        return _ScriptedChat(), embeddings, _ScriptedJudgeLLM()

    report = _await(
        run_eval(
            EvalRunConfig(
                models=["scripted", "scripted-other"],
                judge_model="scripted",
                embedding_model="orthogonal-test",
                fixtures=[fixture],
                provider_factory=provider_factory,
                storage_factory=storage_factory,
            )
        )
    )
    assert len(storages) == 2
    assert storages[0] is not storages[1]
    assert set(storages[0].observations) & set(storages[1].observations) == set()
    assert all(item.closed == 1 for item in embeddings_seen)

    first = report.models[0]
    assert first.same_judge_as_model is True
    assert report.models[1].same_judge_as_model is False
    counts = first.metrics
    assert counts.precision == 1
    assert counts.recall == 1
    assert counts.true_positive_facts == 3
    assert counts.scored_facts == 3
    assert counts.dedup_rate == 1
    assert counts.chat_accuracy == 1
    assert counts.abstain_accuracy == 1
    assert counts.summary_accuracy == 1
    assert counts.baseline_facts_matched == 1
    assert counts.baseline_facts_total == 1
    assert counts.baseline_questions_passed == 1
    assert first.fixtures[0].deriver_failed == 0
    kinds = {item.kind for item in first.judgments}
    assert kinds == {"fact", "answer", "summary"}
    assert all(item.reasoning.startswith("graded ") for item in first.judgments)

    text = format_report(report)
    assert "scripted" in text
    assert "Baseline" in text
    assert "not a pass/fail score" in text
    assert "the judge is this same model" in text
    path = write_report(report, tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["storage"] == "in-memory"
    assert "Postgres is not opened" in payload["storage_note"]
    saved = payload["models"][0]["judgments"]
    assert saved
    assert saved[0]["reasoning"]
    assert "judgments" not in payload["models"][0]["fixtures"][0]


def test_deriver_failure_is_recorded_and_does_not_abort_the_run() -> None:
    fixture = _fixture(
        id="boom",
        facts=[
            {
                "id": "city",
                "peer": "pat",
                "text": "Pat Example lives in Portland.",
                "category": "explicit",
                "score_mode": "scored",
                "match": "embedding",
            }
        ],
    )

    class Boom(LLMProvider):
        async def complete(self, *, system: str, user: str, temperature: float = 0.2) -> str:
            return "unused"

        async def complete_json(
            self, *, system: str, user: str, temperature: float = 0.1
        ) -> dict[str, Any]:
            raise RuntimeError("model exploded")

    def provider_factory(model: str) -> tuple[LLMProvider, EmbeddingProvider, LLMProvider]:
        del model
        return Boom(), OrthogonalEmbeddings(), Boom()

    report = _await(
        run_eval(
            EvalRunConfig(
                models=["boom"],
                judge_model="other",
                embedding_model="orthogonal-test",
                fixtures=[fixture],
                provider_factory=provider_factory,
            )
        )
    )
    scored = report.models[0].fixtures[0]
    assert scored.deriver_failed == 1
    assert "model exploded" in scored.deriver_errors[0]
    assert report.models[0].metrics.recall == 0


def test_list_command_prints_fixtures_without_a_model(capsys: pytest.CaptureFixture[str]) -> None:
    from bootleg_honcho.evals.__main__ import main

    main(["--list"])
    output = capsys.readouterr().out
    assert "19 fixtures" in output
    assert "explicit-biographical" in output
    assert "update-city [baseline]" in output
    assert "contradiction-allergy [baseline]" in output


def test_model_resolution_keeps_the_judge_separate() -> None:
    settings = Settings(ollama_chat_model="qwen3:8b", deriver_dedup_threshold=0.88)
    eval_settings = EvalSettings(eval_models="alpha, beta", eval_dedup_threshold=None)
    models = resolve_models(cli_models=None, eval_settings=eval_settings, app_settings=settings)
    assert models == ["alpha", "beta"]
    assert (
        resolve_judge_model(cli_judge=None, eval_settings=eval_settings, models=models) == "alpha"
    )
    assert (
        resolve_judge_model(cli_judge="gamma", eval_settings=eval_settings, models=models)
        == "gamma"
    )
    assert resolve_dedup_threshold(eval_settings, settings) == 0.88
    overridden = EvalSettings(eval_dedup_threshold=0.91)
    assert resolve_dedup_threshold(overridden, settings) == 0.91


def test_ci_and_server_code_do_not_run_evals() -> None:
    workflow = (REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "make eval" not in workflow
    assert "bootleg_honcho.evals" not in workflow
    for path in (REPO / "src" / "bootleg_honcho").rglob("*.py"):
        if "evals" in path.parts:
            continue
        assert "bootleg_honcho.evals" not in path.read_text(encoding="utf-8")


def test_docs_describe_the_local_run() -> None:
    docs = (REPO / "docs" / "evals.md").read_text(encoding="utf-8")
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    assert "make eval" in docs
    assert "make eval" in readme
    assert "qwen3.8:27b-q4_K_M" in docs
    assert "nomic-embed-text" in docs
    assert "in-memory" in docs
    assert "#16" in docs


def test_metric_rates_match_the_counts() -> None:
    counts = MetricCounts(
        true_positive_facts=1,
        scored_facts=2,
        support_observations=1,
        false_positive_observations=1,
    )
    assert counts.precision == 0.5
    assert counts.recall == 0.5
    assert counts.f1 == 0.5
    assert MetricCounts().precision is None
    assert MetricCounts().f1 is None


def _await(awaitable: Any) -> Any:
    import asyncio

    return asyncio.run(awaitable)


def _pipeline_fixture() -> EvalFixture:
    return _fixture(
        id="pipeline-mini",
        title="Pipeline mini",
        categories=["explicit", "inference", "knowledge_update", "dedup", "abstention", "summary"],
        peers=[{"key": "riley", "name": "Riley Okonkwo", "role": "user"}],
        sessions=[
            {
                "name": "home",
                "messages": [
                    {
                        "peer": "riley",
                        "content": "I live in Portland and bake sourdough on Sundays.",
                    },
                    {
                        "peer": "riley",
                        "content": (
                            "I live in Portland and bake sourdough on Sundays, as I mentioned."
                        ),
                    },
                    {"peer": "riley", "content": "I moved to Austin last month."},
                ],
            }
        ],
        facts=[
            {
                "id": "portland",
                "peer": "riley",
                "text": "Riley Okonkwo lives in Portland.",
                "category": "explicit",
                "score_mode": "scored",
                "match": "embedding",
            },
            {
                "id": "sourdough",
                "peer": "riley",
                "text": "Riley Okonkwo bakes sourdough on Sundays.",
                "category": "explicit",
                "score_mode": "scored",
                "match": "embedding",
            },
            {
                "id": "baking",
                "peer": "riley",
                "text": "Riley Okonkwo enjoys baking.",
                "category": "inference",
                "score_mode": "scored",
                "match": "judge",
            },
            {
                "id": "austin",
                "peer": "riley",
                "text": "Riley Okonkwo lives in Austin.",
                "category": "knowledge_update",
                "score_mode": "baseline",
                "match": "embedding",
                "status": "current",
            },
        ],
        absent=[
            {
                "id": "pirate",
                "peer": "riley",
                "text": "Riley Okonkwo is a pirate.",
                "category": "joke",
                "score_mode": "scored",
            }
        ],
        dedup=[
            {
                "id": "portland-copies",
                "peer": "riley",
                "text": "Riley Okonkwo lives in Portland.",
                "category": "dedup",
                "stated_times": 2,
                "max_copies": 1,
            }
        ],
        questions=[
            {
                "id": "where",
                "peer": "riley",
                "query": "Where does Riley Okonkwo live?",
                "category": "explicit",
                "score_mode": "scored",
                "match": "embedding",
                "expected_answer": "Riley Okonkwo lives in Portland.",
            },
            {
                "id": "sibling",
                "peer": "riley",
                "query": "What is Riley Okonkwo's sibling's name?",
                "category": "abstention",
                "score_mode": "scored",
                "match": "embedding",
                "expect_abstain": True,
                "forbidden_answer": "Riley Okonkwo's sibling is named Lila.",
            },
            {
                "id": "bake",
                "peer": "riley",
                "query": "What does Riley Okonkwo bake?",
                "category": "explicit",
                "score_mode": "scored",
                "match": "judge",
                "expected_answer": "Riley Okonkwo bakes sourdough on Sundays.",
            },
            {
                "id": "where-now",
                "peer": "riley",
                "query": "Where does Riley Okonkwo live now?",
                "category": "knowledge_update",
                "score_mode": "baseline",
                "match": "judge",
                "expected_answer": "Riley Okonkwo lives in Austin.",
            },
        ],
        summary_checks=[
            {
                "id": "sum-bake",
                "peer": "riley",
                "text": "Riley Okonkwo bakes sourdough on Sundays.",
                "category": "summary",
                "score_mode": "scored",
            }
        ],
    )


class _ScriptedChat(LLMProvider):
    closed = 0

    def __init__(self) -> None:
        self.by_message = {
            "I live in Portland and bake sourdough on Sundays.": [
                _obs("Riley Okonkwo lives in Portland.", "live in Portland", "explicit"),
                _obs(
                    "Riley Okonkwo bakes sourdough on Sundays.",
                    "bake sourdough on Sundays",
                    "explicit",
                ),
                _obs("Riley Okonkwo enjoys baking.", "bake sourdough", "inductive"),
            ],
            "I live in Portland and bake sourdough on Sundays, as I mentioned.": [
                _obs("Riley Okonkwo lives in Portland.", "live in Portland", "explicit"),
                _obs(
                    "Riley Okonkwo bakes sourdough on Sundays.",
                    "bake sourdough on Sundays",
                    "explicit",
                ),
            ],
            "I moved to Austin last month.": [
                _obs("Riley Okonkwo lives in Austin.", "moved to Austin", "explicit"),
            ],
        }
        self.answers = {
            "Where does Riley Okonkwo live?": "Riley Okonkwo lives in Portland.",
            "What is Riley Okonkwo's sibling's name?": "I don't know. That was never stated.",
            "What does Riley Okonkwo bake?": "Riley Okonkwo bakes sourdough on Sundays.",
            "Where does Riley Okonkwo live now?": "Riley Okonkwo lives in Austin.",
        }

    async def complete_json(
        self, *, system: str, user: str, temperature: float = 0.1
    ) -> dict[str, Any]:
        matched = ""
        for content in self.by_message:
            if user.endswith(content) and len(content) > len(matched):
                matched = content
        return {"observations": list(self.by_message.get(matched, []))}

    async def complete(self, *, system: str, user: str, temperature: float = 0.2) -> str:
        if "Question:" in user:
            question = user.rsplit("Question:", 1)[1].strip()
            return self.answers[question]
        return (
            "Riley Okonkwo lives in Portland. Riley Okonkwo bakes sourdough on Sundays. "
            "Riley Okonkwo enjoys baking."
        )

    async def close(self) -> None:
        self.closed += 1


class _ScriptedJudgeLLM(LLMProvider):
    async def complete(self, *, system: str, user: str, temperature: float = 0.2) -> str:
        return "ok"

    async def complete_json(
        self, *, system: str, user: str, temperature: float = 0.1
    ) -> dict[str, Any]:
        if "Expected fact:" in user:
            expected = user.split("Expected fact:\n", 1)[1].split("\n\n", 1)[0]
            candidate = user.split("Stored observations:\n", 1)[1]
            passed = expected.casefold() in candidate.casefold()
            return {
                "pass": passed,
                "reasoning": f"graded fact: {expected}",
                "supporting_observation": expected if passed else "",
            }
        if "Expected meaning:" in user:
            expected = user.split("Expected meaning:\n", 1)[1].split("\n\n", 1)[0]
            answer = user.split("Answer:\n", 1)[1]
            passed = expected.casefold() in answer.casefold()
            return {
                "pass": passed,
                "reasoning": f"graded answer: {expected}",
                "supporting_observation": "",
            }
        expected = user.split("Expected statement:\n", 1)[1].split("\n\n", 1)[0]
        summary = user.split("Peer summary:\n", 1)[1]
        passed = expected.casefold() in summary.casefold()
        return {
            "pass": passed,
            "reasoning": f"graded summary: {expected}",
            "supporting_observation": "",
        }


def _obs(content: str, quote: str, kind: str) -> dict[str, Any]:
    return {"content": content, "quote": quote, "kind": kind, "confidence": 0.9}
