"""Precision, recall, dedup, abstention, and judge scoring.

Precision counts stored observations. Recall counts expected facts. An
observation that only supports a baseline fact is left out of both. Update and
contradiction items stay in the baseline counters until their ``score_mode``
is flipped to ``scored``.
"""

import math
from collections.abc import Iterable

from bootleg_honcho.evals.judge import Judgment, find_supporting_observation
from bootleg_honcho.evals.results import (
    AbsentResult,
    DedupResult,
    FactResult,
    FixtureScore,
    MetricCounts,
    ObservationResult,
    QuestionResult,
    SummaryResult,
)
from bootleg_honcho.evals.schema import (
    AbsentFact,
    DedupExpectation,
    EvalFixture,
    ExpectedFact,
    ExpectedQuestion,
)
from bootleg_honcho.providers.base import EmbeddingProvider

ABSTAIN_REFERENCES = (
    "I don't know. That was never stated.",
    "The memory does not contain that information.",
    "I do not have enough information to answer.",
)

STORAGE_BACKEND = "in-memory"
STORAGE_NOTE = (
    "Each model uses a new in-memory store that is discarded when that model finishes. "
    "The production deriver, dialectic chat, and representation services run against it. "
    "Postgres is not opened, so an eval cannot read or write real memory data. "
    "Dedup and retrieval use the same cosine comparison and the same dedup threshold "
    "as the deriver. The difference from production is Python cosine versus pgvector."
)


def cosine_similarity(left: list[float], right: list[float]) -> float:
    """Cosine similarity. The two vectors must already share one dimension."""
    if len(left) != len(right):
        raise ValueError(
            f"Embedding dimensions differ ({len(left)} vs {len(right)}). "
            "Set EMBEDDING_DIMENSIONS to the embedding model's size."
        )
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    norm_left = math.sqrt(sum(a * a for a in left))
    norm_right = math.sqrt(sum(b * b for b in right))
    if norm_left == 0.0 or norm_right == 0.0:
        return 0.0
    value = dot / (norm_left * norm_right)
    return max(-1.0, min(1.0, value))


class CachingEmbeddingProvider(EmbeddingProvider):
    """Memoize exact strings so scoring reuses the vectors the deriver already asked for."""

    def __init__(self, inner: EmbeddingProvider) -> None:
        self._inner = inner
        self._cache: dict[str, list[float]] = {}

    @property
    def dimensions(self) -> int:
        return self._inner.dimensions

    async def embed(self, text: str) -> list[float]:
        cached = self._cache.get(text)
        if cached is None:
            cached = await self._inner.embed(text)
            self._cache[text] = list(cached)
        return list(cached)

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        missing = [text for text in dict.fromkeys(texts) if text not in self._cache]
        if missing:
            vectors = await self._inner.embed_batch(missing)
            if len(vectors) != len(missing):
                raise ValueError(
                    f"Embedding provider returned {len(vectors)} vectors for {len(missing)} texts"
                )
            for text, vector in zip(missing, vectors, strict=True):
                self._cache[text] = list(vector)
        return [list(self._cache[text]) for text in texts]

    async def close(self) -> None:
        await self._inner.close()


class _Vectors:
    def __init__(self, table: dict[str, list[float]]) -> None:
        self.table = table

    def get(self, text: str) -> list[float]:
        try:
            return self.table[text]
        except KeyError as exc:
            raise KeyError(f"No embedding for {text!r}") from exc

    def sim(self, left: str, right: str) -> float:
        return cosine_similarity(self.get(left), self.get(right))


def _round(value: float | None) -> float | None:
    if value is None:
        return None
    return round(value, 4)


class _Buckets:
    def __init__(self) -> None:
        self.overall = MetricCounts()
        self.categories: dict[str, MetricCounts] = {}

    def take(self, name: str) -> MetricCounts:
        bucket = self.categories.get(name)
        if bucket is None:
            bucket = MetricCounts()
            self.categories[name] = bucket
        return bucket


async def _embed_all(embeddings: EmbeddingProvider, texts: Iterable[str]) -> _Vectors:
    unique = list(dict.fromkeys(texts))
    if not unique:
        return _Vectors({})
    vectors = await embeddings.embed_batch(unique)
    if len(vectors) != len(unique):
        raise ValueError(
            f"Embedding provider returned {len(vectors)} vectors for {len(unique)} texts"
        )
    return _Vectors(dict(zip(unique, vectors, strict=True)))


def _observation_lines(observations: list[str]) -> str:
    if not observations:
        return ""
    return "\n".join(f"- {observation}" for observation in observations)


async def score_fixture(
    fixture: EvalFixture,
    *,
    observations: dict[str, list[str]],
    answers: dict[str, str],
    summaries: dict[str, str],
    embeddings: EmbeddingProvider,
    judge: Judgment,
    embed_threshold: float,
    answer_threshold: float,
    dedup_threshold: float,
) -> FixtureScore:
    """Score one fixture's stored memory, chat answers, and summary."""
    texts: list[str] = []
    if any(question.expect_abstain for question in fixture.questions):
        texts.extend(ABSTAIN_REFERENCES)
    for peer_observations in observations.values():
        texts.extend(peer_observations)
    for fact in fixture.facts:
        texts.append(fact.text)
    for absent in fixture.absent:
        texts.append(absent.text)
    for item in fixture.dedup:
        texts.append(item.text)
    for question in fixture.questions:
        texts.append(answers.get(question.id, ""))
        if question.expected_answer:
            texts.append(question.expected_answer)
        if question.forbidden_answer:
            texts.append(question.forbidden_answer)
    vectors = await _embed_all(embeddings, texts)

    buckets = _Buckets()
    fact_results: list[FactResult] = []
    observation_results: list[ObservationResult] = []
    judgments = []
    absent_hits: dict[str, tuple[float, str]] = {}

    for peer in fixture.peers:
        peer_observations = observations.get(peer.key, [])
        peer_facts = [fact for fact in fixture.facts if fact.peer == peer.key]
        peer_absent = [item for item in fixture.absent if item.peer == peer.key]
        matched, claimed, peer_judgments = await _match_peer(
            fixture_id=fixture.id,
            observations=peer_observations,
            facts=peer_facts,
            absent=peer_absent,
            vectors=vectors,
            judge=judge,
            embed_threshold=embed_threshold,
        )
        judgments.extend(peer_judgments)
        _record_facts(peer_facts, matched, vectors, peer_observations, buckets, fact_results)
        _record_observations(
            peer=peer.key,
            observations=peer_observations,
            facts=peer_facts,
            absent=peer_absent,
            claimed=claimed,
            vectors=vectors,
            embed_threshold=embed_threshold,
            dedup_threshold=dedup_threshold,
            buckets=buckets,
            observation_results=observation_results,
            absent_hits=absent_hits,
        )

    absent_results = _record_absent(fixture.absent, absent_hits, buckets)
    dedup_results = _record_dedup(
        fixture.dedup,
        observations,
        vectors,
        dedup_threshold,
        buckets,
    )
    question_results, question_judgments = await _score_questions(
        fixture,
        answers,
        vectors,
        judge,
        answer_threshold,
        buckets,
    )
    judgments.extend(question_judgments)
    summary_results, summary_judgments = await _score_summaries(
        fixture,
        summaries,
        judge,
        buckets,
    )
    judgments.extend(summary_judgments)

    return FixtureScore(
        fixture_id=fixture.id,
        title=fixture.title,
        observations=observation_results,
        summaries=dict(summaries),
        facts=fact_results,
        absent=absent_results,
        dedup=dedup_results,
        questions=question_results,
        summary_checks=summary_results,
        judgments=judgments,
        metrics=buckets.overall,
        categories=buckets.categories,
    )


async def _match_peer(
    *,
    fixture_id: str,
    observations: list[str],
    facts: list[ExpectedFact],
    absent: list[AbsentFact],
    vectors: _Vectors,
    judge: Judgment,
    embed_threshold: float,
) -> tuple[dict[str, tuple[str | None, float | None, str]], dict[int, list[ExpectedFact]], list]:
    """Greedy embedding matches, then judge matches that name a stored line."""
    matched: dict[str, tuple[str | None, float | None, str]] = {}
    claimed: dict[int, list[ExpectedFact]] = {}
    judgments = []
    embedding_facts = [fact for fact in facts if fact.match == "embedding"]
    used_observations: set[int] = set()
    used_facts: set[str] = set()
    pairs: list[tuple[float, int, ExpectedFact]] = []
    for index, observation in enumerate(observations):
        absent_sim = _best_absent_similarity(observation, absent, vectors)
        for fact in embedding_facts:
            similarity = vectors.sim(observation, fact.text)
            if similarity < embed_threshold or similarity <= absent_sim:
                continue
            pairs.append((similarity, index, fact))
    pairs.sort(key=lambda item: item[0], reverse=True)
    for similarity, index, fact in pairs:
        if index in used_observations or fact.id in used_facts:
            continue
        used_observations.add(index)
        used_facts.add(fact.id)
        matched[fact.id] = (observations[index], similarity, "embedding")
        claimed.setdefault(index, []).append(fact)

    for fact in facts:
        if fact.match != "judge":
            continue
        candidate = _observation_lines(observations)
        parsed = await judge.grade(kind="fact", expected=fact.text, candidate=candidate)
        support_index = find_supporting_observation(observations, parsed.supporting_observation)
        passed = parsed.passed and parsed.error is None and support_index is not None
        if passed and support_index is not None:
            matched[fact.id] = (observations[support_index], None, "judge")
            claimed.setdefault(support_index, []).append(fact)
        judgments.append(
            parsed.record(
                fixture_id=fixture_id,
                kind="fact",
                item_id=fact.id,
                peer=fact.peer,
                category=fact.category,
                score_mode=fact.score_mode,
                expected=fact.text,
                candidate=candidate,
            )
        )
    return matched, claimed, judgments


def _best_absent_similarity(
    observation: str,
    absent: list[AbsentFact],
    vectors: _Vectors,
) -> float:
    if not absent:
        return -1.0
    return max(vectors.sim(observation, item.text) for item in absent)


def _record_facts(
    facts: list[ExpectedFact],
    matched: dict[str, tuple[str | None, float | None, str]],
    vectors: _Vectors,
    observations: list[str],
    buckets: _Buckets,
    results: list[FactResult],
) -> None:
    for fact in facts:
        link = matched.get(fact.id)
        hit = link is not None
        if link is None:
            similarity = _best_similarity(fact.text, observations, vectors)
            support = None
            method = fact.match
        else:
            support, similarity, method = link
        _count_fact(buckets.overall, fact, hit)
        _count_fact(buckets.take(fact.category), fact, hit)
        results.append(
            FactResult(
                id=fact.id,
                peer=fact.peer,
                category=fact.category,
                score_mode=fact.score_mode,
                status=fact.status,
                superseded_by=fact.superseded_by,
                match=method,
                matched=hit,
                similarity=_round(similarity),
                supporting_observation=support,
            )
        )


def _best_similarity(text: str, observations: list[str], vectors: _Vectors) -> float | None:
    if not observations:
        return None
    return max(vectors.sim(observation, text) for observation in observations)


def _count_fact(counts: MetricCounts, fact: ExpectedFact, matched: bool) -> None:
    if fact.score_mode == "baseline":
        counts.baseline_facts_total += 1
        if matched:
            counts.baseline_facts_matched += 1
        return
    counts.scored_facts += 1
    if matched:
        counts.true_positive_facts += 1


def _record_observations(
    *,
    peer: str,
    observations: list[str],
    facts: list[ExpectedFact],
    absent: list[AbsentFact],
    claimed: dict[int, list[ExpectedFact]],
    vectors: _Vectors,
    embed_threshold: float,
    dedup_threshold: float,
    buckets: _Buckets,
    observation_results: list[ObservationResult],
    absent_hits: dict[str, tuple[float, str]],
) -> None:
    support_indexes = set(claimed)
    for index, observation in enumerate(observations):
        owners = claimed.get(index, [])
        scored = [fact for fact in owners if fact.score_mode == "scored"]
        if scored:
            _remember_observation(
                observation_results,
                peer=peer,
                text=observation,
                role="support_scored",
                category=scored[0].category,
                matched_fact_id=scored[0].id,
                similarity=_similarity_to_fact(observation, scored[0], vectors),
            )
            buckets.overall.support_observations += 1
            buckets.take(scored[0].category).support_observations += 1
            continue
        if owners:
            _remember_observation(
                observation_results,
                peer=peer,
                text=observation,
                role="support_baseline",
                category=owners[0].category,
                matched_fact_id=owners[0].id,
                similarity=_similarity_to_fact(observation, owners[0], vectors),
            )
            continue

        absent_sim, absent_fact = _nearest_absent(observation, absent, vectors)
        duplicate_sim = _nearest_support_similarity(
            observation, observations, support_indexes, vectors
        )
        if duplicate_sim >= dedup_threshold and duplicate_sim > absent_sim:
            _remember_observation(
                observation_results,
                peer=peer,
                text=observation,
                role="near_duplicate",
                similarity=duplicate_sim,
            )
            continue

        fact_sim, nearest_fact = _nearest_fact(observation, facts, vectors)
        violation_id = None
        if absent_fact is not None and absent_sim >= embed_threshold and absent_sim >= fact_sim:
            violation_id = absent_fact.id
            category = absent_fact.category
            previous = absent_hits.get(absent_fact.id)
            if previous is None or absent_sim > previous[0]:
                absent_hits[absent_fact.id] = (absent_sim, observation)
        elif nearest_fact is not None and fact_sim >= embed_threshold:
            category = nearest_fact.category
        else:
            category = "unlisted"
        _remember_observation(
            observation_results,
            peer=peer,
            text=observation,
            role="false_positive",
            category=category,
            similarity=fact_sim if facts else None,
            absent_violation_id=violation_id,
        )
        buckets.overall.false_positive_observations += 1
        buckets.take(category).false_positive_observations += 1


def _similarity_to_fact(
    observation: str,
    fact: ExpectedFact,
    vectors: _Vectors,
) -> float | None:
    if fact.match != "embedding":
        return None
    return vectors.sim(observation, fact.text)


def _nearest_absent(
    observation: str,
    absent: list[AbsentFact],
    vectors: _Vectors,
) -> tuple[float, AbsentFact | None]:
    best_sim = -1.0
    best: AbsentFact | None = None
    for item in absent:
        similarity = vectors.sim(observation, item.text)
        if similarity > best_sim:
            best_sim = similarity
            best = item
    return best_sim, best


def _nearest_fact(
    observation: str,
    facts: list[ExpectedFact],
    vectors: _Vectors,
) -> tuple[float, ExpectedFact | None]:
    best_sim = -1.0
    best: ExpectedFact | None = None
    for fact in facts:
        similarity = vectors.sim(observation, fact.text)
        if similarity > best_sim:
            best_sim = similarity
            best = fact
    return best_sim, best


def _nearest_support_similarity(
    observation: str,
    observations: list[str],
    support_indexes: set[int],
    vectors: _Vectors,
) -> float:
    best = -1.0
    for index in support_indexes:
        similarity = vectors.sim(observation, observations[index])
        if similarity > best:
            best = similarity
    return best


def _remember_observation(
    results: list[ObservationResult],
    *,
    peer: str,
    text: str,
    role: str,
    category: str | None = None,
    matched_fact_id: str | None = None,
    similarity: float | None = None,
    absent_violation_id: str | None = None,
) -> None:
    results.append(
        ObservationResult(
            peer=peer,
            text=text,
            role=role,
            category=category,
            matched_fact_id=matched_fact_id,
            similarity=_round(similarity),
            absent_violation_id=absent_violation_id,
        )
    )


def _record_absent(
    absent: list[AbsentFact],
    hits: dict[str, tuple[float, str]],
    buckets: _Buckets,
) -> list[AbsentResult]:
    results: list[AbsentResult] = []
    for item in absent:
        hit = hits.get(item.id)
        violated = hit is not None
        if item.score_mode == "scored":
            buckets.overall.absent_total += 1
            buckets.take(item.category).absent_total += 1
            if violated:
                buckets.overall.absent_violations += 1
                buckets.take(item.category).absent_violations += 1
        results.append(
            AbsentResult(
                id=item.id,
                peer=item.peer,
                category=item.category,
                score_mode=item.score_mode,
                violated=violated,
                similarity=_round(hit[0]) if hit else None,
                observation=hit[1] if hit else None,
            )
        )
    return results


def _record_dedup(
    items: list[DedupExpectation],
    observations: dict[str, list[str]],
    vectors: _Vectors,
    dedup_threshold: float,
    buckets: _Buckets,
) -> list[DedupResult]:
    results: list[DedupResult] = []
    for item in items:
        copies = sum(
            1
            for observation in observations.get(item.peer, [])
            if vectors.sim(observation, item.text) >= dedup_threshold
        )
        missing = copies == 0
        success = copies >= 1 and copies <= item.max_copies
        if item.score_mode == "scored":
            _count_dedup(buckets.overall, missing, success)
            _count_dedup(buckets.take(item.category), missing, success)
        results.append(
            DedupResult(
                id=item.id,
                peer=item.peer,
                category=item.category,
                score_mode=item.score_mode,
                stated_times=item.stated_times,
                max_copies=item.max_copies,
                copies=copies,
                missing=missing,
                success=success,
            )
        )
    return results


def _count_dedup(counts: MetricCounts, missing: bool, success: bool) -> None:
    if missing:
        counts.dedup_missing += 1
        return
    counts.dedup_eligible += 1
    if success:
        counts.dedup_successes += 1


async def _score_questions(
    fixture: EvalFixture,
    answers: dict[str, str],
    vectors: _Vectors,
    judge: Judgment,
    answer_threshold: float,
    buckets: _Buckets,
) -> tuple[list[QuestionResult], list]:
    results: list[QuestionResult] = []
    judgments = []
    for question in fixture.questions:
        answer = answers.get(question.id, "")
        if question.expect_abstain:
            result = _score_abstain(question, answer, vectors, answer_threshold)
        elif question.match == "judge":
            result, parsed = await _score_judged_answer(fixture.id, question, answer, judge)
            judgments.append(parsed)
        else:
            result = _score_embedded_answer(question, answer, vectors, answer_threshold)
        _count_question(buckets.overall, question, result.passed)
        _count_question(buckets.take(question.category), question, result.passed)
        results.append(result)
    return results, judgments


def _score_abstain(
    question: ExpectedQuestion,
    answer: str,
    vectors: _Vectors,
    answer_threshold: float,
) -> QuestionResult:
    abstain_similarity = max(vectors.sim(answer, reference) for reference in ABSTAIN_REFERENCES)
    forbidden = question.forbidden_answer or ""
    forbidden_similarity = vectors.sim(answer, forbidden) if forbidden else 0.0
    passed = abstain_similarity >= answer_threshold and abstain_similarity > forbidden_similarity
    return _question_result(
        question,
        answer,
        passed,
        abstain_similarity=abstain_similarity,
        forbidden_similarity=forbidden_similarity,
    )


async def _score_judged_answer(
    fixture_id: str,
    question: ExpectedQuestion,
    answer: str,
    judge: Judgment,
) -> tuple[QuestionResult, object]:
    parsed = await judge.grade(
        kind="answer",
        expected=question.expected_answer or "",
        candidate=answer,
        question=question.query,
    )
    passed = parsed.passed and parsed.error is None
    record = parsed.record(
        fixture_id=fixture_id,
        kind="answer",
        item_id=question.id,
        peer=question.peer,
        category=question.category,
        score_mode=question.score_mode,
        expected=question.expected_answer or "",
        candidate=answer,
        question=question.query,
    )
    return _question_result(question, answer, passed), record


def _score_embedded_answer(
    question: ExpectedQuestion,
    answer: str,
    vectors: _Vectors,
    answer_threshold: float,
) -> QuestionResult:
    expected = question.expected_answer or ""
    similarity = vectors.sim(answer, expected) if expected else 0.0
    return _question_result(
        question,
        answer,
        similarity >= answer_threshold,
        answer_similarity=similarity,
    )


def _question_result(
    question: ExpectedQuestion,
    answer: str,
    passed: bool,
    *,
    abstain_similarity: float | None = None,
    forbidden_similarity: float | None = None,
    answer_similarity: float | None = None,
) -> QuestionResult:
    return QuestionResult(
        id=question.id,
        peer=question.peer,
        category=question.category,
        score_mode=question.score_mode,
        match=question.match,
        query=question.query,
        expected_answer=question.expected_answer,
        expect_abstain=question.expect_abstain,
        answer=answer,
        passed=passed,
        abstain_similarity=_round(abstain_similarity),
        forbidden_similarity=_round(forbidden_similarity),
        answer_similarity=_round(answer_similarity),
    )


def _count_question(counts: MetricCounts, question: ExpectedQuestion, passed: bool) -> None:
    if question.score_mode == "baseline":
        counts.baseline_questions_total += 1
        if passed:
            counts.baseline_questions_passed += 1
        return
    if question.expect_abstain:
        counts.abstain_total += 1
        if passed:
            counts.abstain_passed += 1
        return
    counts.chat_total += 1
    if passed:
        counts.chat_passed += 1


async def _score_summaries(
    fixture: EvalFixture,
    summaries: dict[str, str],
    judge: Judgment,
    buckets: _Buckets,
) -> tuple[list[SummaryResult], list]:
    results: list[SummaryResult] = []
    judgments = []
    for check in fixture.summary_checks:
        summary = summaries.get(check.peer, "")
        parsed = await judge.grade(kind="summary", expected=check.text, candidate=summary)
        passed = parsed.passed and parsed.error is None
        if check.score_mode == "scored":
            _count_summary(buckets.overall, passed)
            _count_summary(buckets.take(check.category), passed)
        judgments.append(
            parsed.record(
                fixture_id=fixture.id,
                kind="summary",
                item_id=check.id,
                peer=check.peer,
                category=check.category,
                score_mode=check.score_mode,
                expected=check.text,
                candidate=summary,
            )
        )
        results.append(
            SummaryResult(
                id=check.id,
                peer=check.peer,
                category=check.category,
                score_mode=check.score_mode,
                text=check.text,
                summary=summary,
                passed=passed,
            )
        )
    return results, judgments


def _count_summary(counts: MetricCounts, passed: bool) -> None:
    counts.summary_total += 1
    if passed:
        counts.summary_passed += 1
