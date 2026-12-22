"""Serializable records for one eval run."""

from pydantic import BaseModel, Field


class JudgmentRecord(BaseModel):
    """One judge call, saved so a person can spot-check the verdict."""

    fixture_id: str
    kind: str
    item_id: str
    peer: str
    category: str
    score_mode: str
    expected: str
    candidate: str
    question: str | None = None
    verdict: bool
    reasoning: str
    supporting_observation: str = ""
    error: str | None = None
    judge_called: bool = True


class FactResult(BaseModel):
    id: str
    peer: str
    category: str
    score_mode: str
    status: str | None = None
    superseded_by: str | None = None
    match: str
    matched: bool
    similarity: float | None = None
    supporting_observation: str | None = None


class AbsentResult(BaseModel):
    id: str
    peer: str
    category: str
    score_mode: str
    violated: bool
    similarity: float | None = None
    observation: str | None = None


class DedupResult(BaseModel):
    id: str
    peer: str
    category: str
    score_mode: str
    stated_times: int
    max_copies: int
    copies: int
    missing: bool
    success: bool


class QuestionResult(BaseModel):
    id: str
    peer: str
    category: str
    score_mode: str
    match: str
    query: str
    expected_answer: str | None = None
    expect_abstain: bool = False
    answer: str
    passed: bool
    abstain_similarity: float | None = None
    forbidden_similarity: float | None = None
    answer_similarity: float | None = None


class SummaryResult(BaseModel):
    id: str
    peer: str
    category: str
    score_mode: str
    text: str
    summary: str
    passed: bool


class ObservationResult(BaseModel):
    peer: str
    text: str
    role: str
    category: str | None = None
    matched_fact_id: str | None = None
    similarity: float | None = None
    absent_violation_id: str | None = None


class MetricCounts(BaseModel):
    """Raw counts. Rates are properties so they stay consistent with the counts."""

    true_positive_facts: int = 0
    scored_facts: int = 0
    support_observations: int = 0
    false_positive_observations: int = 0
    dedup_successes: int = 0
    dedup_eligible: int = 0
    dedup_missing: int = 0
    chat_passed: int = 0
    chat_total: int = 0
    abstain_passed: int = 0
    abstain_total: int = 0
    summary_passed: int = 0
    summary_total: int = 0
    baseline_facts_matched: int = 0
    baseline_facts_total: int = 0
    baseline_questions_passed: int = 0
    baseline_questions_total: int = 0
    absent_violations: int = 0
    absent_total: int = 0

    def add(self, other: "MetricCounts") -> "MetricCounts":
        data = {
            name: getattr(self, name) + getattr(other, name) for name in self.__class__.model_fields
        }
        return MetricCounts(**data)

    @property
    def precision(self) -> float | None:
        denominator = self.support_observations + self.false_positive_observations
        if denominator == 0:
            return None
        return self.support_observations / denominator

    @property
    def recall(self) -> float | None:
        if self.scored_facts == 0:
            return None
        return self.true_positive_facts / self.scored_facts

    @property
    def f1(self) -> float | None:
        precision = self.precision
        recall = self.recall
        if precision is None or recall is None:
            return None
        if precision + recall == 0.0:
            return 0.0
        return 2 * precision * recall / (precision + recall)

    @property
    def dedup_rate(self) -> float | None:
        if self.dedup_eligible == 0:
            return None
        return self.dedup_successes / self.dedup_eligible

    @property
    def chat_accuracy(self) -> float | None:
        if self.chat_total == 0:
            return None
        return self.chat_passed / self.chat_total

    @property
    def abstain_accuracy(self) -> float | None:
        if self.abstain_total == 0:
            return None
        return self.abstain_passed / self.abstain_total

    @property
    def summary_accuracy(self) -> float | None:
        if self.summary_total == 0:
            return None
        return self.summary_passed / self.summary_total


def counts_payload(counts: MetricCounts) -> dict[str, object]:
    """Counts plus the rates computed from them."""
    payload: dict[str, object] = counts.model_dump()
    payload.update(
        {
            "precision": counts.precision,
            "recall": counts.recall,
            "f1": counts.f1,
            "dedup_rate": counts.dedup_rate,
            "chat_accuracy": counts.chat_accuracy,
            "abstain_accuracy": counts.abstain_accuracy,
            "summary_accuracy": counts.summary_accuracy,
        }
    )
    return payload


class FixtureScore(BaseModel):
    fixture_id: str
    title: str
    deriver_failed: int = 0
    deriver_errors: list[str] = Field(default_factory=list)
    observations: list[ObservationResult] = Field(default_factory=list)
    summaries: dict[str, str] = Field(default_factory=dict)
    facts: list[FactResult] = Field(default_factory=list)
    absent: list[AbsentResult] = Field(default_factory=list)
    dedup: list[DedupResult] = Field(default_factory=list)
    questions: list[QuestionResult] = Field(default_factory=list)
    summary_checks: list[SummaryResult] = Field(default_factory=list)
    judgments: list[JudgmentRecord] = Field(default_factory=list)
    metrics: MetricCounts = Field(default_factory=MetricCounts)
    categories: dict[str, MetricCounts] = Field(default_factory=dict)


class ModelReport(BaseModel):
    model: str
    judge_model: str
    same_judge_as_model: bool
    metrics: MetricCounts
    categories: dict[str, MetricCounts]
    fixtures: list[FixtureScore]
    judgments: list[JudgmentRecord]


class EvalReport(BaseModel):
    storage: str
    storage_note: str
    embedding_model: str
    judge_model: str
    thresholds: dict[str, float]
    fixture_ids: list[str]
    models: list[ModelReport]
