"""Local LLM judge for inferences, reworded answers, and peer summaries.

The judge is a separate provider from the model under test. Every verdict is
stored with the candidate and the reasoning so a person can spot-check it.
"""

from typing import Literal, Protocol

from bootleg_honcho.evals.results import JudgmentRecord
from bootleg_honcho.providers.base import LLMProvider

JudgeKind = Literal["fact", "answer", "summary"]

JUDGE_SYSTEM_PROMPT = (
    "You grade a memory system. Be strict.\n"
    "Pass only when the candidate clearly entails the expected meaning. "
    "A shared topic is not enough, and a guess is not enough.\n"
    "Return a JSON object with this exact shape:\n"
    '{"pass": true, "reasoning": "<one or two sentences>", '
    '"supporting_observation": "<exact stored observation, or empty>"}\n'
    "When the task is a fact, copy supporting_observation from the stored "
    "observations. For a chat answer or a summary, leave it empty."
)


class Judgment(Protocol):
    """What the scorer needs from a judge."""

    async def grade(
        self,
        *,
        kind: JudgeKind,
        expected: str,
        candidate: str,
        question: str | None = None,
    ) -> "ParsedJudgment": ...


class ParsedJudgment:
    """A verdict parsed from a judge response."""

    def __init__(
        self,
        *,
        passed: bool,
        reasoning: str,
        supporting_observation: str = "",
        error: str | None = None,
        judge_called: bool = True,
    ) -> None:
        self.passed = passed
        self.reasoning = reasoning
        self.supporting_observation = supporting_observation
        self.error = error
        self.judge_called = judge_called

    def record(
        self,
        *,
        fixture_id: str,
        kind: str,
        item_id: str,
        peer: str,
        category: str,
        score_mode: str,
        expected: str,
        candidate: str,
        question: str | None = None,
    ) -> JudgmentRecord:
        return JudgmentRecord(
            fixture_id=fixture_id,
            kind=kind,
            item_id=item_id,
            peer=peer,
            category=category,
            score_mode=score_mode,
            expected=expected,
            candidate=candidate,
            question=question,
            verdict=self.passed,
            reasoning=self.reasoning,
            supporting_observation=self.supporting_observation,
            error=self.error,
            judge_called=self.judge_called,
        )


def parse_judgment(raw: object) -> ParsedJudgment:
    """Read a judge JSON object. Anything else is a failed verdict, not a pass."""
    if not isinstance(raw, dict):
        return ParsedJudgment(
            passed=False,
            reasoning="",
            error="Judge response was not a JSON object",
        )
    passed = raw.get("pass")
    if isinstance(passed, str):
        passed = passed.strip().casefold() in {"true", "yes", "pass"}
    if not isinstance(passed, bool):
        return ParsedJudgment(
            passed=False,
            reasoning="",
            error="Judge response is missing a boolean pass field",
        )
    reasoning = str(raw.get("reasoning", "")).strip()[:2000]
    support = str(raw.get("supporting_observation", "")).strip()[:2000]
    return ParsedJudgment(passed=passed, reasoning=reasoning, supporting_observation=support)


def judge_user_prompt(
    *,
    kind: JudgeKind,
    expected: str,
    candidate: str,
    question: str | None = None,
) -> str:
    shown = candidate.strip() or "(none)"
    if kind == "fact":
        return (
            "Task: decide whether any stored observation entails the expected fact.\n"
            "The wording can differ. Pass only if the fact follows from an observation, "
            "and copy that observation exactly into supporting_observation.\n\n"
            f"Expected fact:\n{expected}\n\n"
            f"Stored observations:\n{shown}"
        )
    if kind == "answer":
        return (
            "Task: decide whether the answer conveys the expected meaning.\n"
            "Extra words are fine. A contradiction or an unsupported guess is not.\n\n"
            f"Question:\n{question or ''}\n\n"
            f"Expected meaning:\n{expected}\n\n"
            f"Answer:\n{shown}"
        )
    return (
        "Task: decide whether the peer summary entails the expected statement.\n"
        "Extra true details are fine. Pass only if the statement is supported.\n\n"
        f"Expected statement:\n{expected}\n\n"
        f"Peer summary:\n{shown}"
    )


class LlmJudge:
    """Grades with ``complete_json`` on a provider the caller owns."""

    def __init__(self, llm: LLMProvider) -> None:
        self.llm = llm

    async def grade(
        self,
        *,
        kind: JudgeKind,
        expected: str,
        candidate: str,
        question: str | None = None,
    ) -> ParsedJudgment:
        if not candidate.strip():
            return ParsedJudgment(
                passed=False,
                reasoning="There was nothing to grade.",
                judge_called=False,
            )
        try:
            raw = await self.llm.complete_json(
                system=JUDGE_SYSTEM_PROMPT,
                user=judge_user_prompt(
                    kind=kind,
                    expected=expected,
                    candidate=candidate,
                    question=question,
                ),
                temperature=0.0,
            )
        except Exception as exc:
            return ParsedJudgment(
                passed=False,
                reasoning="",
                error=f"{type(exc).__name__}: {exc}"[:500],
            )
        return parse_judgment(raw)


def find_supporting_observation(observations: list[str], quoted: str) -> int | None:
    """Return the observation a judge named, or None when the name does not match."""
    folded = quoted.casefold().strip()
    if not folded:
        return None
    for index, observation in enumerate(observations):
        if observation.casefold().strip() == folded:
            return index
    if len(folded) < 12:
        return None
    for index, observation in enumerate(observations):
        text = observation.casefold().strip()
        if len(text) >= 12 and (text in folded or folded in text):
            return index
    return None
