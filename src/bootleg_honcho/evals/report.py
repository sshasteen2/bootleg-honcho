"""Text table and JSON results for a finished eval."""

import json
from datetime import UTC, datetime
from pathlib import Path

from bootleg_honcho.evals.results import EvalReport, MetricCounts, ModelReport, counts_payload
from bootleg_honcho.evals.schema import EvalFixture

FOOTNOTE = (
    "Precision asks whether each stored observation was a scored fact. "
    "Recall asks whether each scored fact showed up. "
    "Dedup rate is the share of repeated facts that were stored at least once "
    "and not stored extra times; a repeated fact that was not stored is missing, "
    "and it counts against recall instead. "
    "Baseline coverage is how many update and contradiction facts were stored. "
    "It is not a pass/fail score. Those items stay baseline until issue #16 "
    "adds supersession. See docs/evals.md."
)


def format_fixture_list(fixtures: list[EvalFixture]) -> str:
    lines = [f"{len(fixtures)} fixtures", ""]
    for fixture in fixtures:
        baseline = any(fact.score_mode == "baseline" for fact in fixture.facts) or any(
            question.score_mode == "baseline" for question in fixture.questions
        )
        marker = " [baseline]" if baseline else ""
        categories = ", ".join(fixture.categories)
        lines.append(f"{fixture.id}{marker}  {categories}  {fixture.title}")
    return "\n".join(lines)


def format_report(report: EvalReport) -> str:
    """Comparison table, then one category breakdown per model."""
    thresholds = report.thresholds
    lines = [
        "Bootleg Honcho eval",
        "storage: in-memory throwaway (production deriver and chat; Postgres is not opened)",
        f"embedding: {report.embedding_model}",
        f"judge: {report.judge_model}",
        (
            "thresholds: "
            f"embed_match={thresholds['embed_match']:.2f} "
            f"answer_match={thresholds['answer_match']:.2f} "
            f"dedup={thresholds['dedup']:.2f}"
        ),
        f"fixtures: {len(report.fixture_ids)}",
        "",
        "Model comparison. Baseline is reported and is not part of precision or recall.",
        "",
        _comparison_table(report.models),
        "",
        FOOTNOTE,
    ]
    for model in report.models:
        if model.same_judge_as_model:
            lines.extend(
                [
                    "",
                    (
                        f"{model.model}: the judge is this same model. "
                        "A model can grade itself generously. "
                        "Spot-check models[].judgments in the results file."
                    ),
                ]
            )
        failures = [item for item in model.fixtures if item.deriver_failed]
        if failures:
            shown = ", ".join(f"{item.fixture_id} ({item.deriver_failed})" for item in failures)
            lines.append(f"{model.model}: deriver jobs failed in {shown}")
        lines.extend(["", f"{model.model} by category", "", _category_table(model)])
    return "\n".join(lines)


def write_report(report: EvalReport, directory: Path) -> Path:
    """Write one JSON file with rates, per-fixture detail, and every judgment."""
    directory.mkdir(parents=True, exist_ok=True)
    path = _output_path(directory)
    payload = report.model_dump(mode="json")
    for model, raw in zip(report.models, payload["models"], strict=True):
        raw["metrics"] = counts_payload(model.metrics)
        raw["categories"] = {
            name: counts_payload(counts) for name, counts in _sorted_categories(model.categories)
        }
        raw["judgments"] = [item.model_dump(mode="json") for item in model.judgments]
        for fixture, raw_fixture in zip(model.fixtures, raw["fixtures"], strict=True):
            raw_fixture["metrics"] = counts_payload(fixture.metrics)
            raw_fixture["categories"] = {
                name: counts_payload(counts)
                for name, counts in _sorted_categories(fixture.categories)
            }
            raw_fixture.pop("judgments", None)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _output_path(directory: Path) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = directory / f"eval-{stamp}.json"
    suffix = 1
    while path.exists():
        path = directory / f"eval-{stamp}-{suffix}.json"
        suffix += 1
    return path


def _comparison_table(models: list[ModelReport]) -> str:
    headers = [
        "Model",
        "Precision",
        "Recall",
        "F1",
        "Dedup",
        "Chat",
        "Abstain",
        "Summary",
        "Baseline",
    ]
    rows = []
    for model in models:
        counts = model.metrics
        rows.append(
            [
                model.model,
                _rate(counts.precision, counts.support_observations, _prediction_total(counts)),
                _rate(counts.recall, counts.true_positive_facts, counts.scored_facts),
                _plain_rate(counts.f1),
                _rate(counts.dedup_rate, counts.dedup_successes, counts.dedup_eligible),
                _rate(counts.chat_accuracy, counts.chat_passed, counts.chat_total),
                _rate(counts.abstain_accuracy, counts.abstain_passed, counts.abstain_total),
                _rate(counts.summary_accuracy, counts.summary_passed, counts.summary_total),
                _baseline(counts),
            ]
        )
    return _table(headers, rows)


def _category_table(model: ModelReport) -> str:
    headers = ["Category", "Precision", "Recall", "Other"]
    rows = []
    for name, counts in _sorted_categories(model.categories):
        rows.append(
            [
                name,
                _rate(counts.precision, counts.support_observations, _prediction_total(counts)),
                _rate(counts.recall, counts.true_positive_facts, counts.scored_facts),
                _other(counts),
            ]
        )
    if not rows:
        return "(no category counts)"
    return _table(headers, rows)


def _sorted_categories(categories: dict[str, MetricCounts]) -> list[tuple[str, MetricCounts]]:
    names = sorted(categories)
    if "unlisted" in names:
        names.remove("unlisted")
        names.append("unlisted")
    return [(name, categories[name]) for name in names]


def _prediction_total(counts: MetricCounts) -> int:
    return counts.support_observations + counts.false_positive_observations


def _rate(value: float | None, numerator: int, denominator: int) -> str:
    if denominator == 0 or value is None:
        return "n/a"
    return f"{value:.2f} ({numerator}/{denominator})"


def _plain_rate(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.2f}"


def _baseline(counts: MetricCounts) -> str:
    if counts.baseline_facts_total == 0 and counts.baseline_questions_total == 0:
        return "n/a"
    parts = []
    if counts.baseline_facts_total:
        parts.append(f"facts {counts.baseline_facts_matched}/{counts.baseline_facts_total}")
    if counts.baseline_questions_total:
        parts.append(
            f"questions {counts.baseline_questions_passed}/{counts.baseline_questions_total}"
        )
    return "; ".join(parts)


def _other(counts: MetricCounts) -> str:
    parts: list[str] = []
    if counts.chat_total:
        parts.append(f"chat {_rate(counts.chat_accuracy, counts.chat_passed, counts.chat_total)}")
    if counts.abstain_total:
        parts.append(
            f"abstain {_rate(counts.abstain_accuracy, counts.abstain_passed, counts.abstain_total)}"
        )
    if counts.summary_total:
        parts.append(
            f"summary {_rate(counts.summary_accuracy, counts.summary_passed, counts.summary_total)}"
        )
    if counts.dedup_eligible or counts.dedup_missing:
        dedup = _rate(counts.dedup_rate, counts.dedup_successes, counts.dedup_eligible)
        parts.append(f"dedup {dedup}; missing {counts.dedup_missing}")
    if counts.absent_total:
        parts.append(f"violations {counts.absent_violations}/{counts.absent_total}")
    if counts.baseline_facts_total:
        parts.append(
            f"baseline facts {counts.baseline_facts_matched}/{counts.baseline_facts_total}"
        )
    if counts.baseline_questions_total:
        parts.append(
            "baseline questions "
            f"{counts.baseline_questions_passed}/{counts.baseline_questions_total}"
        )
    return "; ".join(parts) if parts else ""


def _table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [len(header) for header in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))

    def render(row: list[str]) -> str:
        return "  ".join(cell.ljust(widths[index]) for index, cell in enumerate(row))

    lines = [render(headers), render(["-" * width for width in widths])]
    lines.extend(render(row) for row in rows)
    return "\n".join(lines)
