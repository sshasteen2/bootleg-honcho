"""Replay fixtures through the production deriver and dialectic chat."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from uuid import UUID

import httpx

from bootleg_honcho.domain.models import (
    DialecticRequest,
    MessageCreate,
    PeerCreate,
    SessionCreate,
    WorkspaceCreate,
)
from bootleg_honcho.evals.judge import LlmJudge
from bootleg_honcho.evals.results import EvalReport, FixtureScore, MetricCounts, ModelReport
from bootleg_honcho.evals.schema import EvalFixture
from bootleg_honcho.evals.scoring import (
    STORAGE_BACKEND,
    STORAGE_NOTE,
    CachingEmbeddingProvider,
    score_fixture,
)
from bootleg_honcho.providers.base import EmbeddingProvider, LLMProvider
from bootleg_honcho.services.deriver import DeriverWorker
from bootleg_honcho.services.dialectic import DialecticService
from bootleg_honcho.services.representation import RepresentationService
from bootleg_honcho.storage.base import StorageBackend
from bootleg_honcho.storage.memory import InMemoryStorageBackend

ProviderFactory = Callable[[str], tuple[LLMProvider, EmbeddingProvider, LLMProvider]]
StorageFactory = Callable[[], StorageBackend]
Progress = Callable[[str], None]


class EvalProviderError(RuntimeError):
    """The model provider could not be reached. The CLI turns this into an exit."""


@dataclass
class EvalRunConfig:
    """One comparison run. Providers are built per model and closed afterward."""

    models: list[str]
    judge_model: str
    embedding_model: str
    fixtures: list[EvalFixture]
    provider_factory: ProviderFactory
    storage_factory: StorageFactory = InMemoryStorageBackend
    embed_match_threshold: float = 0.75
    answer_match_threshold: float = 0.70
    dedup_threshold: float = 0.88
    probe: bool = False
    provider_hint: str = ""
    progress: Progress | None = None


async def run_eval(config: EvalRunConfig) -> EvalReport:
    """Score every model on a throwaway store. Models do not share memory."""
    _check_threshold("embed_match", config.embed_match_threshold)
    _check_threshold("answer_match", config.answer_match_threshold)
    _check_threshold("dedup", config.dedup_threshold)
    if not config.models:
        raise ValueError("At least one model is required")
    if not config.fixtures:
        raise ValueError("At least one fixture is required")

    reports: list[ModelReport] = []
    for model in config.models:
        llm, embeddings, judge_llm = config.provider_factory(model)
        cached = CachingEmbeddingProvider(embeddings)
        judge = LlmJudge(judge_llm)
        storage = config.storage_factory()
        try:
            if config.probe:
                await _probe(
                    llm,
                    cached,
                    judge_llm,
                    model=model,
                    judge_model=config.judge_model,
                    hint=config.provider_hint,
                )
            reports.append(
                await _run_model(
                    config,
                    model=model,
                    storage=storage,
                    llm=llm,
                    embeddings=cached,
                    judge=judge,
                )
            )
        finally:
            await _close_providers(llm, cached, judge_llm)

    return EvalReport(
        storage=STORAGE_BACKEND,
        storage_note=STORAGE_NOTE,
        embedding_model=config.embedding_model,
        judge_model=config.judge_model,
        thresholds={
            "embed_match": config.embed_match_threshold,
            "answer_match": config.answer_match_threshold,
            "dedup": config.dedup_threshold,
        },
        fixture_ids=[fixture.id for fixture in config.fixtures],
        models=reports,
    )


def _check_threshold(name: str, value: float) -> None:
    if not 0.0 < value <= 1.0:
        raise ValueError(f"{name} threshold must be in (0, 1], got {value}")


async def _close_providers(*providers: object) -> None:
    closed: set[int] = set()
    for provider in providers:
        if id(provider) in closed or not hasattr(provider, "close"):
            continue
        closed.add(id(provider))
        await provider.close()


async def _probe(
    llm: LLMProvider,
    embeddings: EmbeddingProvider,
    judge_llm: LLMProvider,
    *,
    model: str,
    judge_model: str,
    hint: str,
) -> None:
    try:
        await embeddings.embed("eval probe")
        await llm.complete(system="You are a probe.", user="Reply with ok.", temperature=0)
        if judge_llm is not llm:
            await judge_llm.complete(
                system="You are a probe.",
                user="Reply with ok.",
                temperature=0,
            )
    except httpx.HTTPError as exc:
        detail = hint or "Start the model server and pull the chat and embed models."
        raise EvalProviderError(
            f"Could not reach the model provider for {model} (judge {judge_model}). "
            f"{detail} ({type(exc).__name__}: {exc})"
        ) from exc


async def _run_model(
    config: EvalRunConfig,
    *,
    model: str,
    storage: StorageBackend,
    llm: LLMProvider,
    embeddings: EmbeddingProvider,
    judge: LlmJudge,
) -> ModelReport:
    fixtures: list[FixtureScore] = []
    for fixture in config.fixtures:
        if config.progress is not None:
            config.progress(f"{model}: {fixture.id}")
        fixtures.append(
            await _run_fixture(
                config,
                fixture,
                storage=storage,
                llm=llm,
                embeddings=embeddings,
                judge=judge,
            )
        )
    metrics = MetricCounts()
    categories: dict[str, MetricCounts] = {}
    judgments = []
    for fixture in fixtures:
        metrics = metrics.add(fixture.metrics)
        judgments.extend(fixture.judgments)
        names = set(categories) | set(fixture.categories)
        categories = {
            name: categories.get(name, MetricCounts()).add(
                fixture.categories.get(name, MetricCounts())
            )
            for name in names
        }
    return ModelReport(
        model=model,
        judge_model=config.judge_model,
        same_judge_as_model=model == config.judge_model,
        metrics=metrics,
        categories=categories,
        fixtures=fixtures,
        judgments=judgments,
    )


async def _run_fixture(
    config: EvalRunConfig,
    fixture: EvalFixture,
    *,
    storage: StorageBackend,
    llm: LLMProvider,
    embeddings: EmbeddingProvider,
    judge: LlmJudge,
) -> FixtureScore:
    workspace = await storage.create_workspace(WorkspaceCreate(name=f"eval-{fixture.id}"))
    peers = {
        spec.key: await storage.create_peer(
            workspace.id,
            PeerCreate(name=spec.name, role=spec.role),
        )
        for spec in fixture.peers
    }
    previous: datetime | None = None
    for session_spec in fixture.sessions:
        session = await storage.create_session(
            workspace.id,
            SessionCreate(name=session_spec.name),
        )
        for message in session_spec.messages:
            created = await storage.create_message(
                workspace.id,
                session.id,
                MessageCreate(peer_id=peers[message.peer].id, content=message.content),
            )
            previous = await _stamp_after(storage, created.id, previous)
            await storage.enqueue_deriver_job(
                workspace_id=workspace.id,
                session_id=session.id,
                message_id=created.id,
                peer_id=peers[message.peer].id,
            )

    worker = DeriverWorker(
        storage=storage,
        llm=llm,
        embeddings=embeddings,
        dedup_threshold=config.dedup_threshold,
        batch_size=50,
    )
    processed = await worker.process_once()
    while processed:
        processed = await worker.process_once()

    status = await storage.get_deriver_status(workspace.id)
    representation = RepresentationService(storage)
    observations: dict[str, list[str]] = {}
    summaries: dict[str, str] = {}
    for key, peer in peers.items():
        card = await representation.get_representation(workspace.id, peer.id)
        if card is None:
            observations[key] = []
            summaries[key] = ""
            continue
        observations[key] = [item.content for item in card.observations]
        summaries[key] = card.summary

    dialectic = DialecticService(storage=storage, llm=llm, embeddings=embeddings)
    answers: dict[str, str] = {}
    for question in fixture.questions:
        response = await dialectic.ask(
            workspace.id,
            peers[question.peer].id,
            DialecticRequest(query=question.query),
        )
        answers[question.id] = "" if response is None else response.answer

    scored = await score_fixture(
        fixture,
        observations=observations,
        answers=answers,
        summaries=summaries,
        embeddings=embeddings,
        judge=judge,
        embed_threshold=config.embed_match_threshold,
        answer_threshold=config.answer_match_threshold,
        dedup_threshold=config.dedup_threshold,
    )
    scored.deriver_failed = status.failed
    scored.deriver_errors = _failed_job_errors(storage, workspace.id)
    return scored


async def _stamp_after(
    storage: StorageBackend,
    message_id: UUID,
    previous: datetime | None,
) -> datetime:
    """Keep in-memory message times strictly increasing so context order is stable."""
    message = await storage.get_message(message_id)
    if message is None:
        raise RuntimeError(f"Message {message_id} disappeared after insert")
    if previous is None or message.created_at > previous:
        return message.created_at
    if not isinstance(storage, InMemoryStorageBackend):
        return message.created_at
    nudged = message.model_copy(update={"created_at": previous + timedelta(microseconds=1)})
    storage.messages[message_id] = nudged
    return nudged.created_at


def _failed_job_errors(storage: StorageBackend, workspace_id: UUID) -> list[str]:
    if not isinstance(storage, InMemoryStorageBackend):
        return []
    return [
        job.error[:500]
        for job in storage.jobs.values()
        if job.workspace_id == workspace_id and job.status == "failed" and job.error
    ]
