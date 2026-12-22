"""Background Deriver worker that extracts peer observations and updates peer summaries."""

import asyncio
import contextlib
import logging
from typing import Any, cast

from bootleg_honcho.domain.models import DeriverJob, ObservationKind
from bootleg_honcho.providers.base import EmbeddingProvider, LLMProvider
from bootleg_honcho.storage.base import StorageBackend

logger = logging.getLogger(__name__)

EXTRACTION_SYSTEM_PROMPT = (
    'You are the reasoning engine ("Deriver") for an AI agent memory system.\n'
    "Given a message written by a peer and recent conversation context, extract durable, "
    "atomic observations about that peer (facts, preferences, goals, background, habits, "
    "or traits).\n\n"
    "Classify each observation's kind:\n"
    '- "explicit": directly stated by the peer\n'
    '- "deductive": logically certain from what was stated\n'
    '- "inductive": a plausible pattern or preference inferred from context\n\n'
    "Rules:\n"
    "- Write each observation as a concise third-person statement using the peer's name.\n"
    "- Skip small talk or ephemeral remarks with no lasting value.\n"
    "- Return a JSON object with this exact shape:\n"
    '{"observations": [{"content": "<concise fact>", '
    '"kind": "explicit|deductive|inductive", "confidence": 0.9}]}\n'
    'If there are no durable observations, return {"observations": []}.'
)

# Candidate pool and prompt window. The model sees the last
# CONTEXT_MESSAGE_LIMIT messages of the PRECEDING_MESSAGE_LIMIT nearest
# messages that were posted before the one being extracted.
PRECEDING_MESSAGE_LIMIT = 10
CONTEXT_MESSAGE_LIMIT = 5

SUMMARY_SYSTEM_PROMPT = (
    'You are maintaining a concise peer profile card ("representation") for an AI agent '
    "memory system.\n"
    "Given a peer's name, role, and list of observations about them, write a clear 2-4 "
    "sentence summary capturing who they are, what they care about, and key facts. "
    "Stay strictly grounded in the provided observations."
)


class DeriverWorker:
    """Asyncio background worker that polls deriver_jobs and builds peer memory."""

    def __init__(
        self,
        *,
        storage: StorageBackend,
        llm: LLMProvider,
        embeddings: EmbeddingProvider,
        poll_interval: float = 1.0,
        dedup_threshold: float = 0.88,
        batch_size: int = 10,
    ) -> None:
        self.storage = storage
        self.llm = llm
        self.embeddings = embeddings
        self.poll_interval = poll_interval
        self.dedup_threshold = dedup_threshold
        self.batch_size = batch_size
        self._stop_event = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._stop_event.clear()
            self._task = asyncio.create_task(self._run_loop(), name="bootleg-honcho-deriver")

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    async def _run_loop(self) -> None:
        logger.info("Deriver worker started (poll_interval=%.2fs)", self.poll_interval)
        while not self._stop_event.is_set():
            try:
                processed = await self.process_once()
                if processed == 0:
                    await asyncio.sleep(self.poll_interval)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Unhandled error in deriver poll loop")
                await asyncio.sleep(self.poll_interval)

    async def process_once(self) -> int:
        """Claim and process up to batch_size pending jobs. Returns count processed."""
        jobs = await self.storage.claim_pending_deriver_jobs(limit=self.batch_size)
        for job in jobs:
            try:
                await self._process_job(job)
                await self.storage.complete_deriver_job(job.id)
            except Exception as exc:
                logger.exception("Deriver job %s failed", job.id)
                await self.storage.fail_deriver_job(job.id, str(exc))
        return len(jobs)

    async def _process_job(self, job: DeriverJob) -> None:
        message = await self.storage.get_message(job.message_id)
        peer = await self.storage.get_peer(job.workspace_id, job.peer_id)
        if message is None or peer is None:
            return

        # 1. Ensure the raw message has an embedding for semantic search
        msg_embedding = await self.embeddings.embed(message.content)
        await self.storage.set_message_embedding(message.id, msg_embedding)

        # 2. Gather messages immediately before this one, then keep the same
        # 5-line prompt window. list_messages() stays oldest-first for the API;
        # it is the wrong source once a session is longer than the window.
        preceding = await self.storage.list_preceding_messages(
            job.workspace_id,
            job.session_id,
            message.id,
            limit=PRECEDING_MESSAGE_LIMIT,
        )
        context_messages = preceding[-CONTEXT_MESSAGE_LIMIT:]
        peer_names = {
            item.id: item.name for item in await self.storage.list_peers(job.workspace_id)
        }
        context_lines = [
            f"- {peer_names.get(m.peer_id, 'unknown')}: {m.content}" for m in context_messages
        ]
        context_block = "\n".join(context_lines) if context_lines else "(none)"

        user_prompt = (
            f"Peer name: {peer.name} (role: {peer.role})\n"
            f"Recent session messages:\n{context_block}\n\n"
            f"New message from {peer.name}:\n{message.content}"
        )

        # 3. Ask LLM to extract structured observations
        result = await self.llm.complete_json(
            system=EXTRACTION_SYSTEM_PROMPT,
            user=user_prompt,
            temperature=0.1,
        )
        raw_observations = result.get("observations", [])
        if not isinstance(raw_observations, list):
            return

        candidates: list[dict[str, Any]] = [
            item
            for item in raw_observations
            if isinstance(item, dict) and str(item.get("content", "")).strip()
        ]
        if not candidates:
            return

        # 4. Embed candidates and deduplicate against existing peer observations
        texts = [str(c["content"]).strip() for c in candidates]
        vectors = await self.embeddings.embed_batch(texts)

        created_any = False
        for candidate, text, vector in zip(candidates, texts, vectors, strict=True):
            existing = await self.storage.search_observations(
                job.workspace_id, vector, peer_id=peer.id, limit=1
            )
            if existing and existing[0].score >= self.dedup_threshold:
                logger.debug(
                    "Skipping near-duplicate observation (score=%.3f): %s",
                    existing[0].score,
                    text,
                )
                continue

            raw_kind = str(candidate.get("kind", "explicit")).lower()
            kind: ObservationKind = (
                cast(ObservationKind, raw_kind)
                if raw_kind in ("explicit", "deductive", "inductive")
                else "explicit"
            )
            try:
                confidence = max(0.0, min(1.0, float(candidate.get("confidence", 0.85))))
            except (TypeError, ValueError):
                confidence = 0.85

            await self.storage.create_observation(
                workspace_id=job.workspace_id,
                peer_id=peer.id,
                source_message_id=message.id,
                content=text,
                kind=kind,
                confidence=confidence,
                embedding=vector,
            )
            created_any = True

        # 5. Refresh the peer's profile summary ("peer card") if new facts landed
        if created_any:
            all_obs = await self.storage.list_observations(job.workspace_id, peer.id, limit=30)
            obs_bullets = "\n".join(f"- [{o.kind}] {o.content}" for o in all_obs)
            summary = await self.llm.complete(
                system=SUMMARY_SYSTEM_PROMPT,
                user=(f"Peer: {peer.name} (role: {peer.role})\nObservations:\n{obs_bullets}"),
                temperature=0.2,
            )
            await self.storage.update_peer_summary(job.workspace_id, peer.id, summary)
