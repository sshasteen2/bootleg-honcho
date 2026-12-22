"""Background Deriver worker that extracts peer observations and updates peer summaries."""

import asyncio
import contextlib
import logging
import re
import unicodedata
from typing import Any, cast

from bootleg_honcho.domain.models import DeriverJob, ObservationKind
from bootleg_honcho.providers.base import EmbeddingProvider, LLMProvider
from bootleg_honcho.storage.base import StorageBackend

logger = logging.getLogger(__name__)

# One prompt for every peer role. Observations are about the peer who wrote the
# message; facts about someone else are what this peer said or knows.
EXTRACTION_SYSTEM_PROMPT = (
    'You are the reasoning engine ("Deriver") for an AI agent memory system.\n'
    "You are given a new message written by one peer, plus recent conversation "
    "context. Extract durable, atomic observations about the peer who wrote that "
    "message (facts, preferences, goals, background, habits, or traits). Apply the "
    "same rules whether that peer's role is user or agent.\n\n"
    "Attribution:\n"
    "- Write each observation as a concise third-person statement about the peer "
    "who wrote the new message, using that peer's name.\n"
    "- When the peer describes, quotes, or talks about someone else, record what "
    "this peer said or knows about that person. For example: "
    '"Ada said their friend likes chess." '
    "Do not record the other person's traits, location, relationships, or "
    "preferences as attributes of the writing peer.\n"
    "- Context from other speakers is background only. Do not file another "
    "speaker's words as facts about this peer.\n"
    '- Do not start an observation with "The user is" when that would describe '
    "someone other than the peer who wrote the message.\n\n"
    "Classify each observation's kind:\n"
    '- "explicit": directly stated by the peer who wrote the message\n'
    '- "deductive": logically certain from what that peer stated\n'
    '- "inductive": a plausible pattern or preference inferred from what that '
    "peer stated\n\n"
    "Rules:\n"
    "- Include a quote with each observation: a short contiguous span copied from "
    "the new message that supports the observation. Do not quote the context, and "
    "do not paraphrase the quote.\n"
    "- Skip greetings, small talk, and ephemeral remarks with no lasting value.\n"
    "- Do not store a joke, sarcasm, hyperbole, or a one-off remark as a lasting "
    "trait, preference, or interest. Leave joking and throwaway comments out.\n"
    "- Return a JSON object with this exact shape:\n"
    '{"observations": [{"content": "<concise fact about the writing peer>", '
    '"quote": "<span copied from the new message>", '
    '"kind": "explicit|deductive|inductive", "confidence": 0.9}]}\n'
    'If there are no durable observations, return {"observations": []}.'
)

# Apostrophes and quotation marks are removed so "I'm" and curly quotes still
# match. Every other non-letter (punctuation, hyphens, dashes) becomes a space,
# so it neither glues words nor blocks a match. Comparison is then a contiguous
# token span, not a character substring: "live" must not match "liver".
_QUOTE_OR_APOSTROPHE_RE = re.compile(
    "["
    "'\"`"
    "\u00ab\u00bb"  # « »
    "\u00b4"  # ´
    "\u02b9\u02bb\u02bc"  # ʹ ʻ ʼ
    "\u2018\u2019\u201a\u201b"  # ‘ ’ ‚ ‛
    "\u201c\u201d\u201e\u201f"  # “ ” „ ‟
    "\u2032\u2033"  # ′ ″
    "\u2039\u203a"  # ‹ ›
    "]"
)
# One- and two-character quotes ("I", "a", "in", "to") occur in almost any
# message, so they cannot carry an observation on their own.
MIN_QUOTE_ALNUM_CHARS = 3

# Candidate pool and prompt window. The model sees the last
# CONTEXT_MESSAGE_LIMIT messages of the PRECEDING_MESSAGE_LIMIT nearest
# messages that were posted before the one being extracted.
PRECEDING_MESSAGE_LIMIT = 10
CONTEXT_MESSAGE_LIMIT = 5


def _normalize_quote_text(text: str) -> str:
    """Lowercase token string with quotes removed and other punctuation spaced."""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    normalized = _QUOTE_OR_APOSTROPHE_RE.sub("", normalized)
    spaced = "".join(char if char.isalnum() else " " for char in normalized)
    return " ".join(spaced.split())


def quote_supported_by_message(quote: object, message: str) -> bool:
    """Return True when ``quote`` is a contiguous span of ``message``.

    Formatting differences are ignored: case, curly quotes, apostrophes,
    whitespace, and punctuation. The quote still has to be the same tokens in
    the same order. A missing, non-string, or too-short quote does not count
    as support.
    """
    if not isinstance(quote, str) or not isinstance(message, str):
        return False
    quote_tokens = _normalize_quote_text(quote).split()
    alnum_count = sum(sum(char.isalnum() for char in token) for token in quote_tokens)
    if alnum_count < MIN_QUOTE_ALNUM_CHARS:
        return False
    message_tokens = _normalize_quote_text(message).split()
    width = len(quote_tokens)
    if width == 0 or width > len(message_tokens):
        return False
    return any(
        message_tokens[index : index + width] == quote_tokens
        for index in range(len(message_tokens) - width + 1)
    )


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

        # Hard filter: a quote that is not a span of this message drops the
        # observation. Quotes are checked and discarded; they are not stored.
        supported: list[dict[str, Any]] = []
        for item in candidates:
            if quote_supported_by_message(item.get("quote"), message.content):
                supported.append(item)
                continue
            logger.info(
                "Dropping observation; supporting quote is not in the source message "
                "(workspace_id=%s peer_id=%s message_id=%s)",
                job.workspace_id,
                peer.id,
                message.id,
            )
            quote = item.get("quote")
            logger.debug(
                "Dropped observation content=%r quote=%r",
                str(item.get("content", ""))[:200],
                quote[:200] if isinstance(quote, str) else type(quote),
            )
        if not supported:
            return

        # 4. Embed candidates and deduplicate against existing peer observations
        texts = [str(c["content"]).strip() for c in supported]
        vectors = await self.embeddings.embed_batch(texts)

        created_any = False
        for candidate, text, vector in zip(supported, texts, vectors, strict=True):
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
