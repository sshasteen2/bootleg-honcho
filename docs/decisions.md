# Decisions

Agreed architectural decisions for Bootleg Honcho, newest section last. Each
entry links to the issue or PR where it was settled (once tracked on GitHub).
To change a decision, open an issue or PR and update this file when agreed.

## 2026-12-19: v1 architecture and stack

**Goal.** Build a self-hosted, open-source memory and user-modeling layer for AI
agents inspired by Plastic Labs' Honcho -- practical enough for daily use across
personal bots and clean enough to serve as a portfolio reference.

**PostgreSQL 18 + pgvector as the primary store, behind a swappable storage layer.**
- Postgres + pgvector handles concurrent multi-agent writes and native vector
  similarity search in production.
- Storage access sits behind an async repository abstraction so unit tests run
  against an in-memory backend with zero external services, and a SQLite backend
  can be added later for single-file local use.

**Pluggable LLM and embedding providers, defaulting to local Ollama.**
- Default local stack: `qwen3:8b` for chat/reasoning (`OLLAMA_THINK=false` for
  fast, structured JSON extraction) and `nomic-embed-text` (768 dims) for
  embeddings.
- OpenAI and Anthropic providers are wired behind the same interfaces and
  selectable via `.env` without code changes.

**Asynchronous background deriver.**
- Ingesting messages stays fast; a background worker batches unprocessed
  messages, extracts atomic user facts via the configured LLM, embeds them, and
  deduplicates against existing facts using cosine similarity
  (`DERIVER_DEDUP_THRESHOLD=0.88`).
- Peer representations and dialectic chat (`/chat`) query these derived facts
  plus semantic search.

**Migrations via Alembic.**
- Schema evolution is tracked explicitly in `alembic/versions/` rather than
  implicit `create_all` calls in production, so upgrades and rollbacks are
  testable in CI against a real Postgres + pgvector container.

**Spec before code, draft-first PRs.**
- Follow the same engineering discipline used in `agent-relay-control-plane`:
  design issues with explicit in-scope / out-of-scope boundaries, small stacked
  draft PRs, adversarial self-reviews, and local verification evidence on every
  PR.

## 2026-12-22: Observation attribution and quote check

**Goal.** An observation extracted from a message describes the peer who wrote
that message, and it is stored only when a quote from the message supports it.
Agreed while implementing #12.

**One extraction prompt for every peer role.**
- User and agent peers share the same prompt. An assistant message is about the
  assistant, including when the assistant is talking about the user.
- When a peer describes someone else, the observation records what this peer
  said or knows. It does not copy the other person's traits onto this peer.
- A joke, sarcastic aside, or one-off remark is not a lasting trait. That rule
  lives in the prompt. There is no separate joke classifier.

**Hard quote filter. Quotes are not stored.**
- Each observation comes back with a supporting quote. The deriver drops the
  observation when that quote is not a contiguous token span of the source
  message. A missing quote is dropped, not given a lower confidence.
- Comparison ignores case, curly quotes, apostrophes, whitespace, and
  punctuation, then requires the same tokens in order. A quote with fewer than
  three alphanumeric characters is dropped. The check uses only the message
  being extracted, not the context window.
- The quote is not a column. Already-stored observations are left as they are.

## 2026-12-22: Local memory and chat evals

**Goal.** Compare chat models on fact extraction, deduplication, dialectic
answers, and peer summaries without putting model calls in CI. Agreed while
implementing #6.

**Score with embeddings and a separate judge.**
- The embedding model (local `nomic-embed-text` by default) matches extracted
  observations to short expected facts and scores short chat answers, including
  "I don't know."
- A local LLM judge scores inferences, reworded answers, and summary checks.
  The judge model is configured separately from the model under test. Every
  verdict is saved with the candidate and the reasoning.
- Fact match cutoff defaults to 0.75, under the deriver's 0.88 dedup cutoff.
  Answer match cutoff defaults to 0.70. Dedup copies use the deriver cutoff.

**Throwaway in-memory store.**
- Each model run builds a new `InMemoryStorageBackend` and drops it at the end.
  The production deriver, dialectic service, and representation service run on
  that store. Postgres is not opened, so evals cannot touch real memory.
- `make eval` is local only. CI stays on `make lint` and `make test`.

**Updates stay a baseline until #16.**
- Knowledge updates and contradictions are reported, not failed, because
  nothing marks an observation superseded yet.
- Expected facts already carry `status` and `superseded_by`. Flipping
  `score_mode` from `baseline` to `scored` is how #16 turns them into checks
  without rewriting the conversations.

Details and the command to run on a laptop are in [evals.md](evals.md).
