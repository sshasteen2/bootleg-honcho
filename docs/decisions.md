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
