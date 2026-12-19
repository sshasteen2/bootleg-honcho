# Agent guidelines

Instructions for AI coding agents working in `bootleg-honcho`.

## Before writing code

1. Read [docs/README.md](docs/README.md) and [docs/decisions.md](docs/decisions.md) so new work respects existing architectural decisions.
2. **Spec before code.** For anything larger than a small bug fix, agree on the design in an issue or `docs/` first (goal, in-scope / out-of-scope, data model or API contract, open questions).
3. Keep changes focused and incremental. For multi-step features, stack small PRs (spec -> schema migration -> core logic -> API/client) rather than one giant diff.

## Branching, commits, and PRs

- Never commit directly to `main`. Work on a short, descriptive kebab-case branch (e.g., `sqlite-backend`, `api-auth`, `deriver-retries`).
- Use `Area: concise summary (#issue)` for commit subjects and PR titles (e.g., `Storage: add SQLite backend for local tests (#1)`, `Deriver: retry transient provider errors (#4)`).
- Open PRs as **draft** first. Run an adversarial self-review on your own diff (edge cases, failure modes, rollback safety, leaking secrets or stack traces) before marking ready for review.
- Include `## What's in this PR` and `## Verification` (exact commands run and their results) in every PR description.

## Engineering guardrails

- **Schema changes:** Every database change goes through a new Alembic revision in `alembic/versions/`. Never edit an already-merged migration. Verify both `alembic upgrade head` and `alembic downgrade` cleanly.
- **No external services required for unit tests:** Keep unit tests fast and deterministic using the in-memory storage backend and fake LLM/embedding providers.
- **Secrets:** Never commit `.env`, API keys, or local database dumps. Update `.env.example` whenever adding a new setting in `src/bootleg_honcho/config.py`.
- **Verification before marking ready:**
  ```bash
  make lint
  make test
  ```
  Both must pass cleanly with zero warnings or skipped failures.
