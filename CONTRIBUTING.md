# Contributing

`bootleg-honcho` follows a spec-first, small-PR workflow modeled on how senior engineering teams ship reliable backend services.

## Workflow

1. **Propose before building.** Open a **Design Proposal** issue for new features or architectural changes. State what is **in scope**, what is **not in scope**, and any open questions. Once settled, record durable choices in [docs/decisions.md](docs/decisions.md).
2. **Branch from `main`.** Use short kebab-case branch names (`sqlite-backend`, `api-auth`, `docs-api-spec`).
3. **Keep PRs small and stackable.** For multi-step work, split into reviewable slices (e.g., spec -> migration -> core service -> API/client) and retarget each branch to `main` as the previous one merges.
4. **Open as draft, self-review, then mark ready.**
   - Title format: `Area: concise summary (#issue)` (e.g., `Deriver: add retry with backoff (#4)`).
   - Fill out the PR template with `## What's in this PR` and `## Verification`.
   - Do an adversarial self-review of your own diff before requesting review.
5. **Reviews.** Distinguish blocking issues (`## Must-fix`) from non-blocking suggestions. Only a human merges into `main`.

## Local development

```bash
make sync      # install dependencies with uv
make migrate   # apply Alembic migrations to local Postgres
make run       # start FastAPI dev server on http://127.0.0.1:8000
make lint      # ruff check src tests
make test      # pytest -v (no Postgres or Ollama required)
```
