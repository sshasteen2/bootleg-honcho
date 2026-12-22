# Bootleg Honcho

A local-first, homemade implementation of [Plastic Labs' Honcho](https://github.com/plastic-labs/honcho) — the memory and user-modeling ("theory of mind") layer for AI agents.

Built with **FastAPI**, **PostgreSQL + pgvector**, **SQLAlchemy 2 (async)**, **Alembic**, and **pluggable LLM/embedding providers** (defaulting to local **Ollama** with **Qwen3 8B** and **nomic-embed-text**).

---

## Core Concepts (Mapped to Honcho)

| Concept | Role in Bootleg Honcho |
| --- | --- |
| **Workspace** | Top-level tenant/app boundary (e.g., `personal-assistant`). |
| **Peer** | Any participant in a conversation — a `user`, `agent`, or `system`. |
| **Session** | A conversation thread within a workspace. |
| **Message** | An utterance sent by a peer inside a session. Ingesting a message enqueues a background deriver job. |
| **Deriver** | Background async worker that embeds messages, asks the LLM to extract atomic **observations** (`explicit`, `deductive`, `inductive`) about the peer who wrote the message, keeps one only when its supporting quote appears in that message, deduplicates near-duplicates by cosine similarity, and refreshes the peer's profile summary. |
| **Representation** | A peer's evolving profile card: synthesized summary + derived observations. |
| **Dialectic Chat** | Natural-language Q&A endpoint (`/peers/{id}/chat`) where an agent asks questions about a peer and gets an answer grounded in retrieved observations and messages. |

---

## Architecture

```mermaid
flowchart LR
    Agent[AI Agent / Client] -->|POST /messages| API[FastAPI Service]
    API -->|store message + enqueue job| PG[(PostgreSQL + pgvector)]
    Worker[Background Deriver Worker] -->|poll pending jobs| PG
    Worker -->|extract observations + summary| LLM[Pluggable LLM<br/>Ollama Qwen3 / OpenAI / Anthropic]
    Worker -->|embed messages & observations| Emb[Pluggable Embeddings<br/>Ollama nomic-embed-text / OpenAI]
    Worker -->|dedup & store vectors| PG
    Agent -->|GET /representation<br/>POST /chat<br/>POST /search| API
    API -->|cosine similarity search| PG
    API -->|grounded synthesis| LLM
```

### Pluggable Storage & Providers

- **Storage (`src/bootleg_honcho/storage/base.py`)**: All persistence and vector search goes through `StorageBackend`. Production uses `PostgresStorageBackend` (asyncpg + pgvector HNSW indexes); tests use `InMemoryStorageBackend` with pure-Python cosine similarity so `pytest` runs offline in milliseconds. A SQLite backend can be added by implementing the same interface.
- **Providers (`src/bootleg_honcho/providers/`)**: `LLMProvider` and `EmbeddingProvider` abstract away the model runtime. Out of the box, Bootleg Honcho supports **Ollama** (default), **OpenAI**, and **Anthropic**.

---

## Quickstart (macOS / Apple Silicon)

### Prerequisites
- Python 3.12+ managed via [`uv`](https://docs.astral.sh/uv/)
- PostgreSQL 18+ with the `pgvector` extension enabled on database `bootleg_honcho`
- [Ollama](https://ollama.com/) running locally with models pulled:

```bash
ollama pull qwen3:8b
ollama pull nomic-embed-text
```

### Setup & Run

```bash
# 1. Install dependencies
uv sync

# 2. Configure environment (defaults work out of the box for local Postgres + Ollama)
cp .env.example .env

# 3. Apply database migrations
uv run alembic upgrade head

# 4. Start the API server (with background deriver enabled)
uv run uvicorn bootleg_honcho.main:app --reload --host 127.0.0.1 --port 8000
```

Interactive OpenAPI docs are available at **http://127.0.0.1:8000/docs**.

Or use the `Makefile` shortcuts:

```bash
make sync
make migrate
make run
make test
make lint
make eval
```

---

## Switching Models & Providers

All model and provider settings live in `.env` (see `.env.example`):

### Try a different local Ollama model (e.g., larger Qwen or Llama)
```bash
ollama pull qwen3:14b
```
Then update `.env`:
```env
LLM_PROVIDER=ollama
OLLAMA_CHAT_MODEL=qwen3:14b
# Keep OLLAMA_THINK=false for fast structured JSON extraction with Qwen3
OLLAMA_THINK=false
```

### Switch to OpenAI
```env
LLM_PROVIDER=openai
EMBEDDING_PROVIDER=openai
OPENAI_API_KEY=sk-...
OPENAI_CHAT_MODEL=gpt-4o-mini
OPENAI_EMBED_MODEL=text-embedding-3-small
EMBEDDING_DIMENSIONS=1536
```
> **Note:** Changing `EMBEDDING_DIMENSIONS` requires updating the pgvector column dimension in an Alembic migration (and re-embedding existing rows).

### Switch to Anthropic Claude (for reasoning) + local Ollama (for embeddings)
```env
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...
ANTHROPIC_CHAT_MODEL=claude-3-5-sonnet-latest
EMBEDDING_PROVIDER=ollama
OLLAMA_EMBED_MODEL=nomic-embed-text
EMBEDDING_DIMENSIONS=768
```

---

## End-to-End `curl` Walkthrough

```bash
BASE="http://127.0.0.1:8000/v1"

# 1. Create a workspace
WS_ID=$(curl -sf -X POST "$BASE/workspaces" \
  -H "Content-Type: application/json" \
  -d '{"name": "demo-app"}' | python3 -c "import sys, json; print(json.load(sys.stdin)['id'])")

# 2. Create a peer (user)
PEER_ID=$(curl -sf -X POST "$BASE/workspaces/$WS_ID/peers" \
  -H "Content-Type: application/json" \
  -d '{"name": "Alex", "role": "user"}' | python3 -c "import sys, json; print(json.load(sys.stdin)['id'])")

# 3. Create a session
SESSION_ID=$(curl -sf -X POST "$BASE/workspaces/$WS_ID/sessions" \
  -H "Content-Type: application/json" \
  -d '{"name": "onboarding"}' | python3 -c "import sys, json; print(json.load(sys.stdin)['id'])")

# 4. Ingest messages
curl -sf -X POST "$BASE/workspaces/$WS_ID/sessions/$SESSION_ID/messages" \
  -H "Content-Type: application/json" \
  -d "{\"peer_id\": \"$PEER_ID\", \"content\": \"Hey! I live in Texas and love hiking in Big Bend on weekends.\"}"

curl -sf -X POST "$BASE/workspaces/$WS_ID/sessions/$SESSION_ID/messages" \
  -H "Content-Type: application/json" \
  -d "{\"peer_id\": \"$PEER_ID\", \"content\": \"I'm also studying data science right now and building AI agent tools.\"}"

# 5. Check background deriver progress until pending == 0
curl -sf "$BASE/workspaces/$WS_ID/deriver/status" | python3 -m json.tool

# 6. Inspect the peer's derived representation (summary + observations)
curl -sf "$BASE/workspaces/$WS_ID/peers/$PEER_ID/representation" | python3 -m json.tool

# 7. Ask the dialectic chat endpoint about the peer
curl -sf -X POST "$BASE/workspaces/$WS_ID/peers/$PEER_ID/chat" \
  -H "Content-Type: application/json" \
  -d '{"query": "What does this user like to do?"}' | python3 -m json.tool

# 8. Semantic search across observations and messages
curl -sf -X POST "$BASE/workspaces/$WS_ID/search" \
  -H "Content-Type: application/json" \
  -d "{\"query\": \"outdoor hobbies\", \"peer_id\": \"$PEER_ID\", \"scope\": \"all\"}" | python3 -m json.tool
```

---

## Testing & Linting

```bash
# Run unit & end-to-end tests (uses in-memory storage + deterministic fake providers)
uv run pytest -v

# Lint with Ruff
uv run ruff check src tests
```

## Evals

`make eval` scores fact extraction, dedup, dialectic chat, and peer summaries
on 19 synthetic conversations. It uses a throwaway in-memory store (Postgres is
not opened) and does not run in CI. Ollama has to be running locally.
Embeddings stay on `nomic-embed-text`. Set the chat models and a separate
judge, then read `eval-results/eval-<timestamp>.json` for every judge verdict.

```bash
uv run python -m bootleg_honcho.evals --list
make eval ARGS="--models qwen3:8b,qwen3.8:27b-q4_K_M --judge-model qwen3:8b"
```

How to read the table, the thresholds, and the update/contradiction baseline
are in [docs/evals.md](docs/evals.md).
