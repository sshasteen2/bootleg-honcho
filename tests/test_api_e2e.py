"""Happy-path end-to-end tests for Bootleg Honcho."""

import httpx


async def test_health(client: httpx.AsyncClient) -> None:
    resp = await client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["llm_provider"] == "ollama"


async def test_full_memory_lifecycle(client: httpx.AsyncClient) -> None:
    # 1. Create workspace
    ws_resp = await client.post("/v1/workspaces", json={"name": "personal-assistant"})
    assert ws_resp.status_code == 201
    ws_id = ws_resp.json()["id"]

    # 2. Create peer (user) and session
    peer_resp = await client.post(
        f"/v1/workspaces/{ws_id}/peers",
        json={"name": "Stephanie", "role": "user"},
    )
    assert peer_resp.status_code == 201
    peer_id = peer_resp.json()["id"]

    sess_resp = await client.post(
        f"/v1/workspaces/{ws_id}/sessions",
        json={"name": "intro-chat"},
    )
    assert sess_resp.status_code == 201
    sess_id = sess_resp.json()["id"]

    # 3. Post messages (including a near-duplicate about hiking to test deduplication)
    messages = [
        "Hi! I live in Texas and I love hiking on weekends.",
        "I am currently learning data science.",
        "Going hiking again this weekend, I really love hiking!",
    ]
    for content in messages:
        msg_resp = await client.post(
            f"/v1/workspaces/{ws_id}/sessions/{sess_id}/messages",
            json={"peer_id": peer_id, "content": content},
        )
        assert msg_resp.status_code == 201

    # 4. Run deriver deterministically to drain queued jobs
    deriver = client.app.state.deriver  # type: ignore[attr-defined]
    processed = await deriver.process_once()
    assert processed == 3

    status_resp = await client.get(f"/v1/workspaces/{ws_id}/deriver/status")
    assert status_resp.status_code == 200
    assert status_resp.json() == {
        "pending": 0,
        "processing": 0,
        "completed": 3,
        "failed": 0,
    }

    # 5. Inspect peer representation (deduplicated: 3 unique facts, not 4)
    rep_resp = await client.get(f"/v1/workspaces/{ws_id}/peers/{peer_id}/representation")
    assert rep_resp.status_code == 200
    rep = rep_resp.json()
    assert rep["observation_count"] == 3
    assert "hiking" in rep["summary"].lower()
    assert "texas" in rep["summary"].lower()

    # 6. Ask the dialectic chat endpoint
    chat_resp = await client.post(
        f"/v1/workspaces/{ws_id}/peers/{peer_id}/chat",
        json={"query": "What does this user like to do?"},
    )
    assert chat_resp.status_code == 200
    chat = chat_resp.json()
    assert "hiking" in chat["answer"].lower()
    assert len(chat["observations"]) >= 1
    assert len(chat["messages"]) >= 1

    # 7. Semantic search over observations and messages
    search_resp = await client.post(
        f"/v1/workspaces/{ws_id}/search",
        json={"query": "hiking outdoors", "scope": "all", "peer_id": peer_id, "limit": 5},
    )
    assert search_resp.status_code == 200
    search = search_resp.json()
    assert len(search["observations"]) >= 1
    assert len(search["messages"]) >= 1
    assert "hiking" in search["observations"][0]["observation"]["content"].lower()
