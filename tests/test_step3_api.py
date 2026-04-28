"""Step 3: API route wiring tests.

These tests verify that the HTTP surface is correctly mounted and that
request validation / category enforcement behave as expected. They do NOT
require MongoDB — endpoints that hit the store are either stubbed or
return 503 cleanly when Mongo is down.
"""
from __future__ import annotations

from fastapi.testclient import TestClient

from skillsfactory.api.app import create_app


def test_skills_get_stub_returns_empty_list() -> None:
    app = create_app()
    with TestClient(app) as client:
        r = client.get("/v1/skills", params={"query": "docker permission", "n": 3})
        # Step 5: real Retriever may 503 without embedding service / Mongo.
        assert r.status_code in (200, 503)
        if r.status_code == 200:
            body = r.json()
            assert body["mode"] == "top_n"
            assert isinstance(body["results"], list)
            assert "latency_ms" in body


def test_skills_get_rejects_unknown_category() -> None:
    app = create_app()
    with TestClient(app) as client:
        r = client.get(
            "/v1/skills",
            params={"query": "foo", "category": "nonsense_cat"},
        )
        assert r.status_code == 400
        assert "unknown category" in r.json()["detail"]


def test_skills_get_accepts_known_category() -> None:
    app = create_app()
    with TestClient(app) as client:
        r = client.get(
            "/v1/skills",
            params={"query": "foo bar", "category": "devops"},
        )
        # Step 5: Retriever is live — it may return 200 (empty, embeddings OK)
        # or 503 (no embedding service / Mongo down) — both are healthy shapes.
        assert r.status_code in (200, 503)


def test_skills_create_rejects_bad_name() -> None:
    app = create_app()
    with TestClient(app) as client:
        # uppercase name should fail the ^[a-z0-9\-]+$ pattern
        r = client.post(
            "/v1/skills",
            json={
                "name": "BadName",
                "description": "whatever, long enough",
                "category": "devops",
                "skill_md": "# heading\n\nbody that is long enough",
            },
        )
        assert r.status_code == 422


def test_skills_create_with_valid_payload_creates_or_503() -> None:
    """Step 5: create is live. Without Mongo the service returns 503.

    With Mongo up the skill is persisted and we get 201 + a body that
    echoes the canonical id.
    """
    app = create_app()
    with TestClient(app) as client:
        r = client.post(
            "/v1/skills",
            json={
                "name": "fix-docker-permission",
                "description": "Fix docker volume permission issues.",
                "category": "devops",
                "tags": ["docker", "permission"],
                "skill_md": "# Fix docker permission\n\nSteps: ...",
            },
        )
        assert r.status_code in (201, 503)
        if r.status_code == 201:
            body = r.json()
            assert body["version"] == 1
            assert body["skill_id"].startswith("fix-docker-permission")
            assert body["category"] == "devops"


def test_skills_report_usage_requires_reason_on_failure() -> None:
    app = create_app()
    with TestClient(app) as client:
        r = client.post(
            "/v1/skills/fake-id/report_usage",
            json={"skill_id": "fake-id", "success": False},
        )
        assert r.status_code == 400
        assert "failure_reason_type" in r.json()["detail"]


def test_skills_report_usage_happy_path() -> None:
    """Step 5: real service. fake-id doesn't exist so we expect 404,
    or 503 when Mongo is not available."""
    app = create_app()
    with TestClient(app) as client:
        r = client.post(
            "/v1/skills/fake-id/report_usage",
            json={"skill_id": "fake-id", "success": True, "agent_id": "test"},
        )
        assert r.status_code in (200, 404, 503)
        if r.status_code == 200:
            assert r.json()["accepted"] is True


def test_skills_report_usage_id_mismatch() -> None:
    app = create_app()
    with TestClient(app) as client:
        r = client.post(
            "/v1/skills/a/report_usage",
            json={"skill_id": "b", "success": True},
        )
        assert r.status_code == 400


def test_admin_config_hides_mongo_credentials() -> None:
    app = create_app()
    with TestClient(app) as client:
        r = client.get("/v1/admin/config")
        assert r.status_code == 200
        body = r.json()
        assert "categories" in body
        assert len(body["categories"]) == 6  # v2 taxonomy: 6 canonical L1 values
        # No raw credentials should leak
        assert "password" not in body["mongo"]["uri"].lower()


def test_admin_stats_gracefully_503_without_mongo_or_returns_200() -> None:
    """stats() is fine either way — structural smoke test only."""
    app = create_app()
    with TestClient(app) as client:
        r = client.get("/v1/admin/stats")
        assert r.status_code in (200, 503)
        if r.status_code == 200:
            body = r.json()
            assert "skills_latest" in body
            assert "faiss_vectors" in body


def test_event_ingest_rejects_unknown_type() -> None:
    app = create_app()
    with TestClient(app) as client:
        r = client.post(
            "/v1/events",
            json={
                "session_id": "s1",
                "event_type": "totally_unknown",
            },
        )
        assert r.status_code == 422


def test_event_ingest_returns_202_or_503() -> None:
    """Accepts when Mongo is up, 503 otherwise — both valid at this stage."""
    app = create_app()
    with TestClient(app) as client:
        r = client.post(
            "/v1/events",
            json={
                "session_id": "sess-xyz",
                "event_type": "tool_call",
                "agent_id": "agent-a",
                "payload": {"tool": "ls", "args": {}},
            },
        )
        assert r.status_code in (202, 503)
        if r.status_code == 202:
            body = r.json()
            assert body["accepted"] is True
            assert body["event_id"]


def test_openapi_lists_all_routes() -> None:
    app = create_app()
    with TestClient(app) as client:
        spec = client.get("/openapi.json").json()
        paths = set(spec["paths"].keys())
        assert "/v1/skills" in paths
        assert "/v1/skills/{skill_id}" in paths
        assert "/v1/skills/{skill_id}/patch" in paths
        assert "/v1/skills/{skill_id}/report_usage" in paths
        assert "/v1/events" in paths
        assert "/v1/admin/config" in paths
