"""Smoke tests for Step 1 skeleton."""
from __future__ import annotations

from fastapi.testclient import TestClient

from skillsfactory.api.app import create_app
from skillsfactory.config import get_settings


def test_settings_load() -> None:
    s = get_settings()
    assert s.tenant_id == "default"
    # v2 taxonomy (2026-04-28): L1 收敛到 6 个 canonical 领域；老值仅保留在
    # deprecated_aliases 段里做兼容读迁移。
    assert len(s.categories) == 6, "expected 6 canonical v2 categories"
    canonical_ids = {c["id"] for c in s.categories}
    assert canonical_ids == {
        "devops",
        "data_eng",
        "backend",
        "frontend",
        "ai_agent",
        "security",
    }
    assert s.value_judge.get("enabled") is True


def test_healthz() -> None:
    app = create_app()
    with TestClient(app) as client:
        r = client.get("/healthz")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"


def test_readyz() -> None:
    app = create_app()
    with TestClient(app) as client:
        r = client.get("/readyz")
        # 200 if a local Mongo is running, 503 otherwise — both valid in Step 1.
        assert r.status_code in (200, 503)
        assert "components" in r.json()
