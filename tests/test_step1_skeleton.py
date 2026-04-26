"""Smoke tests for Step 1 skeleton."""
from __future__ import annotations

from fastapi.testclient import TestClient

from skillsfactory.api.app import create_app
from skillsfactory.config import get_settings


def test_settings_load() -> None:
    s = get_settings()
    assert s.tenant_id == "default"
    assert len(s.categories) == 8, "expected the 8 fixed categories"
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
