"""Step 7 — CreatorAgent unit tests.

We monkeypatch ``httpx.AsyncClient`` so the tests never hit the network.
Covered:

* LLM happy path: valid JSON → CreatorDraft passes Skill model constraints
* LLM returns fenced ```json``` → extractor still parses it
* LLM HTTP 4xx → fallback template; draft is still valid
* LLM returns malformed JSON → fallback template
* LLM returns JSON with too-short body → fallback template
* No api_key → fallback template (no network call attempted)
* Fallback template content sanity: has '## Steps', uses top keywords, category
  survives via cluster_id, unknown cluster_id → troubleshooting
"""
from __future__ import annotations

import json
from typing import Any

import pytest

from skillsfactory.core.trigger import Cluster, CreatorAgent
from skillsfactory.models import SkillCreateRequest
from skillsfactory.models.common import SkillCategory


# --------------------------------------------------------------------- helpers


def _cluster(cid: str = "devops", rows: list[dict[str, Any]] | None = None) -> Cluster:
    rows = rows or [
        {
            "_id": "e1",
            "cluster_id": cid,
            "payload": {
                "text": "fix docker permission denied on shared volume",
                "tool_calls": [{"name": "docker"}, {"name": "chown"}],
            },
            "eval_report": {"verdict": "candidate", "total_score": 5.5},
        },
        {
            "_id": "e2",
            "cluster_id": cid,
            "payload": {
                "text": "docker volume fails with eacces when bind-mounting",
                "tool_calls": [{"name": "docker"}, {"name": "ls"}],
            },
            "eval_report": {"verdict": "candidate", "total_score": 5.1},
        },
        {
            "_id": "e3",
            "cluster_id": cid,
            "payload": {
                "text": "set correct uid on docker mount target to fix permission",
                "tool_calls": [{"name": "docker"}, {"name": "id"}],
            },
            "eval_report": {"verdict": "candidate", "total_score": 6.2},
        },
    ]
    return Cluster(cluster_id=cid, candidates=rows)


class _FakeResp:
    def __init__(self, status_code: int, body: dict[str, Any] | str) -> None:
        self.status_code = status_code
        self._body = body

    def json(self) -> Any:
        if isinstance(self._body, str):
            return json.loads(self._body)
        return self._body

    @property
    def text(self) -> str:
        return self._body if isinstance(self._body, str) else json.dumps(self._body)


class _FakeAsyncClient:
    def __init__(self, resp: _FakeResp, *args: Any, **kwargs: Any) -> None:
        self._resp = resp

    async def __aenter__(self) -> "_FakeAsyncClient":
        return self

    async def __aexit__(self, *a: Any) -> None:
        return None

    async def post(self, *a: Any, **kw: Any) -> _FakeResp:
        return self._resp


def _install_fake_httpx(monkeypatch: pytest.MonkeyPatch, resp: _FakeResp) -> None:
    import skillsfactory.core.trigger.creator as creator_mod

    def _factory(*args: Any, **kwargs: Any) -> _FakeAsyncClient:
        return _FakeAsyncClient(resp)

    monkeypatch.setattr(creator_mod.httpx, "AsyncClient", _factory)


def _agent(**overrides: Any) -> CreatorAgent:
    defaults = {
        "api_key": "sk-test",
        "api_base": "https://api.example.com/v1",
        "model": "moonshot-v1-8k",
    }
    defaults.update(overrides)
    return CreatorAgent(**defaults)


def _llm_resp(content: str) -> _FakeResp:
    return _FakeResp(200, {"choices": [{"message": {"content": content}}]})


# ---------------------------------------------------------------------- tests


@pytest.mark.asyncio
async def test_llm_happy_path_returns_valid_draft(monkeypatch) -> None:
    obj = {
        "name": "Fix Docker Volume Permission",
        "description": "解决 docker 挂载卷出现 permission denied 的通用流程，含 chown/uid 对齐与重启。",
        "tags": ["docker", "permission", "volume"],
        "body": (
            "# Fix docker volume permission\n\n"
            "## Steps\n"
            "1. 用 `id` 查询宿主机 uid/gid。\n"
            "2. `sudo chown -R $UID:$GID ./data`。\n"
            "3. 重启容器：`docker compose restart`。\n\n"
            "## Notes\n- 适用于 bind mount，不适用于 named volume。"
        ),
    }
    _install_fake_httpx(monkeypatch, _llm_resp(json.dumps(obj, ensure_ascii=False)))
    draft = await _agent().draft(_cluster())
    assert draft.llm_used is True
    assert draft.category is SkillCategory.devops
    assert draft.name == "fix-docker-volume-permission"
    assert "## Steps" in draft.skill_md
    assert len(draft.tags) == 3
    # Exercise the real Skill create schema — the draft must survive it.
    SkillCreateRequest(
        name=draft.name,
        description=draft.description,
        category=draft.category,
        tags=draft.tags,
        skill_md=draft.skill_md,
    )


@pytest.mark.asyncio
async def test_llm_fenced_json_is_parsed(monkeypatch) -> None:
    obj = {
        "name": "docker-cleanup",
        "description": "定期清理无引用的 docker 镜像/卷/网络，释放磁盘。",
        "tags": ["docker", "cleanup"],
        "body": "# docker cleanup\n\n## Steps\n1. `docker system prune -af`\n2. `docker volume prune -f`",
    }
    fenced = "```json\n" + json.dumps(obj, ensure_ascii=False) + "\n```"
    _install_fake_httpx(monkeypatch, _llm_resp(fenced))
    draft = await _agent().draft(_cluster())
    assert draft.llm_used is True
    assert draft.name == "docker-cleanup"


@pytest.mark.asyncio
async def test_llm_http_error_falls_back_to_template(monkeypatch) -> None:
    _install_fake_httpx(monkeypatch, _FakeResp(429, "rate limit"))
    draft = await _agent().draft(_cluster())
    assert draft.llm_used is False
    assert "## Steps" in draft.skill_md
    assert draft.category is SkillCategory.devops
    assert len(draft.skill_md) >= 100


@pytest.mark.asyncio
async def test_llm_malformed_json_falls_back(monkeypatch) -> None:
    _install_fake_httpx(monkeypatch, _llm_resp("not even close to json"))
    draft = await _agent().draft(_cluster())
    assert draft.llm_used is False
    assert draft.category is SkillCategory.devops


@pytest.mark.asyncio
async def test_llm_too_short_body_falls_back(monkeypatch) -> None:
    obj = {
        "name": "too-short",
        "description": "描述够长但 body 太短会被拒绝回退模板。",
        "tags": ["tag"],
        "body": "tiny",  # < 20 chars → rejected
    }
    _install_fake_httpx(monkeypatch, _llm_resp(json.dumps(obj, ensure_ascii=False)))
    draft = await _agent().draft(_cluster())
    assert draft.llm_used is False


@pytest.mark.asyncio
async def test_no_api_key_goes_straight_to_template() -> None:
    # No monkeypatch = no network call expected.
    draft = await _agent(api_key="").draft(_cluster())
    assert draft.llm_used is False
    assert draft.category is SkillCategory.devops
    # Draft must still be a valid SkillCreateRequest payload.
    SkillCreateRequest(
        name=draft.name,
        description=draft.description,
        category=draft.category,
        tags=draft.tags or ["devops"],
        skill_md=draft.skill_md,
    )


@pytest.mark.asyncio
async def test_unknown_cluster_id_maps_to_backend_default() -> None:
    # v2 taxonomy: `troubleshooting` is no longer a category — it's an
    # orthogonal SkillType. Unknown cluster ids therefore fall back to
    # the v2 "general-purpose" canonical default, `backend`.
    draft = await _agent(api_key="").draft(_cluster(cid="not-a-category"))
    assert draft.category is SkillCategory.backend


@pytest.mark.asyncio
async def test_cluster_id_troubleshooting_maps_to_skill_type() -> None:
    # Historically ``cid="troubleshooting"`` set category=troubleshooting.
    # Under v2 the category falls to ``backend`` (via the deprecated alias
    # map) and the "action facet" is captured on :class:`SkillType`.
    from skillsfactory.models.common import SkillType

    draft = await _agent(api_key="").draft(_cluster(cid="troubleshooting"))
    assert draft.category is SkillCategory.backend
    assert draft.skill_type is SkillType.troubleshooting


@pytest.mark.asyncio
async def test_fallback_template_uses_top_keywords() -> None:
    draft = await _agent(api_key="").draft(_cluster())
    # "docker" appears in every payload → must show up in body or tags.
    lowered = draft.skill_md.lower()
    assert "docker" in lowered or "docker" in draft.tags
