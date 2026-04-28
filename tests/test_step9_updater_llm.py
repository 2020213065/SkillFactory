"""Step 9 round-2 tests: real LLM path with an HTTP mock.

We don't hit Kimi for real. Instead we swap ``httpx.AsyncClient`` with
one built on top of :class:`httpx.MockTransport` so the planner exercises
the same code path (serialise → POST → parse JSON → build plan) that
production will.

Cases
-----
1. Split happy path: a single POST returns a well-formed JSON body with
   two children; we get back a validated :class:`SplitPlan`.
2. Split HTTP error: Kimi returns 500; planner raises
   :class:`PlannerUnavailable`.
3. Split garbage response: Kimi returns 200 but the assistant message is
   not JSON; planner raises :class:`PlannerUnavailable`.
4. Merge happy path: planner composes winner+loser into a new
   :class:`MergePlan`, keeping winner's category and version tokens.
5. Merge HTTP error: 503 → :class:`PlannerUnavailable`.
6. Merge schema miss: JSON parses but ``body`` is too short; surfaces as
   :class:`PlanValidationError` (agent treats as skip).
"""
from __future__ import annotations

import json
from typing import Any, Callable

import httpx
import pytest

from skillsfactory.core.lifecycle.updater.merge_planner import MergePlanner
from skillsfactory.core.lifecycle.updater.plans import PlanValidationError
from skillsfactory.core.lifecycle.updater.split_planner import (
    PlannerUnavailable,
    SplitPlanner,
)
from skillsfactory.models import Skill
from skillsfactory.models.common import SkillCategory


# --------------------------------------------------------------- helpers


def _make_skill(
    skill_id: str = "parent-skill",
    *,
    name: str = "parent-skill",
    category: SkillCategory = SkillCategory.devops,
    version: int = 3,
    skill_md: str | None = None,
) -> Skill:
    return Skill(
        skill_id=skill_id,
        version=version,
        is_latest=True,
        name=name,
        description="a skill used as a fixture for the planner http test",
        category=category,
        tags=["fixture"],
        skill_md=skill_md
        or "# fixture\n\n## Steps\n- do a\n- do b\n- do c\n- do d\n",
    )


def _chat_response(content: str) -> dict[str, Any]:
    """Shape of a Kimi /chat/completions reply."""
    return {
        "id": "mock-cmpl",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }


def _patch_http(
    monkeypatch: pytest.MonkeyPatch, handler: Callable[[httpx.Request], httpx.Response]
) -> list[httpx.Request]:
    """Swap ``httpx.AsyncClient`` so every request flows through ``handler``.

    Returns a list that the test can inspect to assert on the outbound
    request count / body.
    """
    captured: list[httpx.Request] = []

    def _capturing(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return handler(request)

    transport = httpx.MockTransport(_capturing)
    real_cls = httpx.AsyncClient

    class _PatchedClient(real_cls):  # type: ignore[misc,valid-type]
        def __init__(self, *a: Any, **kw: Any) -> None:
            kw.setdefault("transport", transport)
            super().__init__(*a, **kw)

    monkeypatch.setattr(httpx, "AsyncClient", _PatchedClient)
    return captured


# ======================================================= SplitPlanner tests


@pytest.mark.asyncio
async def test_split_planner_happy_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = {
        "children": [
            {
                "name": "Child One",  # will be slugified
                "description": "the first half of the split parent content",
                "tags": ["DevOps", "split"],
                "body": (
                    "# child-one\n\n## Steps\n- step 1\n- step 2\n- step 3\n"
                ),
            },
            {
                "name": "child-two",
                "description": "the second half of the split parent content",
                "tags": ["split"],
                "body": (
                    "# child-two\n\n## Steps\n- step a\n- step b\n- step c\n"
                ),
            },
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/chat/completions")
        return httpx.Response(200, json=_chat_response(json.dumps(payload)))

    calls = _patch_http(monkeypatch, handler)

    planner = SplitPlanner(api_key="sk-test", api_base="https://api.example.com/v1")
    plan = await planner.plan(_make_skill())

    assert plan.parent_skill_id == "parent-skill"
    assert plan.parent_version == 3
    assert len(plan.children) == 2
    assert plan.children[0].name == "child-one"  # slugified from "Child One"
    # Category inherited from parent, not chosen by LLM.
    assert plan.children[0].category == SkillCategory.devops
    # tags lowercased, deduped.
    assert plan.children[0].tags == ["devops", "split"]
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_split_planner_http_500_raises_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="kimi had a bad day")

    _patch_http(monkeypatch, handler)

    planner = SplitPlanner(api_key="sk-test", api_base="https://api.example.com/v1")
    with pytest.raises(PlannerUnavailable):
        await planner.plan(_make_skill())


@pytest.mark.asyncio
async def test_split_planner_garbage_response_raises_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        # 200 OK but the assistant message is not JSON-parseable.
        return httpx.Response(
            200, json=_chat_response("not JSON, just a friendly apology")
        )

    _patch_http(monkeypatch, handler)

    planner = SplitPlanner(api_key="sk-test", api_base="https://api.example.com/v1")
    with pytest.raises(PlannerUnavailable):
        await planner.plan(_make_skill())


@pytest.mark.asyncio
async def test_split_planner_no_api_key_raises_unavailable() -> None:
    """No HTTP at all when the key is missing — bailout happens up-front."""
    planner = SplitPlanner(api_key="", api_base="https://api.example.com/v1")
    with pytest.raises(PlannerUnavailable):
        await planner.plan(_make_skill())


# ======================================================= MergePlanner tests


def _merge_fixture() -> tuple[Skill, Skill, dict[str, Any]]:
    winner = _make_skill(
        "winner-skill",
        name="winner-skill",
        version=2,
        skill_md="# winner\n\n## Steps\n- w1\n- w2\n- w3\n",
    )
    loser = _make_skill(
        "loser-skill",
        name="loser-skill",
        version=1,
        skill_md="# loser\n\n## Steps\n- l1\n- l2\n- l3\n",
    )
    report = {
        "_id": "winner-skill::loser-skill",
        "a": "winner-skill",
        "b": "loser-skill",
        "score": 0.91,
        "threshold": 0.85,
        "resolved": False,
    }
    return winner, loser, report


@pytest.mark.asyncio
async def test_merge_planner_happy_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    merged_body = (
        "# merged-skill\n\n## Steps\n"
        "- combined step one\n- combined step two\n- combined step three\n"
        "- loser-only step carried over\n"
    )
    payload = {
        "name": "merged-skill",
        "description": "合并后的技能，覆盖 winner 与 loser 的全部关键步骤",
        "tags": ["MERGED", "devops"],
        "body": merged_body,
    }

    def handler(request: httpx.Request) -> httpx.Response:
        # Sanity: request body should be JSON with the Kimi schema.
        outbound = json.loads(request.content)
        assert outbound["model"].startswith("moonshot-")
        assert outbound["messages"][0]["role"] == "system"
        return httpx.Response(200, json=_chat_response(json.dumps(payload)))

    _patch_http(monkeypatch, handler)

    winner, loser, report = _merge_fixture()
    planner = MergePlanner(api_key="sk-test", api_base="https://api.example.com/v1")
    plan = await planner.plan(winner, loser, report)

    assert plan.winner_id == "winner-skill"
    assert plan.loser_id == "loser-skill"
    assert plan.winner_version == 2 and plan.loser_version == 1
    assert plan.merged_name == "merged-skill"
    assert plan.merged_category == SkillCategory.devops  # inherited from winner
    assert plan.merged_tags == ["merged", "devops"]  # lowercased, kept order
    assert plan.merged_skill_md == merged_body.strip()
    assert plan.report_id == report["_id"]


@pytest.mark.asyncio
async def test_merge_planner_http_503_raises_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="maintenance window")

    _patch_http(monkeypatch, handler)

    winner, loser, report = _merge_fixture()
    planner = MergePlanner(api_key="sk-test", api_base="https://api.example.com/v1")
    with pytest.raises(PlannerUnavailable):
        await planner.plan(winner, loser, report)


@pytest.mark.asyncio
async def test_merge_planner_schema_miss_raises_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # JSON is valid and the required keys are present, but ``body`` is
    # too short to survive ``MergePlan.validate``. We want this to surface
    # as PlanValidationError — agent catches *both* that and
    # PlannerUnavailable, but keeping the types distinct helps ops
    # triage the two failure classes separately.
    payload = {
        "name": "too-small",
        "description": "description long enough to pass",
        "tags": ["x"],
        "body": "short",
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_chat_response(json.dumps(payload)))

    _patch_http(monkeypatch, handler)

    winner, loser, report = _merge_fixture()
    planner = MergePlanner(api_key="sk-test", api_base="https://api.example.com/v1")
    with pytest.raises(PlanValidationError):
        await planner.plan(winner, loser, report)
