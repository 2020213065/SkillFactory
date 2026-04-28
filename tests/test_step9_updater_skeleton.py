"""Step 9: Updater Agent — skeleton + service helpers.

Round 1 scope (see design doc): we test the *plumbing* that round 2's
real LLM planner will plug into. Specifically:

Service helpers
---------------
1. ``deprecate`` flips status, is idempotent, respects expected_version.
2. ``add_redirect`` is idempotent on identical targets and refuses
   conflicting ones.

Agent skeleton
--------------
3. Disabled agent is a no-op.
4. With the real planners (stubs that raise ``PlannerUnavailable``)
   the agent reports ``skipped: planner_unavailable`` for each flagged
   skill / dedup report and *does not* touch them.
5. Injecting an override planner drives a full split: N children
   created, parent deprecated.
6. Merge winner selection: higher call_count wins; ties go to the
   lexicographically smaller id.
7. A successful merge deprecates the loser, updates winner content,
   registers a redirect, marks the report resolved.
8. Merge is skipped (but report kept) when the similarity score is
   below the configured floor.
"""
from __future__ import annotations

import pytest

from skillsfactory.core.lifecycle.service import (
    OptimisticLockError,
    SkillService,
)
from skillsfactory.core.lifecycle.updater import (
    ChildSkillDraft,
    MergePlan,
    MergePlanner,
    SplitPlan,
    SplitPlanner,
    UpdaterAgent,
)
from skillsfactory.models import (
    SkillCategory,
    SkillCreateRequest,
    SkillStatus,
)
from tests.fake_mongo import FakeContainer


# ----------------------------------------------------------- small helpers


def _body(prefix: str) -> str:
    """Return a SKILL.md body that satisfies the length validator."""
    return f"# {prefix}\n\n## Steps\n- step one\n- step two\n- step three\n"


async def _create(service: SkillService, name: str) -> str:
    req = SkillCreateRequest(
        name=name,
        description=f"description for {name} that is long enough",
        category=SkillCategory.devops,
        tags=["a", "b"],
        skill_md=_body(name),
    )
    s = await service.create(req, created_by="test")
    return s.skill_id


# ================================================================== service


@pytest.mark.asyncio
async def test_deprecate_sets_status_and_supersedes() -> None:
    container = FakeContainer()
    service = SkillService(container)
    sid = await _create(service, "orig-skill")

    result = await service.deprecate(
        sid,
        reason="merged",
        expected_version=1,
        superseded_by=["winner-skill"],
    )

    assert result.status == SkillStatus.deprecated.value
    # Skill.supersedes is a single str slot — we stash the first winner.
    assert result.supersedes == "winner-skill"
    # Mongo reflects the same thing.
    doc = await container.mongo.collection(container.mongo.C_SKILLS).find_one(
        {"skill_id": sid, "version": 1}
    )
    assert doc is not None and doc["status"] == SkillStatus.deprecated.value


@pytest.mark.asyncio
async def test_deprecate_is_idempotent() -> None:
    container = FakeContainer()
    service = SkillService(container)
    sid = await _create(service, "orig-skill")

    await service.deprecate(
        sid, reason="merged", expected_version=1, superseded_by=["winner"]
    )
    # Second call must not raise and must not overwrite the first winner.
    result = await service.deprecate(
        sid, reason="merged", expected_version=1, superseded_by=["other"]
    )
    assert result.status == SkillStatus.deprecated.value
    assert result.supersedes == "winner"


@pytest.mark.asyncio
async def test_deprecate_rejects_stale_expected_version() -> None:
    container = FakeContainer()
    service = SkillService(container)
    sid = await _create(service, "orig-skill")

    with pytest.raises(OptimisticLockError):
        await service.deprecate(
            sid, reason="merged", expected_version=99, superseded_by=["w"]
        )


@pytest.mark.asyncio
async def test_add_redirect_is_idempotent_and_guards_conflict() -> None:
    container = FakeContainer()
    service = SkillService(container)

    # First insert wins.
    inserted = await service.add_redirect("a", "b", reason="merged")
    assert inserted is True

    # Same (from, to) → False, no error.
    again = await service.add_redirect("a", "b", reason="merged")
    assert again is False

    # Different target on the same source → hard error.
    with pytest.raises(OptimisticLockError):
        await service.add_redirect("a", "c")


# ================================================================= splits


@pytest.mark.asyncio
async def test_updater_disabled_noop() -> None:
    container = FakeContainer({"updater": {"enabled": False}})
    agent = UpdaterAgent(container)
    report = await agent.run_once()
    assert report == {
        "skipped": "disabled",
        "splits": {"scanned": 0, "done": [], "skipped": []},
        "merges": {"scanned": 0, "done": [], "skipped": []},
    }


@pytest.mark.asyncio
async def test_updater_skips_when_split_planner_unavailable() -> None:
    container = FakeContainer()
    service = SkillService(container)
    sid = await _create(service, "too-big")

    # Flip the skill to needs_split directly (SizeMonitor already does this).
    await container.mongo.collection(container.mongo.C_SKILLS).update_one(
        {"skill_id": sid, "is_latest": True},
        {"$set": {"status": SkillStatus.needs_split.value}},
    )

    agent = UpdaterAgent(
        container,
        # Explicit empty key → default _call_llm raises PlannerUnavailable
        # without making an HTTP call, even if the ambient .env has a real
        # key set. This is the round-1 contract we want to preserve.
        split_planner=SplitPlanner(api_key=""),
        merge_planner=MergePlanner(api_key=""),
    )
    report = await agent.run_once()

    assert report["splits"]["scanned"] == 1
    assert report["splits"]["done"] == []
    assert report["splits"]["skipped"] == [
        {"skill_id": sid, "reason": "planner_unavailable"}
    ]
    # Original skill remains needs_split — agent didn't touch it.
    doc = await container.mongo.collection(container.mongo.C_SKILLS).find_one(
        {"skill_id": sid, "is_latest": True}
    )
    assert doc is not None and doc["status"] == SkillStatus.needs_split.value


@pytest.mark.asyncio
async def test_updater_split_with_injected_planner() -> None:
    container = FakeContainer()
    service = SkillService(container)
    sid = await _create(service, "too-big")
    await container.mongo.collection(container.mongo.C_SKILLS).update_one(
        {"skill_id": sid, "is_latest": True},
        {"$set": {"status": SkillStatus.needs_split.value}},
    )

    agent = UpdaterAgent(container)

    async def fake_split(parent):
        return SplitPlan(
            parent_skill_id=parent.skill_id,
            parent_version=parent.version,
            children=[
                ChildSkillDraft(
                    name="child-a",
                    description="first half of the split parent content",
                    category=SkillCategory.devops,
                    tags=["split"],
                    skill_md=_body("child-a"),
                ),
                ChildSkillDraft(
                    name="child-b",
                    description="second half of the split parent content",
                    category=SkillCategory.devops,
                    tags=["split"],
                    skill_md=_body("child-b"),
                ),
            ],
            reason="split_from_too_big",
        )

    agent.split_planner.bind_override(fake_split)
    report = await agent.run_once()

    assert report["splits"]["skipped"] == []
    assert len(report["splits"]["done"]) == 1
    done = report["splits"]["done"][0]
    assert done["parent_id"] == sid
    assert len(done["children_created"]) == 2
    assert done["status"] == "ok"

    # Parent now deprecated; children exist with version 1.
    parent_doc = await container.mongo.collection(container.mongo.C_SKILLS).find_one(
        {"skill_id": sid, "is_latest": True}
    )
    assert parent_doc is not None
    assert parent_doc["status"] == SkillStatus.deprecated.value

    for child_id in done["children_created"]:
        child_doc = await container.mongo.collection(container.mongo.C_SKILLS).find_one(
            {"skill_id": child_id, "is_latest": True}
        )
        assert child_doc is not None and child_doc["version"] == 1


# ================================================================= merges


async def _seed_dedup_pair(container: FakeContainer) -> tuple[str, str, str]:
    """Create two skills flagged as needs_merge + their dedup report."""
    service = SkillService(container)
    a = await _create(service, "dup-alpha")
    b = await _create(service, "dup-beta")
    # Flip both to needs_merge (as DedupInspector would).
    for sid in (a, b):
        await container.mongo.collection(container.mongo.C_SKILLS).update_one(
            {"skill_id": sid, "is_latest": True},
            {"$set": {"status": SkillStatus.needs_merge.value}},
        )
    report_id = f"{a}::{b}"
    await container.mongo.collection("dedup_reports").insert_one(
        {
            "_id": report_id,
            "a": a,
            "b": b,
            "score": 0.93,
            "threshold": 0.85,
            "resolved": False,
        }
    )
    return a, b, report_id


@pytest.mark.asyncio
async def test_updater_skips_when_merge_planner_unavailable() -> None:
    container = FakeContainer()
    a, b, report_id = await _seed_dedup_pair(container)

    agent = UpdaterAgent(
        container,
        split_planner=SplitPlanner(api_key=""),
        merge_planner=MergePlanner(api_key=""),
    )
    report = await agent.run_once()

    assert len(report["merges"]["skipped"]) == 1
    assert report["merges"]["skipped"][0]["report_id"] == report_id
    assert report["merges"]["skipped"][0]["reason"] == "planner_unavailable"

    # Dedup report still unresolved — agent didn't touch anything.
    row = await container.mongo.collection("dedup_reports").find_one(
        {"_id": report_id}
    )
    assert row is not None and row["resolved"] is False


@pytest.mark.asyncio
async def test_updater_merge_winner_by_call_count() -> None:
    container = FakeContainer()
    a, b, report_id = await _seed_dedup_pair(container)

    # Bump a's call_count so it wins deterministically (not lex-order).
    await container.mongo.collection(container.mongo.C_SKILLS).update_one(
        {"skill_id": a, "is_latest": True},
        {"$set": {"usage": {"call_count": 12, "success_count": 8}}},
    )
    await container.mongo.collection(container.mongo.C_SKILLS).update_one(
        {"skill_id": b, "is_latest": True},
        {"$set": {"usage": {"call_count": 3, "success_count": 2}}},
    )

    agent = UpdaterAgent(container)
    captured: dict[str, str] = {}

    async def fake_merge(winner, loser, rep):
        captured["winner"] = winner.skill_id
        captured["loser"] = loser.skill_id
        return MergePlan(
            winner_id=winner.skill_id,
            winner_version=winner.version,
            loser_id=loser.skill_id,
            loser_version=loser.version,
            merged_name="merged-skill",
            merged_description="merged description combining both sources",
            merged_tags=["merged"],
            merged_skill_md=_body("merged-skill"),
            merged_category=SkillCategory.devops,
            report_id=rep["_id"],
        )

    agent.merge_planner.bind_override(fake_merge)
    report = await agent.run_once()

    assert captured["winner"] == a  # higher call_count
    assert captured["loser"] == b
    assert len(report["merges"]["done"]) == 1
    done = report["merges"]["done"][0]
    assert done["winner_id"] == a and done["loser_id"] == b

    # Winner now at v2 with merged content; loser deprecated.
    winner_doc = await container.mongo.collection(container.mongo.C_SKILLS).find_one(
        {"skill_id": a, "is_latest": True}
    )
    assert winner_doc is not None and winner_doc["version"] == 2
    assert winner_doc["name"] == "merged-skill"

    loser_doc = await container.mongo.collection(container.mongo.C_SKILLS).find_one(
        {"skill_id": b, "is_latest": True}
    )
    assert loser_doc is not None and loser_doc["status"] == SkillStatus.deprecated.value
    assert loser_doc["supersedes"] == a

    # Redirect loser → winner persisted.
    redirect = await container.mongo.collection(
        container.mongo.C_SKILL_REDIRECTS
    ).find_one({"from_skill_id": b})
    assert redirect is not None and redirect["to_skill_id"] == a

    # Dedup report marked resolved.
    row = await container.mongo.collection("dedup_reports").find_one(
        {"_id": report_id}
    )
    assert row is not None and row["resolved"] is True
    assert row["winner_id"] == a and row["loser_id"] == b


@pytest.mark.asyncio
async def test_updater_merge_below_threshold_skipped() -> None:
    # Configure a stricter floor than the default 0.85.
    container = FakeContainer(
        {"updater": {"merge": {"min_dedup_score": 0.99}}}
    )
    a, b, report_id = await _seed_dedup_pair(container)
    # Seed score 0.93 < 0.99 → agent must skip without invoking the planner.

    agent = UpdaterAgent(container)

    async def boom(*_a, **_kw):  # would fail the test if ever called
        raise AssertionError("planner must not be called below threshold")

    agent.merge_planner.bind_override(boom)
    report = await agent.run_once()

    assert report["merges"]["done"] == []
    assert report["merges"]["skipped"] == [
        {"report_id": report_id, "reason": "below_threshold"}
    ]
