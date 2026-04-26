"""Step 8: lifecycle daemons + scheduler + git archiver.

We deliberately cover the daemons end-to-end against the in-memory fake
Mongo from ``tests/fake_mongo.py``. The only external dependency we
actually shell out to is ``git`` (needed for the git_archiver test) —
it's present in every dev box and CI image we care about.
"""
from __future__ import annotations

import asyncio
import json
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from skillsfactory.core.lifecycle.archiver import Archiver
from skillsfactory.core.lifecycle.constraint_digest import (
    ConstraintDigest,
    _build_patch,
    _collect_existing_bullets,
)
from skillsfactory.core.lifecycle.dedup_inspector import DedupInspector
from skillsfactory.core.lifecycle.git_archiver import GitArchiver
from skillsfactory.core.lifecycle.manager import SKILL_UPDATED_EVENT, LifecycleManager
from skillsfactory.core.lifecycle.scheduler import CronExpr, LifecycleScheduler, next_match
from skillsfactory.core.lifecycle.service import SkillService
from skillsfactory.core.lifecycle.size_monitor import (
    SizeMonitor,
    count_steps,
    estimate_tokens,
)
from skillsfactory.models import SkillCreateRequest, SkillStatus
from tests.fake_mongo import FakeContainer


# =============================================================== scheduler


def test_cron_expr_parse_and_match() -> None:
    expr = CronExpr.parse("0 3 * * *")
    # Sunday 3:00 UTC
    assert expr.matches(datetime(2026, 4, 26, 3, 0, tzinfo=timezone.utc))
    assert not expr.matches(datetime(2026, 4, 26, 3, 1, tzinfo=timezone.utc))
    assert not expr.matches(datetime(2026, 4, 26, 4, 0, tzinfo=timezone.utc))


def test_cron_dow_sunday_mapping() -> None:
    # "0 2 * * 0" = Sunday 02:00
    expr = CronExpr.parse("0 2 * * 0")
    assert expr.matches(datetime(2026, 4, 26, 2, 0, tzinfo=timezone.utc))  # Sunday
    assert not expr.matches(datetime(2026, 4, 27, 2, 0, tzinfo=timezone.utc))  # Monday


def test_cron_parse_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        CronExpr.parse("0 3 * *")  # 4 fields
    with pytest.raises(ValueError):
        CronExpr.parse("99 3 * * *")  # minute out of range
    with pytest.raises(ValueError):
        CronExpr.parse("foo 3 * * *")


def test_next_match_finds_following_minute() -> None:
    expr = CronExpr.parse("0 3 * * *")
    start = datetime(2026, 4, 26, 2, 30, tzinfo=timezone.utc)
    nxt = next_match(expr, start)
    assert nxt == datetime(2026, 4, 26, 3, 0, tzinfo=timezone.utc)


@pytest.mark.asyncio
async def test_scheduler_fires_event_handlers_in_parallel() -> None:
    sched = LifecycleScheduler(tick_seconds=60.0)
    calls: list[str] = []

    async def handler_a(payload: dict[str, Any]) -> None:
        await asyncio.sleep(0.01)
        calls.append(f"a:{payload.get('skill_id')}")

    async def handler_b(payload: dict[str, Any]) -> None:
        calls.append(f"b:{payload.get('skill_id')}")

    sched.on("skill_updated", handler_a)
    sched.on("skill_updated", handler_b)
    await sched.emit("skill_updated", {"skill_id": "s1"})
    assert sorted(calls) == ["a:s1", "b:s1"]


@pytest.mark.asyncio
async def test_scheduler_swallows_handler_errors() -> None:
    sched = LifecycleScheduler(tick_seconds=60.0)

    async def boom(_: dict[str, Any]) -> None:
        raise RuntimeError("boom")

    sched.on("evt", boom)
    # Must NOT raise: scheduler must isolate handler failures.
    await sched.emit("evt", {})


@pytest.mark.asyncio
async def test_scheduler_cron_tick_fires_once_per_minute() -> None:
    sched = LifecycleScheduler(tick_seconds=60.0)
    fired: list[datetime] = []

    async def job() -> None:
        fired.append(datetime.now(timezone.utc))

    sched.add_cron("j", "0 3 * * *", job)
    # Simulate two ticks inside the target minute — should fire exactly once.
    target = datetime(2026, 4, 26, 3, 0, 5, tzinfo=timezone.utc)
    await sched._tick(target)
    await sched._tick(target.replace(second=30))
    assert len(fired) == 1


# ============================================================ size_monitor


def test_estimate_tokens_handles_mixed_scripts() -> None:
    # 10 ASCII chars ≈ 7 tokens; 10 Chinese chars == 10 tokens.
    assert estimate_tokens("") == 0
    assert estimate_tokens("hello world") >= 5
    assert estimate_tokens("你好世界一二三四五六") == 10


def test_count_steps_picks_up_numbered_and_dashed_lines() -> None:
    md = """# Heading

1. one
2. two
- bullet
 * star
normal line
"""
    assert count_steps(md) == 4


@pytest.mark.asyncio
async def test_size_monitor_flags_oversized_skill() -> None:
    c = FakeContainer(
        lifecycle_cfg={
            "size_monitor": {"enabled": True, "max_tokens": 10, "max_steps": 99}
        }
    )
    # Seed one latest skill with a lot of text.
    await _insert_skill(
        c,
        skill_id="big",
        skill_md="word " * 100,  # way over 10-token budget
    )
    mon = SizeMonitor(c)  # type: ignore[arg-type]
    report = await mon.check_one("big")
    assert report["verdict"] == "needs_split"

    doc = await c.mongo.collection("skills").find_one({"skill_id": "big"})
    assert doc is not None and doc["status"] == SkillStatus.needs_split.value


@pytest.mark.asyncio
async def test_size_monitor_no_flag_when_within_budget() -> None:
    c = FakeContainer(
        lifecycle_cfg={
            "size_monitor": {"enabled": True, "max_tokens": 10000, "max_steps": 100}
        }
    )
    await _insert_skill(c, skill_id="small", skill_md="small body only")
    mon = SizeMonitor(c)  # type: ignore[arg-type]
    report = await mon.check_one("small")
    assert report["verdict"] == "ok"


# ========================================================= dedup_inspector


class _StubFaiss:
    """Minimal faiss stand-in: skill → vector + cosine-ish scoring."""

    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self._v = vectors
        self._reverse = {sid: i for i, sid in enumerate(vectors)}
        self._dim = len(next(iter(vectors.values()))) if vectors else 0

    @property
    def size(self) -> int:
        return len(self._v)

    async def search(self, qvec, k: int):
        import numpy as np

        q = np.asarray(qvec, dtype="float32")
        q = q / (np.linalg.norm(q) + 1e-9)
        scored: list[tuple[str, float]] = []
        for sid, v in self._v.items():
            a = np.asarray(v, dtype="float32")
            a = a / (np.linalg.norm(a) + 1e-9)
            scored.append((sid, float(q @ a)))
        scored.sort(key=lambda x: -x[1])
        return scored[:k]

    async def remove(self, sid: str) -> None:
        self._v.pop(sid, None)
        self._reverse = {s: i for i, s in enumerate(self._v)}


@pytest.mark.asyncio
async def test_dedup_inspector_flags_near_duplicates(monkeypatch) -> None:
    c = FakeContainer(
        lifecycle_cfg={
            "dedup_inspector": {"enabled": True, "similarity_threshold": 0.9}
        }
    )
    # Two near-identical vectors + one outlier.
    c.faiss = _StubFaiss(
        {"a": [1.0, 0.01, 0.0], "b": [0.99, 0.0, 0.01], "c": [0.0, 1.0, 0.0]}
    )
    await _insert_skill(c, "a")
    await _insert_skill(c, "b")
    await _insert_skill(c, "c")

    # Patch vector fetch helper since our stub doesn't speak faiss.rev_swig_ptr.
    from skillsfactory.core.lifecycle import dedup_inspector as di_mod

    def fake_get(store, sid):
        return store._v.get(sid)

    monkeypatch.setattr(di_mod, "_get_stored_vector", fake_get)

    inspector = DedupInspector(c)  # type: ignore[arg-type]
    report = await inspector.run_once()
    assert report["scanned"] == 3
    assert {"a", "b"} == {p for pair in report["pairs"] for p in (pair["a"], pair["b"])}
    assert set(report["flagged"]) == {"a", "b"}

    # Reports are persisted, and status flipped.
    stored = [d async for d in c.mongo.collection("dedup_reports").find({})]
    assert len(stored) == 1
    for sid in ("a", "b"):
        doc = await c.mongo.collection("skills").find_one({"skill_id": sid})
        assert doc["status"] == SkillStatus.needs_merge.value


@pytest.mark.asyncio
async def test_dedup_inspector_skips_when_no_vectors() -> None:
    c = FakeContainer(lifecycle_cfg={"dedup_inspector": {"enabled": True}})
    c.faiss = _StubFaiss({})
    inspector = DedupInspector(c)  # type: ignore[arg-type]
    report = await inspector.run_once()
    assert report["skipped"] == "no_vectors"


# =================================================================== archiver


@pytest.mark.asyncio
async def test_archiver_retires_unused_and_failing_skills() -> None:
    c = FakeContainer(
        lifecycle_cfg={
            "archiver": {
                "enabled": True,
                "unused_days": 30,
                "min_success_rate": 0.3,
                "min_calls_for_quality": 5,
            }
        }
    )
    now = datetime.now(timezone.utc)
    old = now - timedelta(days=60)

    # Stale, never called → should archive.
    await _insert_skill(c, "stale", created_at=old)
    # Fresh but failing → should archive.
    await _insert_skill(
        c, "flaky", usage={"call_count": 10, "success_count": 1, "last_used_at": now}
    )
    # Fresh and healthy → should survive.
    await _insert_skill(
        c, "healthy", usage={"call_count": 10, "success_count": 9, "last_used_at": now}
    )

    arch = Archiver(c)  # type: ignore[arg-type]
    report = await arch.run_once()
    archived_ids = {r["skill_id"] for r in report["archived"]}
    assert archived_ids == {"stale", "flaky"}

    docs = {
        d["skill_id"]: d
        async for d in c.mongo.collection("skills").find({})
    }
    assert docs["stale"]["status"] == SkillStatus.archived.value
    assert docs["flaky"]["status"] == SkillStatus.archived.value
    assert docs["healthy"]["status"] == SkillStatus.active.value


# ======================================================== constraint_digest


def test_collect_existing_bullets_and_build_patch_round_trip() -> None:
    md = """# Title

body body body

## Constraints

- needs sudo
- runs only on linux

## Troubleshooting
- restart docker
"""
    assert _collect_existing_bullets(md) == ["needs sudo", "runs only on linux"]

    old, new = _build_patch(md, ["new constraint A", "new constraint B"])
    assert old == "## Constraints"
    assert "- new constraint A" in new and "- new constraint B" in new


@pytest.mark.asyncio
async def test_constraint_digest_merges_into_skill_md() -> None:
    c = FakeContainer(lifecycle_cfg={"constraint_digest": {"enabled": True}})
    svc = SkillService(c)  # type: ignore[arg-type]

    md = (
        "# Fix docker perm\n\nbody body body\n\n"
        "## Constraints\n\n- initial bullet stays\n"
    )
    await svc.create(
        SkillCreateRequest(
            name="fix-docker-perm",
            description="Fix docker volume permission issues on shared hosts.",
            category="devops",
            tags=["docker"],
            skill_md=md,
        )
    )
    # Simulate production feedback producing new constraints.
    await svc.record_usage(
        "fix-docker-perm", success=False, external_constraint="requires uid 1000"
    )
    await svc.record_usage(
        "fix-docker-perm", success=False, external_constraint="needs DOCKER_GID env"
    )

    digest = ConstraintDigest(c, service=svc)  # type: ignore[arg-type]
    report = await digest.run_once()

    assert len(report["digested"]) == 1
    entry = report["digested"][0]
    assert entry["merged"] == 2
    assert entry["version"] == 2  # patch bumped the version

    latest = await c.mongo.collection("skills").find_one(
        {"skill_id": "fix-docker-perm", "is_latest": True}
    )
    assert "requires uid 1000" in latest["skill_md"]
    assert "needs DOCKER_GID env" in latest["skill_md"]
    # All constraints on the *new* latest version should be marked digested.
    assert latest["constraints"] == [] or all(
        c.get("digested") for c in latest["constraints"]
    )


# ============================================================== git_archiver


@pytest.mark.asyncio
async def test_git_archiver_commits_skill_snapshot(tmp_path: Path) -> None:
    _require_git()

    c = FakeContainer(
        lifecycle_cfg={
            "git_archiver": {
                "enabled": True,
                "repo_path": str(tmp_path / "skills"),
                "branch": "main",
                "auto_push": False,
            }
        }
    )
    await _insert_skill(
        c,
        "fix-docker-perm",
        category="devops",
        name="fix-docker-perm",
        description="Fix docker volume permission issues on shared hosts.",
        tags=["docker"],
        skill_md="# title\n\nstep 1. chown volume\n",
        version=1,
    )

    archiver = GitArchiver(c)  # type: ignore[arg-type]
    report = await archiver.archive_one("fix-docker-perm")

    dest = tmp_path / "skills" / "devops" / "fix-docker-perm"
    assert (dest / "SKILL.md").exists()
    assert (dest / "meta.json").exists()
    meta = json.loads((dest / "meta.json").read_text("utf-8"))
    assert meta["skill_id"] == "fix-docker-perm"
    assert meta["version"] == 1
    assert report["commit"], "expected a commit sha"

    # A second run with the same content must NOT produce a new commit.
    second = await archiver.archive_one("fix-docker-perm")
    assert second["commit"] is None


@pytest.mark.asyncio
async def test_git_archiver_picks_up_content_change(tmp_path: Path) -> None:
    _require_git()
    c = FakeContainer(
        lifecycle_cfg={
            "git_archiver": {
                "enabled": True,
                "repo_path": str(tmp_path / "skills"),
                "branch": "main",
                "auto_push": False,
            }
        }
    )
    await _insert_skill(c, "s1", skill_md="v1 content", version=1)

    arch = GitArchiver(c)  # type: ignore[arg-type]
    first = await arch.archive_one("s1")
    assert first["commit"]

    # Mutate the skill as if an update happened.
    coll = c.mongo.collection("skills")
    for d in coll.docs:
        if d["skill_id"] == "s1":
            d["skill_md"] = "v2 content"
            d["version"] = 2
    second = await arch.archive_one("s1")
    assert second["commit"] and second["commit"] != first["commit"]


# =============================================================== lifecycle manager


@pytest.mark.asyncio
async def test_lifecycle_manager_wires_size_monitor_to_skill_events() -> None:
    c = FakeContainer(
        lifecycle_cfg={
            "size_monitor": {"enabled": True, "max_tokens": 5, "max_steps": 99},
            "git_archiver": {"enabled": False},
            "dedup_inspector": {"enabled": False},
            "archiver": {"enabled": False},
            "constraint_digest": {"enabled": False},
        }
    )
    manager = LifecycleManager(container=c)  # type: ignore[arg-type]
    c.lifecycle_manager = manager
    await manager.start()
    try:
        svc = SkillService(c)  # type: ignore[arg-type]
        await svc.create(
            SkillCreateRequest(
                name="oversized-skill",
                description="A skill with enough tokens to trip the monitor.",
                category="devops",
                tags=[],
                skill_md="this body is definitely over the five token budget here",
            )
        )
        # Give the event handler a moment to finish (it ran synchronously
        # via emit() so this is just paranoia).
        await asyncio.sleep(0)
        doc = await c.mongo.collection("skills").find_one({"skill_id": "oversized-skill"})
        assert doc["status"] == SkillStatus.needs_split.value
    finally:
        await manager.stop()


@pytest.mark.asyncio
async def test_manager_run_daemon_rejects_unknown_name() -> None:
    c = FakeContainer(lifecycle_cfg={})
    manager = LifecycleManager(container=c)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        await manager.run_daemon("nope")


# =================================================================== helpers


async def _insert_skill(
    c: FakeContainer,
    skill_id: str,
    *,
    name: str | None = None,
    description: str = "A skill used in lifecycle tests.",
    category: str = "devops",
    tags: list[str] | None = None,
    skill_md: str = "# body\n\nbody body body",
    version: int = 1,
    is_latest: bool = True,
    status: str = SkillStatus.active.value,
    usage: dict[str, Any] | None = None,
    created_at: datetime | None = None,
) -> None:
    now = datetime.now(timezone.utc)
    doc: dict[str, Any] = {
        "_id": f"{skill_id}:{version}",
        "skill_id": skill_id,
        "version": version,
        "is_latest": is_latest,
        "name": name or skill_id,
        "description": description,
        "category": category,
        "tags": tags or [],
        "skill_md": skill_md,
        "references": [],
        "constraints": [],
        "status": status,
        "tenant_id": "default",
        "usage": usage or {"call_count": 0, "success_count": 0, "last_used_at": None},
        "created_at": created_at or now,
        "updated_at": now,
        "created_by": "test",
    }
    await c.mongo.collection("skills").insert_one(doc)


def _require_git() -> None:
    try:
        subprocess.run(
            ["git", "--version"], capture_output=True, text=True, check=True
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        pytest.skip("git not available on this host")
