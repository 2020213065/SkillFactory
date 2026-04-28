"""Step 7 — TriggerEngine end-to-end tests.

We reuse the Step-5 FakeMongo pattern (so SkillService runs against the same
fake backend) and stub the CreatorAgent with a deterministic draft. That
keeps the test hermetic (no network) while exercising the real pipeline:

    candidate_pool rows → Clusterer → CreatorAgent → SkillService.create
    → candidate_pool cleanup

Covered:

* 3 same-cluster candidates → 1 skill created, pool emptied
* Below threshold → no skills, pool untouched
* Mixed clusters — only the ready one fires; the short one stays
* CreatorAgent raising → cluster skipped, other clusters still succeed
* Skills land with the Creator Agent author tag
* source_event_ids get written back onto the skill document
"""
from __future__ import annotations

from typing import Any

import pytest

from skillsfactory.core.trigger import Cluster, TriggerEngine
from skillsfactory.core.trigger.creator import CreatorDraft
from skillsfactory.models.common import SkillCategory, SkillType


# ---------------------------------------------------------------- fake backend
# We import the Fake* classes already proven in Step 5, then extend the
# collection with ``delete_many`` (needed by the engine cleanup step) and
# ``count_documents`` (not used but cheap to add for future tests).


from tests.test_step5_lifecycle import (  # type: ignore
    _FakeCollection,
    _FakeContainer,
    _FakeMongo,
    _match,
)


async def _delete_many(self: _FakeCollection, query: dict[str, Any]) -> Any:
    deleted = 0
    kept: list[dict[str, Any]] = []
    for d in self.docs:
        if _match(d, query):
            deleted += 1
            continue
        kept.append(d)
    self.docs = kept

    class _Res:
        def __init__(self, n: int) -> None:
            self.deleted_count = n

    return _Res(deleted)


# Patch the fake once — safe because it's additive.
_FakeCollection.delete_many = _delete_many  # type: ignore[attr-defined]


def _pool_row(
    cid: str,
    _id: str,
    text: str,
    tools: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "_id": _id,
        "candidate_id": _id,
        "cluster_id": cid,
        "embedding_id": f"pending:{_id}",
        "eval_report": {
            "snapshot_id": _id,
            "total_score": 5.5,
            "max_score": 10.0,
            "verdict": "candidate",
            "category_guess": cid if cid in {c.value for c in SkillCategory} else None,
            "dimensions": [],
            "llm_fallback_used": False,
            "llm_fallback_verdict": None,
        },
        "payload": {
            "text": text,
            "tool_calls": [{"name": t} for t in (tools or [])],
        },
    }


def _seed_candidate_pool(mongo: _FakeMongo, rows: list[dict[str, Any]]) -> None:
    coll = mongo.collection(mongo.C_CANDIDATES)
    for r in rows:
        coll.docs.append(dict(r))


class _StubCreator:
    """Deterministic Creator that never hits the network."""

    def __init__(
        self,
        *,
        draft_factory=None,
        fail_clusters: set[str] | None = None,
    ) -> None:
        self._factory = draft_factory or self._default
        self._fail = fail_clusters or set()
        self.calls: list[Cluster] = []

    async def draft(self, cluster: Cluster) -> CreatorDraft:
        self.calls.append(cluster)
        if cluster.cluster_id in self._fail:
            raise RuntimeError(f"boom for {cluster.cluster_id}")
        return self._factory(cluster)

    @staticmethod
    def _default(cluster: Cluster) -> CreatorDraft:
        # v2 taxonomy: `troubleshooting` is no longer a valid SkillCategory;
        # fall back to ``backend`` when the cluster id isn't one of the 6
        # canonical L1 values (mirrors CreatorAgent._category_of behaviour).
        cat = cluster.cluster_id if cluster.cluster_id in {
            c.value for c in SkillCategory
        } else "backend"
        # Name must match ^[a-z0-9\-]+$ — underscores in category values
        # (e.g. ``ai_agent``) need to be normalised.
        safe_cat = cat.replace("_", "-")
        return CreatorDraft(
            name=f"auto-{safe_cat}-{len(cluster.candidates)}",
            description=(
                f"自动聚合自 {cluster.size} 条 {cat} 类经验的初稿技能。"
                "已覆盖主要步骤，可直接人工 review 后启用。"
            ),
            category=SkillCategory(cat),
            skill_type=SkillType.how_to,
            tags=[safe_cat, "auto"],
            skill_md=(
                f"# auto {cat}\n\n## Steps\n"
                "1. 第一步\n2. 第二步\n3. 第三步\n\n"
                "## Notes\n- stub"
            ),
            source_event_ids=cluster.candidate_ids,
            llm_used=False,
        )


def _engine(container: _FakeContainer, creator: _StubCreator) -> TriggerEngine:
    # Force aggregate_trigger=3 so the tests don't depend on loaded config.
    from skillsfactory.core.trigger import Clusterer

    return TriggerEngine(
        container=container,  # type: ignore[arg-type]
        clusterer=Clusterer(min_size=3, dedup_threshold=0.85),
        creator=creator,  # type: ignore[arg-type]
    )


# ---------------------------------------------------------------------- tests


@pytest.mark.asyncio
async def test_three_same_cluster_candidates_produce_one_skill() -> None:
    container = _FakeContainer()
    _seed_candidate_pool(
        container.mongo,
        [
            _pool_row("devops", "e1", "fix docker volume permission on prod", ["docker"]),
            _pool_row("devops", "e2", "chown data dir to fix docker eacces", ["chown"]),
            _pool_row("devops", "e3", "restart container after setting uid", ["docker"]),
        ],
    )
    creator = _StubCreator()

    report = await _engine(container, creator).run_once()

    assert report.clusters_examined == 1
    assert report.clusters_ready == 1
    assert len(report.skills_created) == 1
    assert report.candidates_consumed == 3
    created = report.skills_created[0]
    assert created["category"] == "devops"
    assert set(created["source_event_ids"]) == {"e1", "e2", "e3"}

    # Skill landed in Mongo via SkillService.create (version=1, latest=True,
    # author == creator_agent).
    skills = container.mongo.collection("skills").docs
    assert len(skills) == 1
    s = skills[0]
    assert s["version"] == 1
    assert s["is_latest"] is True
    assert s["created_by"] == "creator_agent"
    assert set(s["source_event_ids"]) == {"e1", "e2", "e3"}

    # Candidate pool is emptied (only the consumed cluster was present).
    assert container.mongo.collection("candidate_pool").docs == []


@pytest.mark.asyncio
async def test_below_threshold_keeps_pool_intact() -> None:
    container = _FakeContainer()
    _seed_candidate_pool(
        container.mongo,
        [
            _pool_row("devops", "e1", "docker issue A"),
            _pool_row("devops", "e2", "docker issue B"),
        ],
    )
    creator = _StubCreator()

    report = await _engine(container, creator).run_once()

    assert report.clusters_ready == 0
    assert report.skills_created == []
    assert report.candidates_consumed == 0
    # Pool untouched.
    assert len(container.mongo.collection("candidate_pool").docs) == 2
    # Creator never called.
    assert creator.calls == []


@pytest.mark.asyncio
async def test_only_ready_cluster_fires_mixed_pool() -> None:
    container = _FakeContainer()
    _seed_candidate_pool(
        container.mongo,
        [
            # devops: 3 candidates → ready
            _pool_row("devops", "d1", "troubleshoot docker volume A", ["docker"]),
            _pool_row("devops", "d2", "troubleshoot docker volume B", ["docker"]),
            _pool_row("devops", "d3", "troubleshoot docker volume C", ["docker"]),
            # backend_dev: 2 candidates → not ready yet
            _pool_row("backend_dev", "b1", "database migration plan", ["alembic"]),
            _pool_row("backend_dev", "b2", "database connection pool tuning", ["pg"]),
        ],
    )
    creator = _StubCreator()

    report = await _engine(container, creator).run_once()

    assert report.clusters_examined == 2
    assert report.clusters_ready == 1
    assert len(report.skills_created) == 1
    assert report.skills_created[0]["category"] == "devops"
    # backend_dev rows survive.
    remaining = container.mongo.collection("candidate_pool").docs
    assert {r["_id"] for r in remaining} == {"b1", "b2"}


@pytest.mark.asyncio
async def test_creator_failure_isolated_other_clusters_proceed() -> None:
    container = _FakeContainer()
    _seed_candidate_pool(
        container.mongo,
        [
            _pool_row("devops", "d1", "docker A"),
            _pool_row("devops", "d2", "docker B"),
            _pool_row("devops", "d3", "docker C"),
            _pool_row("ai_agent", "a1", "prompt design one"),
            _pool_row("ai_agent", "a2", "prompt design two"),
            _pool_row("ai_agent", "a3", "prompt design three"),
        ],
    )
    creator = _StubCreator(fail_clusters={"devops"})

    report = await _engine(container, creator).run_once()

    assert report.clusters_ready == 2
    assert len(report.skills_created) == 1
    assert report.skills_created[0]["category"] == "ai_agent"
    assert len(report.clusters_skipped) == 1
    assert report.clusters_skipped[0]["cluster_id"] == "devops"
    # ai_agent candidates consumed; devops ones still parked.
    remaining = {r["_id"] for r in container.mongo.collection("candidate_pool").docs}
    assert remaining == {"d1", "d2", "d3"}


@pytest.mark.asyncio
async def test_empty_pool_returns_empty_report() -> None:
    container = _FakeContainer()
    creator = _StubCreator()
    report = await _engine(container, creator).run_once()
    assert report.clusters_examined == 0
    assert report.clusters_ready == 0
    assert report.skills_created == []
    assert report.candidates_consumed == 0
    assert creator.calls == []


@pytest.mark.asyncio
async def test_report_to_dict_is_json_safe() -> None:
    container = _FakeContainer()
    _seed_candidate_pool(
        container.mongo,
        [
            _pool_row("devops", f"e{i}", f"docker thing {i}")
            for i in range(3)
        ],
    )
    report = await _engine(container, _StubCreator()).run_once()
    d = report.to_dict()
    # Must be fully JSON-serialisable (no custom objects left behind).
    import json

    json.dumps(d)  # raises if anything leaked through
    assert d["clusters_ready"] == 1
    assert len(d["skills_created"]) == 1
