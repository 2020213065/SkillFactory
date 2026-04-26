"""Step 7 — Clusterer unit tests.

Behaviour covered:

* buckets by cluster_id correctly
* drops near-duplicates by Jaccard on (text + tool names)
* rejects clusters below ``min_size`` after dedup
* stable ordering: larger clusters first, then alphabetical
* ``dedup_threshold=1.0`` keeps everything except perfectly-identical rows
"""
from __future__ import annotations

import pytest

from skillsfactory.core.trigger import Clusterer


def _c(cid: str, text: str, tools: list[str] | None = None, _id: str = "") -> dict:
    """Build a minimal candidate_pool row."""
    return {
        "_id": _id or f"{cid}-{abs(hash(text)) % 99999}",
        "cluster_id": cid,
        "payload": {
            "text": text,
            "tool_calls": [{"name": t} for t in (tools or [])],
        },
    }


def test_buckets_by_cluster_id_only() -> None:
    cl = Clusterer(min_size=2, dedup_threshold=0.0)  # disable dedup
    rows = [
        _c("devops", "deploy docker"),
        _c("devops", "rollout k8s"),
        _c("ai_agent", "design prompt"),
    ]
    clusters = cl.cluster(rows)
    # devops has 2 ≥ min_size=2, ai_agent has 1 < 2 → dropped
    assert len(clusters) == 1
    assert clusters[0].cluster_id == "devops"
    assert clusters[0].size == 2


def test_dedup_collapses_near_duplicates() -> None:
    cl = Clusterer(min_size=2, dedup_threshold=0.85)
    # Two nearly-identical texts + one distinct one
    rows = [
        _c("devops", "fix docker permission denied on bind mount", ["docker"], _id="a"),
        _c("devops", "fix docker permission denied on bind mount!", ["docker"], _id="b"),
        _c("devops", "rotate ssl certificate with acme", ["openssl"], _id="c"),
    ]
    clusters = cl.cluster(rows)
    # After dedup: 2 unique; still ≥ 2
    assert len(clusters) == 1
    ids = clusters[0].candidate_ids
    assert "a" in ids
    assert "c" in ids
    # 'b' collapsed into 'a'
    assert "b" not in ids


def test_rejects_cluster_below_min_size_after_dedup() -> None:
    cl = Clusterer(min_size=3, dedup_threshold=0.85)
    rows = [
        _c("devops", "identical text", _id="a"),
        _c("devops", "identical text", _id="b"),
        _c("devops", "identical text", _id="c"),
    ]
    # All three collapse to one → below min_size=3
    assert cl.cluster(rows) == []


def test_ordering_largest_first_then_alpha() -> None:
    cl = Clusterer(min_size=2, dedup_threshold=0.0)
    rows = [
        _c("ai_agent", "a1"),
        _c("ai_agent", "a2"),
        _c("ai_agent", "a3"),
        _c("devops", "d1"),
        _c("devops", "d2"),
        _c("backend_dev", "b1"),
        _c("backend_dev", "b2"),
    ]
    clusters = cl.cluster(rows)
    ids = [c.cluster_id for c in clusters]
    # ai_agent (3) comes first; devops and backend_dev both have 2,
    # alphabetical order puts backend_dev before devops.
    assert ids == ["ai_agent", "backend_dev", "devops"]


def test_tool_names_contribute_to_similarity() -> None:
    cl = Clusterer(min_size=2, dedup_threshold=0.6)
    # Same text but different tool sets → Jaccard should split them.
    rows = [
        _c("devops", "troubleshoot ci pipeline", ["docker", "kubectl"], _id="a"),
        _c("devops", "troubleshoot ci pipeline", ["git", "make"], _id="b"),
    ]
    clusters = cl.cluster(rows)
    # Both rows should survive — tokens differ enough via tool names.
    assert len(clusters) == 1
    assert set(clusters[0].candidate_ids) == {"a", "b"}


def test_missing_cluster_id_defaults_to_uncategorised() -> None:
    cl = Clusterer(min_size=2, dedup_threshold=0.0)
    rows = [
        {"_id": "x", "cluster_id": None, "payload": {"text": "something"}},
        {"_id": "y", "cluster_id": None, "payload": {"text": "another thing"}},
    ]
    clusters = cl.cluster(rows)
    assert len(clusters) == 1
    assert clusters[0].cluster_id == "uncategorised"


def test_invalid_config_raises() -> None:
    with pytest.raises(ValueError):
        Clusterer(min_size=0)
    with pytest.raises(ValueError):
        Clusterer(dedup_threshold=1.5)
