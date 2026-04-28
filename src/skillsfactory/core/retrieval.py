"""Retriever — SDK.get_skills backbone.

Pipeline (立项书 §3.5, updated 2026-04-28 for v2 taxonomy)
---------------------------------------------------------
1. **Structural pre-filter** (optional): when the caller provides ``category``
   and/or ``skill_type``, we fetch matching ``is_latest=True`` skill_ids from
   Mongo and pass them to Faiss as an allow-list.

   v2 behaviour: both filters AND together. If the combined AND yields an
   empty bucket but the caller supplied *both* dimensions, we degrade by
   dropping the ``category`` constraint and keeping ``skill_type`` alone
   (avoids a hard empty response when a new type is under-represented in a
   given category). If that still returns nothing, we drop all filters and
   let pure vector search take over.
2. **Vector search**: embed the query, search Faiss for up to ``n × 4``
   neighbours, return ``(skill_id, score)`` pairs.
3. **Rank**: light boost by ``success_rate``, freshness, and a new v2
   ``tag_overlap`` term (Jaccard-ish ratio of query tags vs. skill tags).
4. **Assemble**: batch-load full Skill docs, produce ``SkillSummary``.

Failure modes
-------------
* No embedding service configured → 503-worthy; we raise ``RetrieverUnavailable``
  so the router can return 503 instead of 500.
* Faiss empty (cold start) → return ``[]`` cleanly.
* Mongo hiccup during batch load → propagate; the router maps it to 503.
"""
from __future__ import annotations

from datetime import timezone
from typing import Any, Iterable

import numpy as np

from skillsfactory.container import Container
from skillsfactory.logging_setup import get_logger
from skillsfactory.models import (
    GetSkillsQuery,
    GetSkillsResponse,
    RetrievalMode,
    Skill,
    SkillSummary,
    utc_now,
)

log = get_logger(__name__)


class RetrieverUnavailable(RuntimeError):
    """Raised when the pipeline can't run at all (e.g. embeddings disabled)."""


# v2 rerank weights — kept small so cosine stays dominant.
_W_RATE = 0.15
_W_FRESH = 0.05
_W_TAG_OVERLAP = 0.10


class Retriever:
    def __init__(self, container: Container) -> None:
        self._c = container

    async def search(self, q: GetSkillsQuery) -> GetSkillsResponse:
        from time import perf_counter

        start = perf_counter()

        # Step 1: embed query ------------------------------------------------
        embed_svc = self._c.embeddings
        if embed_svc is None:
            raise RetrieverUnavailable("embedding service not configured")
        try:
            vecs = await embed_svc.embed([q.query])
        except Exception as e:  # noqa: BLE001
            # Any transport / auth / quota failure from the embedding
            # provider is mapped to 503 rather than 500 — a *search* call
            # should never bring a request down with a stack trace.
            log.warning("retriever.embed_failed", error=str(e))
            raise RetrieverUnavailable(f"embedding call failed: {e}") from e
        if not vecs:
            return GetSkillsResponse(
                mode=RetrievalMode(q.mode) if isinstance(q.mode, str) else q.mode,
                results=[],
                latency_ms=(perf_counter() - start) * 1000.0,
            )
        qvec = np.asarray(vecs[0], dtype="float32")

        # Step 2: structural pre-filter with graceful degradation ------------
        allowed = await self._resolve_allowed(q)

        # Step 3: vector search ----------------------------------------------
        hits = await self._c.faiss.search(qvec, k=q.n, allowed_ids=allowed)
        if not hits:
            return GetSkillsResponse(
                mode=RetrievalMode(q.mode) if isinstance(q.mode, str) else q.mode,
                results=[],
                latency_ms=(perf_counter() - start) * 1000.0,
            )

        # Step 4: batch-load & rerank ----------------------------------------
        skill_ids = [sid for sid, _ in hits]
        score_map = dict(hits)
        skills = await self._load_skills(skill_ids)
        ranked = _rerank(skills, score_map, list(q.tags or []))[: q.n]

        # Step 5: wrap in SkillSummary ---------------------------------------
        results = [SkillSummary.from_skill(s) for s in ranked]
        return GetSkillsResponse(
            mode=RetrievalMode(q.mode) if isinstance(q.mode, str) else q.mode,
            results=results,
            latency_ms=(perf_counter() - start) * 1000.0,
        )

    # ------------------------------------------------------------- helpers

    async def _resolve_allowed(
        self, q: GetSkillsQuery
    ) -> set[str] | None:
        """Build the Faiss allow-list honouring the v2 degradation policy.

        Returns
        -------
        ``None``   — no structural filter requested, let Faiss search everything.
        ``set()``  — filter was requested but Mongo has no matches; caller
                     MUST still be able to fall through to pure-vector search
                     (policy: "no hard empty return").
        ``set[str]`` — the concrete allow-list.
        """
        cat = q.category
        stype = q.skill_type
        if cat is None and stype is None:
            return None

        primary = await self._ids_matching(
            category=cat, skill_type=stype
        )
        if primary:
            return primary

        # Empty AND bucket — try skill_type alone if both were given.
        if cat is not None and stype is not None:
            fallback = await self._ids_matching(
                category=None, skill_type=stype
            )
            if fallback:
                log.info(
                    "retriever.filter_degraded",
                    from_category=str(cat),
                    from_skill_type=str(stype),
                    mode="category_dropped",
                )
                return fallback

        # Still empty → drop filter entirely (prefer degraded answer over
        # an empty response; see Proposal v1 §五).
        log.info(
            "retriever.filter_degraded",
            from_category=str(cat) if cat else None,
            from_skill_type=str(stype) if stype else None,
            mode="all_filters_dropped",
        )
        return None

    async def _ids_matching(
        self,
        *,
        category: Any | None,
        skill_type: Any | None,
    ) -> set[str]:
        """Look up skill_ids matching an arbitrary subset of the v2 filters."""
        mongo = self._c.mongo
        query: dict[str, Any] = {"is_latest": True}
        if category is not None:
            query["category"] = (
                category.value if hasattr(category, "value") else category
            )
        if skill_type is not None:
            query["skill_type"] = (
                skill_type.value if hasattr(skill_type, "value") else skill_type
            )
        cur = mongo.collection(mongo.C_SKILLS).find(
            query, {"skill_id": 1, "_id": 0}
        )
        out: set[str] = set()
        async for doc in cur:
            sid = doc.get("skill_id")
            if sid:
                out.add(sid)
        return out

    # Preserved for backward compatibility with callers (e.g. daemons) that
    # used the old single-dimension helper.
    async def _ids_in_category(self, category: Any) -> set[str]:
        return await self._ids_matching(category=category, skill_type=None)

    async def _load_skills(self, skill_ids: Iterable[str]) -> list[Skill]:
        ids = list(skill_ids)
        if not ids:
            return []
        mongo = self._c.mongo
        cur = mongo.collection(mongo.C_SKILLS).find(
            {"skill_id": {"$in": ids}, "is_latest": True}
        )
        out: list[Skill] = []
        async for doc in cur:
            out.append(Skill.from_mongo(doc))
        return out


# --------------------------------------------------------------- ranking


def _rerank(
    skills: list[Skill],
    score_map: dict[str, float],
    query_tags: list[str],
) -> list[Skill]:
    """Blend cosine score (primary) with success_rate, freshness, tag overlap.

    Formula (v2, 2026-04-28)::

        total = cosine * 1.0
              + success_rate * 0.15        (only after ≥3 calls)
              + freshness_boost * 0.05     (1.0 today → 0 after a month)
              + tag_overlap * 0.10         (|q∩s| / |q|, 0 when query has no tags)

    ``tag_overlap`` replaces the previously unused ``Skill.tags`` with an
    actual retrieval signal. It's intentionally capped to the size of
    ``query_tags`` so a skill with many tags can't dominate on coverage alone.
    """
    now = utc_now()
    q_tagset = {t.strip().lower() for t in query_tags if t and t.strip()}

    def total(s: Skill) -> float:
        cos = float(score_map.get(s.skill_id, 0.0))
        rate = s.usage.success_rate if s.usage.call_count >= 3 else 0.0
        fresh = 0.0
        last = s.usage.last_used_at
        if last is not None:
            # Accept naive datetimes loaded from Mongo by treating them as UTC.
            if last.tzinfo is None:
                last = last.replace(tzinfo=timezone.utc)
            age_days = max((now - last).total_seconds() / 86400.0, 0.0)
            # 1.0 for fresh (today), ~0 after a month.
            fresh = max(0.0, 1.0 - age_days / 30.0)

        overlap = 0.0
        if q_tagset:
            s_tagset = {t.strip().lower() for t in (s.tags or []) if t}
            if s_tagset:
                overlap = len(q_tagset & s_tagset) / len(q_tagset)

        return (
            cos * 1.0
            + rate * _W_RATE
            + fresh * _W_FRESH
            + overlap * _W_TAG_OVERLAP
        )

    return sorted(skills, key=total, reverse=True)
