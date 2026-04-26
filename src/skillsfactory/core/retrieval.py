"""Retriever — SDK.get_skills backbone.

Pipeline (立项书 §3.5)
------------------------------------------------
1. **Category pre-filter** (optional): when the caller provides a category,
   we fetch the ``is_latest=True`` skill_ids in that bucket from Mongo and
   pass them to Faiss as an allow-list.
2. **Vector search**: embed the query, search Faiss for up to ``n × 4``
   neighbours, return ``(skill_id, score)`` pairs.
3. **Rank**: light boost by ``success_rate`` and a tiny freshness term.
   This keeps the scoring transparent — no ML model, no cross-encoder.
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
from typing import Iterable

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

        # Step 2: optional category allow-list -------------------------------
        allowed: set[str] | None = None
        if q.category is not None:
            allowed = await self._ids_in_category(q.category)
            if not allowed:
                # No skills in the requested category yet — return empty
                # instead of hitting Faiss for nothing.
                return GetSkillsResponse(
                    mode=RetrievalMode(q.mode)
                    if isinstance(q.mode, str)
                    else q.mode,
                    results=[],
                    latency_ms=(perf_counter() - start) * 1000.0,
                )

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
        ranked = _rerank(skills, score_map)[: q.n]

        # Step 5: wrap in SummariesKimiAi ------------------------------------
        results = [SkillSummary.from_skill(s) for s in ranked]
        return GetSkillsResponse(
            mode=RetrievalMode(q.mode) if isinstance(q.mode, str) else q.mode,
            results=results,
            latency_ms=(perf_counter() - start) * 1000.0,
        )

    # ------------------------------------------------------------- helpers

    async def _ids_in_category(self, category: str) -> set[str]:
        mongo = self._c.mongo
        cur = mongo.collection(mongo.C_SKILLS).find(
            {"category": category, "is_latest": True},
            {"skill_id": 1, "_id": 0},
        )
        out: set[str] = set()
        async for doc in cur:
            sid = doc.get("skill_id")
            if sid:
                out.add(sid)
        return out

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


def _rerank(skills: list[Skill], score_map: dict[str, float]) -> list[Skill]:
    """Blend Faiss cosine score (primary) with success_rate and freshness.

    Formula (intentionally simple; MVP §3.5):

        total = cosine * 1.0
              + success_rate * 0.15
              + freshness_boost(last_used_at) * 0.05

    We compute it inline — no separate scorer class until multiple rankers
    need to coexist. ``score_map`` carries the pre-computed cosine.
    """
    now = utc_now()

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
        return cos * 1.0 + rate * 0.15 + fresh * 0.05

    return sorted(skills, key=total, reverse=True)
