"""Dedup Inspector — flag near-duplicate skills as ``needs_merge``.

Weekly cron (``0 2 * * 0`` by default). Emits pair-wise similarity reports
into the ``dedup_reports`` collection AND flips the status of involved
skills to :attr:`SkillStatus.needs_merge`. Actual merging happens by
hand or by the future Merge Agent — we *only* surface candidates.

Algorithm
---------
We reuse the Faiss index that the retriever already keeps hot:

1. Fetch every ``is_latest=True`` skill_id.
2. For each skill, grab its vector from Faiss (if present) and run a
   top-K search against the whole index.
3. Drop self-matches; keep pairs whose cosine similarity ≥
   ``similarity_threshold`` (default 0.85) and whose ids appear in
   lexicographic ``(a, b)`` order to dedupe the pair report.
4. Persist the reports; ``$set`` status on both skills.

If Faiss can't retrieve a skill's stored vector (e.g. it was never
embedded because ``kimi_api_key`` is missing), we skip that skill with
a log line — no crash.
"""
from __future__ import annotations

from typing import Any

from skillsfactory.container import Container
from skillsfactory.logging_setup import get_logger
from skillsfactory.models import SkillStatus, utc_now

log = get_logger(__name__)


_REPORTS_COLLECTION = "dedup_reports"


class DedupInspector:
    """Scheduled near-duplicate detector."""

    def __init__(self, container: Container, *, cfg: dict[str, Any] | None = None) -> None:
        self._c = container
        cfg = cfg or container.settings.lifecycle.get("dedup_inspector", {}) or {}
        self._enabled: bool = bool(cfg.get("enabled", True))
        self._threshold: float = float(cfg.get("similarity_threshold", 0.85))
        self._top_k: int = int(cfg.get("top_k", 5))
        # Cap per-run work so a 100k-skill catalog can't deadlock us.
        self._max_pairs: int = int(cfg.get("max_pairs_per_run", 500))

    @property
    def enabled(self) -> bool:
        return self._enabled

    async def run_once(self) -> dict[str, Any]:
        """Scan the catalog once; return a report ``{scanned, pairs, flagged}``."""
        if not self._enabled:
            return {"scanned": 0, "pairs": [], "flagged": [], "skipped": "disabled"}

        mongo = self._c.mongo
        faiss = self._c.faiss
        if faiss is None or faiss.size == 0:
            log.info("dedup_inspector.faiss_empty_skip")
            return {"scanned": 0, "pairs": [], "flagged": [], "skipped": "no_vectors"}

        # 1. Pull every latest skill_id. We only need ids + name for logging.
        cur = mongo.collection(mongo.C_SKILLS).find(
            {"is_latest": True}, {"skill_id": 1, "name": 1, "status": 1}
        )
        skills: dict[str, dict[str, Any]] = {}
        async for doc in cur:
            skills[doc["skill_id"]] = doc

        scanned = len(skills)
        pairs_seen: set[tuple[str, str]] = set()
        reports: list[dict[str, Any]] = []

        # 2. Pairwise similarity. We rely on the faiss store's private
        #    reverse map to fetch each skill's existing vector. Rebuilding
        #    embeddings on every scan would cost real money; the vector
        #    lives in faiss precisely so we can reuse it.
        for sid in skills:
            vec = _get_stored_vector(faiss, sid)
            if vec is None:
                log.info("dedup_inspector.no_vector_skip", skill_id=sid)
                continue
            hits = await faiss.search(vec, self._top_k + 1)
            for other_id, score in hits:
                if other_id == sid:
                    continue
                if other_id not in skills:
                    continue  # drifted: vector exists but doc gone
                if score < self._threshold:
                    continue
                a, b = sorted((sid, other_id))
                if (a, b) in pairs_seen:
                    continue
                pairs_seen.add((a, b))
                reports.append({"a": a, "b": b, "score": round(float(score), 4)})
                if len(reports) >= self._max_pairs:
                    break
            if len(reports) >= self._max_pairs:
                break

        if not reports:
            log.info("dedup_inspector.no_duplicates", scanned=scanned)
            return {"scanned": scanned, "pairs": [], "flagged": []}

        # 3. Persist the reports (one doc per pair, idempotent by compound id).
        now = utc_now()
        coll = mongo.collection(_REPORTS_COLLECTION)
        for r in reports:
            _id = f"{r['a']}::{r['b']}"
            try:
                await coll.insert_one(
                    {
                        "_id": _id,
                        "a": r["a"],
                        "b": r["b"],
                        "score": r["score"],
                        "threshold": self._threshold,
                        "created_at": now,
                        "resolved": False,
                    }
                )
            except Exception as e:  # noqa: BLE001 — duplicate key means already seen
                log.info("dedup_inspector.report_duplicate", pair=_id, error=str(e))

        # 4. Flip status on every involved skill (idempotent; we skip
        #    skills that are not currently 'active' so we don't overwrite
        #    'archived' or 'deprecated' flags).
        flagged: list[str] = []
        involved = {sid for r in reports for sid in (r["a"], r["b"])}
        for sid in involved:
            cur_status = skills[sid].get("status")
            if cur_status not in (SkillStatus.active.value, None):
                continue
            await mongo.collection(mongo.C_SKILLS).update_one(
                {"skill_id": sid, "is_latest": True},
                {
                    "$set": {
                        "status": SkillStatus.needs_merge.value,
                        "updated_at": utc_now(),
                    }
                },
            )
            flagged.append(sid)

        log.info(
            "dedup_inspector.done",
            scanned=scanned,
            pairs=len(reports),
            flagged=len(flagged),
            threshold=self._threshold,
        )
        return {
            "scanned": scanned,
            "pairs": reports,
            "flagged": flagged,
            "threshold": self._threshold,
        }


# -------------------------------------------------------------- vector helper


def _get_stored_vector(faiss_store: Any, skill_id: str):
    """Fetch a skill's stored vector from the Faiss wrapper.

    The :class:`FaissStore` does not expose a public ``get_vector`` method
    (we didn't need one until now), but its internal ``_reverse`` map and
    the underlying ``IndexFlatIP`` make this trivial. We keep the coupling
    explicit in a helper so future refactors of FaissStore can surface a
    proper API.
    """
    try:
        import faiss  # type: ignore
        import numpy as np
    except Exception:  # pragma: no cover — faiss is a hard dep, only skip in weird envs
        return None

    reverse = getattr(faiss_store, "_reverse", None)
    if not reverse or skill_id not in reverse:
        return None
    idx = reverse[skill_id]
    size = faiss_store.size
    dim = faiss_store._dim  # type: ignore[attr-defined]
    if size == 0:
        return None
    try:
        vectors = faiss.rev_swig_ptr(
            faiss_store._index.get_xb(), size * dim  # type: ignore[attr-defined]
        ).reshape(size, dim)
        return np.asarray(vectors[idx], dtype="float32").copy()
    except Exception as e:  # noqa: BLE001
        log.warning("dedup_inspector.vector_fetch_failed", skill_id=skill_id, error=str(e))
        return None
