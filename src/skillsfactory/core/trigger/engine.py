"""Trigger Engine — the loop that turns candidates into Skills.

High-level flow (per :meth:`TriggerEngine.run_once` invocation):

1. Load all rows from ``candidate_pool``.
2. Ask the :class:`Clusterer` for clusters that meet ``aggregate_trigger``.
3. For each ready cluster, hand it to :class:`CreatorAgent` to obtain a
   :class:`CreatorDraft`.
4. Persist through :class:`SkillService.create` (single source of truth for
   writes — so Mongo indexes, Faiss upserts, version mirror all reuse the
   existing code path).
5. Delete the consumed candidate rows so we don't re-create duplicates on
   the next tick.

The engine is defensive:

* Missing ``candidate_pool`` or no ready clusters → returns an empty report,
  **not** an error.
* A single cluster failure (LLM, validation, Mongo) is logged and skipped —
  the other clusters in the same run still go through.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from skillsfactory.config import Settings, get_settings
from skillsfactory.container import Container, get_container
from skillsfactory.core.lifecycle.service import SkillService
from skillsfactory.core.trigger.clusterer import Cluster, Clusterer
from skillsfactory.core.trigger.creator import CreatorAgent, CreatorDraft
from skillsfactory.logging_setup import get_logger
from skillsfactory.models import SkillCreateRequest
from skillsfactory.models.common import SkillCategory

log = get_logger(__name__)


# ---------------------------------------------------------------- report


@dataclass
class TriggerRunReport:
    """Summary returned by :meth:`TriggerEngine.run_once`."""

    clusters_examined: int = 0
    clusters_ready: int = 0
    skills_created: list[dict[str, Any]] = field(default_factory=list)
    clusters_skipped: list[dict[str, Any]] = field(default_factory=list)
    candidates_consumed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "clusters_examined": self.clusters_examined,
            "clusters_ready": self.clusters_ready,
            "skills_created": self.skills_created,
            "clusters_skipped": self.clusters_skipped,
            "candidates_consumed": self.candidates_consumed,
        }


# ---------------------------------------------------------------- engine


class TriggerEngine:
    """Drive the candidate→skill pipeline.

    The engine is stateless beyond the injected container; call
    :meth:`run_once` from a cron job or the admin route.
    """

    def __init__(
        self,
        container: Container | None = None,
        *,
        settings: Settings | None = None,
        clusterer: Clusterer | None = None,
        creator: CreatorAgent | None = None,
        skill_service: SkillService | None = None,
    ) -> None:
        self._c = container or get_container()
        self._s = settings or get_settings()

        cp_cfg = (self._s.value_judge or {}).get("candidate_pool", {}) or {}
        self._min_size = int(cp_cfg.get("aggregate_trigger", 3))
        self._dedup_threshold = float(cp_cfg.get("similarity_threshold", 0.85))

        self._clusterer = clusterer or Clusterer(
            min_size=self._min_size,
            dedup_threshold=self._dedup_threshold,
        )
        self._creator = creator or CreatorAgent(settings=self._s)
        self._skill_service = skill_service or SkillService(self._c)

    # ------------------------------------------------------------------ API

    async def run_once(self) -> TriggerRunReport:
        """Scan candidates, materialise any ready clusters, return a report."""
        report = TriggerRunReport()

        mongo = self._c.mongo
        if mongo is None:
            log.warning("trigger.run.mongo_unavailable")
            return report

        rows = await self._load_candidates(mongo)
        if not rows:
            log.info("trigger.run.no_candidates")
            return report

        # Distinct cluster ids for observability (examined count).
        distinct_clusters = {
            str(r.get("cluster_id") or "uncategorised") for r in rows
        }
        report.clusters_examined = len(distinct_clusters)

        ready = self._clusterer.cluster(rows)
        report.clusters_ready = len(ready)
        log.info(
            "trigger.run.clusters",
            examined=report.clusters_examined,
            ready=report.clusters_ready,
            total_candidates=len(rows),
        )

        for cluster in ready:
            try:
                created = await self._process_cluster(cluster)
            except Exception as e:  # noqa: BLE001 — never kill the run loop
                log.warning(
                    "trigger.cluster.failed",
                    cluster=cluster.cluster_id,
                    size=cluster.size,
                    error=str(e),
                )
                report.clusters_skipped.append(
                    {
                        "cluster_id": cluster.cluster_id,
                        "size": cluster.size,
                        "error": str(e),
                    }
                )
                continue

            if created is None:
                continue

            skill_doc, consumed = created
            report.skills_created.append(skill_doc)
            report.candidates_consumed += consumed

        return report

    # -------------------------------------------------------------- helpers

    async def _load_candidates(self, mongo: Any) -> list[dict[str, Any]]:
        """Pull every candidate_pool row. Volume is small (≤ a few hundred)."""
        coll = mongo.collection(mongo.C_CANDIDATES)
        rows: list[dict[str, Any]] = []
        cursor = coll.find({})
        async for doc in cursor:
            rows.append(doc)
        return rows

    async def _process_cluster(
        self, cluster: Cluster
    ) -> tuple[dict[str, Any], int] | None:
        """Draft → persist → cleanup. Returns (skill_summary, consumed_count)."""
        draft = await self._creator.draft(cluster)

        skill = await self._create_skill(draft)
        consumed = await self._purge_candidates(cluster)

        log.info(
            "trigger.skill.created",
            skill_id=skill["skill_id"],
            cluster=cluster.cluster_id,
            size=cluster.size,
            llm_used=draft.llm_used,
            consumed=consumed,
        )
        return skill, consumed

    async def _create_skill(self, draft: CreatorDraft) -> dict[str, Any]:
        """Persist the draft via :class:`SkillService.create` and return a summary."""
        req = SkillCreateRequest(
            name=draft.name,
            description=draft.description,
            category=draft.category,
            skill_type=draft.skill_type,
            tags=draft.tags,
            skill_md=draft.skill_md,
            references=[],
        )
        skill = await self._skill_service.create(req, created_by="creator_agent")
        # Tag provenance for observability — source_event_ids are cluster IDs.
        mongo = self._c.mongo
        if mongo is not None and draft.source_event_ids:
            try:
                await mongo.collection(mongo.C_SKILLS).update_one(
                    {"skill_id": skill.skill_id, "version": skill.version},
                    {"$set": {"source_event_ids": draft.source_event_ids}},
                )
            except Exception as e:  # noqa: BLE001
                log.warning(
                    "trigger.skill.source_tag_failed",
                    skill_id=skill.skill_id,
                    error=str(e),
                )

        cat_val = (
            skill.category.value
            if isinstance(skill.category, SkillCategory)
            else skill.category
        )
        return {
            "skill_id": skill.skill_id,
            "version": skill.version,
            "name": skill.name,
            "category": cat_val,
            "tags": skill.tags,
            "cluster_id": draft.category.value,
            "llm_used": draft.llm_used,
            "source_event_ids": draft.source_event_ids,
        }

    async def _purge_candidates(self, cluster: Cluster) -> int:
        """Remove the candidate_pool rows consumed by this cluster."""
        ids = cluster.candidate_ids
        if not ids:
            return 0
        mongo = self._c.mongo
        if mongo is None:
            return 0
        res = await mongo.collection(mongo.C_CANDIDATES).delete_many(
            {"_id": {"$in": ids}}
        )
        deleted = getattr(res, "deleted_count", 0) or 0
        return int(deleted)
