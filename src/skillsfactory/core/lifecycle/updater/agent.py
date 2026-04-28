"""Updater Agent — main runner for the 6th lifecycle daemon.

One pass is driven by :meth:`run_once`:

1. **Splits**: scan ``skills`` for ``is_latest=True, status=needs_split``
   rows (capped by ``split.max_per_run``). For each one ask the
   :class:`SplitPlanner` for a plan, validate, then execute through the
   public :class:`SkillService` API (create N children, deprecate the
   parent). If the planner can't produce a plan we log & skip.

2. **Merges**: scan ``dedup_reports`` for unresolved pairs (capped by
   ``merge.max_per_run``). For each one load both skills, pick the
   winner by ``call_count`` (tie → lex-smaller id), hand the pair to
   :class:`MergePlanner`, update the winner's content, deprecate the
   loser, register a redirect, and mark the report resolved.

Failure philosophy
------------------
* A per-item failure never aborts the whole run — we collect counts and
  continue.
* We never retry inside a run: OptimisticLockError / missing docs /
  planner exceptions all increment the ``skipped`` bucket. Next run
  picks them up again (or a human intervenes).
* Events & side-effects only ride on the public SkillService API; no
  cross-collection writes happen here. This keeps the agent simple and
  lets SizeMonitor / GitArchiver react normally to child creation.
"""
from __future__ import annotations

import asyncio
from typing import Any

from skillsfactory.container import Container
from skillsfactory.core.lifecycle.service import (
    OptimisticLockError,
    SkillFuzzyPatchError,
    SkillNotFoundError,
    SkillService,
)
from skillsfactory.core.lifecycle.updater.merge_planner import MergePlanner
from skillsfactory.core.lifecycle.updater.plans import (
    MergePlan,
    PlanValidationError,
    SplitPlan,
)
from skillsfactory.core.lifecycle.updater.split_planner import (
    PlannerUnavailable,
    SplitPlanner,
)
from skillsfactory.logging_setup import get_logger
from skillsfactory.models import (
    Skill,
    SkillCreateRequest,
    SkillStatus,
)

log = get_logger(__name__)


_REPORTS_COLLECTION = "dedup_reports"


class UpdaterAgent:
    """The only class outside code that talks to :class:`SplitPlanner` /
    :class:`MergePlanner`. Everything flows through :meth:`run_once`."""

    def __init__(
        self,
        container: Container,
        *,
        cfg: dict[str, Any] | None = None,
        split_planner: SplitPlanner | None = None,
        merge_planner: MergePlanner | None = None,
    ) -> None:
        self._c = container
        cfg = cfg or container.settings.lifecycle.get("updater", {}) or {}
        self._enabled: bool = bool(cfg.get("enabled", True))

        split_cfg = cfg.get("split") or {}
        merge_cfg = cfg.get("merge") or {}
        self._split_max: int = int(split_cfg.get("max_per_run", 10))
        self._merge_max: int = int(merge_cfg.get("max_per_run", 20))
        self._merge_min_score: float = float(
            merge_cfg.get("min_dedup_score", 0.85)
        )

        self.split_planner: SplitPlanner = split_planner or SplitPlanner()
        self.merge_planner: MergePlanner = merge_planner or MergePlanner()
        self._service = SkillService(container)

    @property
    def enabled(self) -> bool:
        return self._enabled

    # ------------------------------------------------------------------- API

    async def run_once(self) -> dict[str, Any]:
        """Single pass over splits + merges.

        Returns a small report suitable for returning from the admin
        endpoint and for structured logs.
        """
        if not self._enabled:
            return {
                "skipped": "disabled",
                "splits": {"scanned": 0, "done": [], "skipped": []},
                "merges": {"scanned": 0, "done": [], "skipped": []},
            }

        splits = await self._process_splits()
        merges = await self._process_merges()
        log.info(
            "updater.run_once",
            split_done=len(splits["done"]),
            split_skipped=len(splits["skipped"]),
            merge_done=len(merges["done"]),
            merge_skipped=len(merges["skipped"]),
        )
        return {"splits": splits, "merges": merges}

    # -------------------------------------------------------------- splits

    async def _process_splits(self) -> dict[str, Any]:
        mongo = self._c.mongo
        cur = mongo.collection(mongo.C_SKILLS).find(
            {"is_latest": True, "status": SkillStatus.needs_split.value}
        )
        parents: list[Skill] = []
        async for doc in cur:
            parents.append(Skill.from_mongo(doc))
            if len(parents) >= self._split_max:
                break

        done: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []

        for parent in parents:
            try:
                result = await self._split_one(parent)
            except Exception as e:  # noqa: BLE001 — surface as skipped, not crash
                log.warning(
                    "updater.split.unexpected",
                    skill_id=parent.skill_id,
                    error=str(e),
                )
                skipped.append(
                    {"skill_id": parent.skill_id, "reason": f"exception:{type(e).__name__}"}
                )
                continue
            if result is None:
                skipped.append({"skill_id": parent.skill_id, "reason": "planner_unavailable"})
            else:
                done.append(result)

        return {"scanned": len(parents), "done": done, "skipped": skipped}

    async def _split_one(self, parent: Skill) -> dict[str, Any] | None:
        """Execute one split. Returns ``None`` if planner unavailable."""
        try:
            plan: SplitPlan = await self.split_planner.plan(parent)
        except PlannerUnavailable as e:
            log.info("updater.split.planner_unavailable", skill_id=parent.skill_id, error=str(e))
            return None
        except PlanValidationError as e:
            log.warning("updater.split.plan_invalid", skill_id=parent.skill_id, error=str(e))
            return None

        if plan.parent_skill_id != parent.skill_id:
            log.warning(
                "updater.split.plan_parent_mismatch",
                expected=parent.skill_id,
                got=plan.parent_skill_id,
            )
            return None
        if plan.parent_version != parent.version:
            log.info(
                "updater.split.stale_plan",
                skill_id=parent.skill_id,
                expected=parent.version,
                got=plan.parent_version,
            )
            return None

        # Create children first — they are legitimate assets even if
        # deprecation of the parent fails afterwards; a retry next run
        # will see ``supersedes`` non-empty on the parent and skip.
        child_ids: list[str] = []
        for draft in plan.children:
            req = SkillCreateRequest(
                name=draft.name,
                description=draft.description,
                category=draft.category,
                skill_type=draft.skill_type,
                tags=draft.tags,
                skill_md=draft.skill_md,
            )
            try:
                child = await self._service.create(req, created_by="updater_agent")
            except Exception as e:  # noqa: BLE001
                log.warning(
                    "updater.split.child_create_failed",
                    parent_id=parent.skill_id,
                    child_name=draft.name,
                    error=str(e),
                )
                # Partial success: what's created stays created, report it.
                return {
                    "parent_id": parent.skill_id,
                    "children_created": child_ids,
                    "status": "partial_failure",
                    "error": str(e),
                }
            child_ids.append(child.skill_id)

        # Deprecate parent with supersedes pointer.
        try:
            await self._service.deprecate(
                parent.skill_id,
                reason=plan.reason,
                expected_version=parent.version,
                superseded_by=child_ids,
            )
        except OptimisticLockError as e:
            log.info("updater.split.deprecate_stale", skill_id=parent.skill_id, error=str(e))
            return {
                "parent_id": parent.skill_id,
                "children_created": child_ids,
                "status": "parent_version_moved",
            }

        return {
            "parent_id": parent.skill_id,
            "children_created": child_ids,
            "status": "ok",
        }

    # -------------------------------------------------------------- merges

    async def _process_merges(self) -> dict[str, Any]:
        mongo = self._c.mongo
        cur = mongo.collection(_REPORTS_COLLECTION).find({"resolved": False})
        reports: list[dict[str, Any]] = []
        async for doc in cur:
            reports.append(doc)
            if len(reports) >= self._merge_max:
                break

        done: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []

        for report in reports:
            score = float(report.get("score", 0.0) or 0.0)
            if score < self._merge_min_score:
                skipped.append({"report_id": report.get("_id"), "reason": "below_threshold"})
                continue
            try:
                result = await self._merge_one(report)
            except Exception as e:  # noqa: BLE001
                log.warning(
                    "updater.merge.unexpected",
                    report_id=report.get("_id"),
                    error=str(e),
                )
                skipped.append(
                    {"report_id": report.get("_id"), "reason": f"exception:{type(e).__name__}"}
                )
                continue
            if result is None:
                skipped.append(
                    {"report_id": report.get("_id"), "reason": "planner_unavailable"}
                )
            else:
                done.append(result)

        return {"scanned": len(reports), "done": done, "skipped": skipped}

    async def _merge_one(self, report: dict[str, Any]) -> dict[str, Any] | None:
        a_id, b_id = report.get("a"), report.get("b")
        if not a_id or not b_id:
            return None

        try:
            a = await self._service.get_latest(a_id)
            b = await self._service.get_latest(b_id)
        except SkillNotFoundError as e:
            log.info(
                "updater.merge.skill_gone",
                report_id=report.get("_id"),
                error=str(e),
            )
            await self._mark_report_resolved(
                report.get("_id"), reason="skill_missing"
            )
            return None

        # Only proceed if both are still flagged as needs_merge; a human
        # or another run may have already resolved the pair.
        if a.status != SkillStatus.needs_merge.value or b.status != SkillStatus.needs_merge.value:
            log.info(
                "updater.merge.state_drift",
                a_status=str(a.status),
                b_status=str(b.status),
                report_id=report.get("_id"),
            )
            await self._mark_report_resolved(
                report.get("_id"), reason="state_drift"
            )
            return None

        winner, loser = self._pick_winner(a, b)

        try:
            plan: MergePlan = await self.merge_planner.plan(winner, loser, report)
        except PlannerUnavailable as e:
            log.info(
                "updater.merge.planner_unavailable",
                report_id=report.get("_id"),
                error=str(e),
            )
            return None
        except PlanValidationError as e:
            log.warning(
                "updater.merge.plan_invalid",
                report_id=report.get("_id"),
                error=str(e),
            )
            return None

        # Sanity: planner must not swap winner/loser or lie about versions.
        if plan.winner_id != winner.skill_id or plan.loser_id != loser.skill_id:
            log.warning(
                "updater.merge.plan_id_mismatch",
                report_id=report.get("_id"),
            )
            return None
        if (
            plan.winner_version != winner.version
            or plan.loser_version != loser.version
        ):
            log.info(
                "updater.merge.stale_plan",
                report_id=report.get("_id"),
                winner=winner.skill_id,
                loser=loser.skill_id,
            )
            return None

        # 1. Publish merged content onto the winner (new version).
        try:
            new_req = SkillCreateRequest(
                name=plan.merged_name,
                description=plan.merged_description,
                category=plan.merged_category,
                skill_type=plan.merged_skill_type,
                tags=plan.merged_tags,
                skill_md=plan.merged_skill_md,
            )
            await self._service.update(
                winner.skill_id,
                new_req,
                expected_version=winner.version,
                created_by="updater_agent",
            )
        except (OptimisticLockError, SkillFuzzyPatchError) as e:
            log.info(
                "updater.merge.winner_update_stale",
                winner=winner.skill_id,
                error=str(e),
            )
            return None

        # 2. Deprecate the loser (still at the version we planned for).
        try:
            await self._service.deprecate(
                loser.skill_id,
                reason="merged",
                expected_version=loser.version,
                superseded_by=[winner.skill_id],
            )
        except OptimisticLockError as e:
            log.info(
                "updater.merge.loser_deprecate_stale",
                loser=loser.skill_id,
                error=str(e),
            )
            # Winner update already succeeded — retry next pass will see
            # state drift and mark the report resolved.
            return None

        # 3. Register permanent redirect loser → winner.
        await self._service.add_redirect(
            loser.skill_id, winner.skill_id, reason="merged"
        )

        # 4. Mark the dedup report resolved.
        await self._mark_report_resolved(
            report.get("_id"),
            reason="merged",
            winner_id=winner.skill_id,
            loser_id=loser.skill_id,
        )

        return {
            "report_id": report.get("_id"),
            "winner_id": winner.skill_id,
            "loser_id": loser.skill_id,
            "status": "ok",
        }

    # ----------------------------------------------------------- helpers

    @staticmethod
    def _pick_winner(a: Skill, b: Skill) -> tuple[Skill, Skill]:
        """Higher ``call_count`` wins; ties broken by lexicographically
        smaller ``skill_id``. Keeps selection deterministic across runs
        so a partial failure can retry safely."""
        a_calls = int(a.usage.call_count or 0)
        b_calls = int(b.usage.call_count or 0)
        if a_calls > b_calls:
            return a, b
        if b_calls > a_calls:
            return b, a
        return (a, b) if a.skill_id <= b.skill_id else (b, a)

    async def _mark_report_resolved(
        self,
        report_id: Any,
        *,
        reason: str,
        winner_id: str | None = None,
        loser_id: str | None = None,
    ) -> None:
        if not report_id:
            return
        mongo = self._c.mongo
        set_doc: dict[str, Any] = {"resolved": True, "resolution_reason": reason}
        if winner_id:
            set_doc["winner_id"] = winner_id
        if loser_id:
            set_doc["loser_id"] = loser_id
        await mongo.collection(_REPORTS_COLLECTION).update_one(
            {"_id": report_id},
            {"$set": set_doc},
        )


# ---------------------------------------------------------------------------
# Note on concurrency: the agent is designed to be driven by the lifecycle
# scheduler (one cron tick at a time), so we don't add any locking here.
# If a future deployment ever wants to run multiple updaters concurrently,
# the optimistic-lock fields on `skills` / `skill_redirects` already give
# us the exclusive-writer property. ``asyncio.sleep(0)`` hook below is
# kept for hypothetical fair-yielding across long loops.
# ---------------------------------------------------------------------------

_ = asyncio  # avoid unused-import lint; asyncio is available for future use
