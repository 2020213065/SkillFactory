"""Updater Agent — consumes ``needs_split`` / ``needs_merge`` states.

This is the 6th lifecycle daemon. Unlike the other five it is *responsible
for content*: it picks up skills flagged by Size Monitor / Dedup Inspector
and performs the actual restructuring through the public
:class:`~skillsfactory.core.lifecycle.service.SkillService` API.

Public surface is intentionally narrow — only :class:`UpdaterAgent` and
the planner exception types are re-exported.
"""
from __future__ import annotations

from skillsfactory.core.lifecycle.updater.agent import UpdaterAgent
from skillsfactory.core.lifecycle.updater.merge_planner import MergePlanner
from skillsfactory.core.lifecycle.updater.plans import (
    ChildSkillDraft,
    MergePlan,
    PlanValidationError,
    SplitPlan,
)
from skillsfactory.core.lifecycle.updater.split_planner import (
    PlannerUnavailable,
    SplitPlanner,
)

__all__ = [
    "UpdaterAgent",
    "SplitPlanner",
    "MergePlanner",
    "PlannerUnavailable",
    "PlanValidationError",
    "ChildSkillDraft",
    "SplitPlan",
    "MergePlan",
]
