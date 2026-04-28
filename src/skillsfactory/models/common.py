"""Shared enums and tiny primitives used across all domain models.

Kept deliberately framework-agnostic (no Mongo / FastAPI imports) so it can be
re-used by workers, CLI and the future SDK without dragging heavy deps.
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum


def utc_now() -> datetime:
    """Timezone-aware UTC timestamp. Mongo stores this as BSON ``date``."""
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------- enums


class SkillCategory(str, Enum):
    """Top-level *technical domain* categories — v2 taxonomy.

    v2 change log (2026-04-28, see docs/ARCHITECTURE.md §分类体系):

    * L1 收敛到 6 类纯领域维度：devops / data_eng / backend / frontend /
      ai_agent / security。``business_flow`` 归入 ``backend``。
    * ``troubleshooting`` 作为"动作维"升级到独立的 :class:`SkillType`。
    * 老 4 个枚举值（``backend_dev`` / ``frontend_dev`` / ``business_flow`` /
      ``troubleshooting``）保留在 enum 中供历史数据读回，:func:`canonical_category`
      在 ``Skill.from_mongo`` 路径上做别名映射，最终返回 6 个 canonical 值之一。

    YAML ``config/categories.yaml`` 是关键词的唯一来源；两套旧值不在 YAML
    中出现，Creator / Updater planner 也只从新 6 类里挑选。
    """

    # ---- canonical v2 values ---------------------------------------------
    devops = "devops"
    data_eng = "data_eng"
    backend = "backend"
    frontend = "frontend"
    ai_agent = "ai_agent"
    security = "security"

    # ---- deprecated, read-only aliases (preserved for backward compat) ---
    backend_dev = "backend_dev"          # → backend
    frontend_dev = "frontend_dev"        # → frontend
    business_flow = "business_flow"      # → backend
    troubleshooting = "troubleshooting"  # → backend (and skill_type=troubleshooting)


# Ordered set of the canonical v2 L1 values (for validators / migrations).
CANONICAL_CATEGORIES: tuple[SkillCategory, ...] = (
    SkillCategory.devops,
    SkillCategory.data_eng,
    SkillCategory.backend,
    SkillCategory.frontend,
    SkillCategory.ai_agent,
    SkillCategory.security,
)


# Deprecated → canonical map, used on read to quietly normalise old docs.
_CATEGORY_ALIASES: dict[str, SkillCategory] = {
    "backend_dev": SkillCategory.backend,
    "frontend_dev": SkillCategory.frontend,
    "business_flow": SkillCategory.backend,
    "troubleshooting": SkillCategory.backend,
}


def canonical_category(value: str | SkillCategory | None) -> SkillCategory | None:
    """Normalise a raw category string / enum to the canonical v2 value.

    ``None``/empty → ``None``; unknown non-alias value → ``None`` (callers
    decide whether to fall back to a default).
    """
    if value is None:
        return None
    raw = value.value if isinstance(value, SkillCategory) else str(value)
    if not raw:
        return None
    if raw in _CATEGORY_ALIASES:
        return _CATEGORY_ALIASES[raw]
    try:
        return SkillCategory(raw)
    except ValueError:
        return None


class SkillType(str, Enum):
    """Orthogonal "action" facet introduced in the v2 taxonomy.

    Together with :class:`SkillCategory` it gives every skill a 2-D location
    (``category × skill_type``). Free-form ``Skill.tags`` stay as the third
    facet and are additionally consumed by the retriever / value_judge.
    """

    how_to = "how_to"
    troubleshooting = "troubleshooting"
    best_practice = "best_practice"
    reference = "reference"


class SkillStatus(str, Enum):
    """Lifecycle state machine used by the Archiver / Lifecycle daemon."""

    active = "active"
    needs_split = "needs_split"       # size_monitor verdict
    needs_merge = "needs_merge"       # dedup_inspector verdict
    deprecated = "deprecated"         # superseded but still resolvable
    archived = "archived"             # usage too low / retired


class FailureReasonType(str, Enum):
    """Classification returned by SDK.report_usage on failure."""

    skill_bug = "skill_bug"                     # the skill itself is wrong
    external_constraint = "external_constraint"  # env / permission / quota
    user_error = "user_error"                   # caller misuse
    unknown = "unknown"


class TriggerType(str, Enum):
    """Event categories consumed by the Trigger Engine (Step 7)."""

    tool_call = "tool_call"
    turn_complete = "turn_complete"
    session_idle = "session_idle"
    manual_summarize = "manual_summarize"


class EvalVerdict(str, Enum):
    """value_judge outcome for a given snapshot."""

    discard = "discard"            # score < discard_threshold
    candidate = "candidate"        # gray zone, goes to candidate_pool
    immediate = "immediate"        # ready for Creator/Updater
    needs_llm = "needs_llm"        # rule score fell in llm_fallback gray zone


class RetrievalMode(str, Enum):
    top_n = "top_n"
    best_pick = "best_pick"
