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
    """Eight fixed top-level categories, mirrors ``config/categories.yaml``.

    The enum is the single source of truth for *code*; the YAML file is the
    single source of truth for *keywords* / display names. Both must be kept
    in sync — a startup assertion in :pyfunc:`skillsfactory.config.get_settings`
    will be added when the admin UI lands.
    """

    devops = "devops"
    data_eng = "data_eng"
    backend_dev = "backend_dev"
    frontend_dev = "frontend_dev"
    ai_agent = "ai_agent"
    security = "security"
    business_flow = "business_flow"
    troubleshooting = "troubleshooting"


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
