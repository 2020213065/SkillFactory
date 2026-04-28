"""Domain models for SkillsFactory.

Everything user-facing lives here so that the API layer, the SDK, the SQL-less
storage layer and the evaluation pipeline can agree on one source of truth.

Grouping:
    * :mod:`.common`    – enums, ``utc_now``, primitive types
    * :mod:`.skill`     – ``Skill`` document + create/patch/usage DTOs
    * :mod:`.event`     – event ingestion DTOs + stored document
    * :mod:`.retrieval` – SDK.get_skills query / response
    * :mod:`.eval`      – value_judge ``EvalReport`` + candidate pool entry
"""
from __future__ import annotations

from skillsfactory.models.common import (
    CANONICAL_CATEGORIES,
    EvalVerdict,
    FailureReasonType,
    RetrievalMode,
    SkillCategory,
    SkillStatus,
    SkillType,
    TriggerType,
    canonical_category,
    utc_now,
)
from skillsfactory.models.eval import (
    CandidatePoolEntry,
    DimensionScore,
    EvalReport,
    SignalHit,
)
from skillsfactory.models.event import Event, EventIngestRequest, EventIngestResponse
from skillsfactory.models.retrieval import GetSkillsQuery, GetSkillsResponse
from skillsfactory.models.skill import (
    Constraint,
    Reference,
    ReportUsageRequest,
    ReportUsageResponse,
    Skill,
    SkillCreateRequest,
    SkillDetail,
    SkillPatchRequest,
    SkillRedirect,
    SkillSummary,
    UsageStats,
)

__all__ = [
    # common
    "CANONICAL_CATEGORIES",
    "EvalVerdict",
    "FailureReasonType",
    "RetrievalMode",
    "SkillCategory",
    "SkillStatus",
    "SkillType",
    "TriggerType",
    "canonical_category",
    "utc_now",
    # skill
    "Constraint",
    "Reference",
    "ReportUsageRequest",
    "ReportUsageResponse",
    "Skill",
    "SkillCreateRequest",
    "SkillDetail",
    "SkillPatchRequest",
    "SkillRedirect",
    "SkillSummary",
    "UsageStats",
    # event
    "Event",
    "EventIngestRequest",
    "EventIngestResponse",
    # retrieval
    "GetSkillsQuery",
    "GetSkillsResponse",
    # eval
    "CandidatePoolEntry",
    "DimensionScore",
    "EvalReport",
    "SignalHit",
]
