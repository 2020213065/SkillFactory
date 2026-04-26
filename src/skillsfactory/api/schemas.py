"""Backwards-compatible DTO re-exports.

Historically this module owned the request/response schemas used by the
FastAPI routers. Starting with Step 4 the canonical definitions live under
:mod:`skillsfactory.models`; this file stays as a thin re-export so that the
router modules (and any downstream SDK / tests) keep importing from the same
path.

Do **not** add new models here — put them next to the domain model they belong
to in :mod:`skillsfactory.models` instead.
"""
from __future__ import annotations

from skillsfactory.models import (
    EventIngestRequest,
    EventIngestResponse,
    GetSkillsQuery,
    GetSkillsResponse,
    ReportUsageRequest,
    ReportUsageResponse,
    SkillCreateRequest,
    SkillDetail,
    SkillPatchRequest,
    SkillSummary,
)
from pydantic import BaseModel


# --------------------------------------------------------------------- admin
# Kept here because they're only used by the admin router — lifting them into
# `models/` would pollute the domain surface for no benefit.


class AdminReindexResponse(BaseModel):
    scheduled: bool
    message: str


class APIError(BaseModel):
    error: str
    detail: str | None = None


__all__ = [
    "AdminReindexResponse",
    "APIError",
    "EventIngestRequest",
    "EventIngestResponse",
    "GetSkillsQuery",
    "GetSkillsResponse",
    "ReportUsageRequest",
    "ReportUsageResponse",
    "SkillCreateRequest",
    "SkillDetail",
    "SkillPatchRequest",
    "SkillSummary",
]
