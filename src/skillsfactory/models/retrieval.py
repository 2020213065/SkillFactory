"""Retriever-facing request / response models (SDK.get_skills)."""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from skillsfactory.models.common import RetrievalMode, SkillCategory, SkillType
from skillsfactory.models.skill import SkillSummary


class GetSkillsQuery(BaseModel):
    """Structural validator for ``GET /v1/skills``."""

    query: str = Field(..., min_length=2, max_length=500)
    category: SkillCategory | None = None
    skill_type: SkillType | None = None     # v2: orthogonal action facet filter
    tags: list[str] = Field(default_factory=list, max_length=8)  # v2: rerank signal
    n: int = Field(3, ge=1, le=20)
    mode: RetrievalMode = RetrievalMode.top_n

    model_config = ConfigDict(use_enum_values=True)


class GetSkillsResponse(BaseModel):
    mode: RetrievalMode
    results: list[SkillSummary]
    latency_ms: float

    model_config = ConfigDict(use_enum_values=True)
