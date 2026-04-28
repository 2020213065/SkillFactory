"""value_judge output models and candidate-pool records.

Populated by the Evaluator (Step 6) and consumed by Creator / Updater agents.
These models are kept in a separate file so that the Evaluator can be shipped
independently of the Skill write-path.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from skillsfactory.models.common import EvalVerdict, SkillCategory, SkillType, utc_now


class SignalHit(BaseModel):
    """Single signal contribution inside a :class:`DimensionScore`."""

    name: str
    score: float                       # already clamped to dimension.weight
    matched: bool = True
    detail: str | None = None          # e.g. "matched 4 tool_calls"


class DimensionScore(BaseModel):
    name: str                           # e.g. "reproducibility"
    weight: float
    score: float                        # 0 .. weight
    signals: list[SignalHit] = Field(default_factory=list)


class EvalReport(BaseModel):
    """Final verdict produced by value_judge for one snapshot."""

    snapshot_id: str                    # event_id or digest hash
    total_score: float                  # 0 .. sum(weight)
    max_score: float                    # sum(weight), usually 10.0
    verdict: EvalVerdict
    category_guess: SkillCategory | None = None
    skill_type_guess: SkillType | None = None   # v2: orthogonal action facet
    dimensions: list[DimensionScore] = Field(default_factory=list)
    llm_fallback_used: bool = False
    llm_fallback_verdict: EvalVerdict | None = None
    created_at: datetime = Field(default_factory=utc_now)

    model_config = ConfigDict(use_enum_values=True)


class CandidatePoolEntry(BaseModel):
    """Gray-zone snapshot parked until it accumulates enough neighbours.

    Stored in the ``candidate_pool`` collection with a 72h TTL (see
    ``value_judge.candidate_pool.ttl_hours`` in config).
    """

    candidate_id: str                   # event_id or generated
    cluster_id: str                     # assigned by similarity clustering
    embedding_id: str                   # key into embedding cache / faiss
    eval_report: EvalReport
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)

    def to_mongo(self) -> dict[str, Any]:
        d = self.model_dump(mode="python")
        d["_id"] = d.pop("candidate_id")
        return d

    @classmethod
    def from_mongo(cls, doc: dict[str, Any]) -> "CandidatePoolEntry":
        payload = dict(doc)
        payload["candidate_id"] = payload.pop("_id")
        return cls.model_validate(payload)
