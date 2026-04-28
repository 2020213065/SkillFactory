"""Skill domain model — the central document stored in MongoDB.

A *Skill* is a versioned, immutable-on-publish knowledge asset. Every meaningful
change creates a new ``(skill_id, version)`` pair; the ``is_latest`` flag is
used as a cheap pointer instead of a separate "current pointer" collection.

Key invariants (enforced in Step 5 on write):
* exactly one document per ``skill_id`` carries ``is_latest=True``;
* ``version`` monotonically increases per ``skill_id``;
* ``category`` must be one of :class:`SkillCategory`.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from skillsfactory.models.common import (
    FailureReasonType,
    SkillCategory,
    SkillStatus,
    SkillType,
    canonical_category,
    utc_now,
)

# ---------------------------------------------------------------- sub-models


class UsageStats(BaseModel):
    """Rolling call / success counters. Updated by ``report_usage``."""

    call_count: int = 0
    success_count: int = 0
    last_used_at: datetime | None = None

    @property
    def success_rate(self) -> float:
        if self.call_count == 0:
            return 0.0
        return round(self.success_count / self.call_count, 4)


class Constraint(BaseModel):
    """A single external-constraint lesson learned from production failures.

    Populated when SDK.report_usage is called with
    ``failure_reason_type == external_constraint``. The Constraint Digest
    daemon periodically compacts these into the SKILL.md body.
    """

    text: str = Field(..., min_length=3, max_length=500)
    source_session_id: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    digested: bool = False  # True after Constraint Digest daemon merged it


class Reference(BaseModel):
    """Side-car asset referenced by SKILL.md (e.g. references/api_docs.md)."""

    path: str = Field(..., min_length=1, max_length=200)
    title: str = Field(default="", max_length=200)
    sha256: str | None = None


# ----------------------------------------------------------------- main doc


class Skill(BaseModel):
    """Canonical Skill document (one BSON document per (skill_id, version))."""

    model_config = ConfigDict(use_enum_values=True)

    # identity
    skill_id: str = Field(..., min_length=3, max_length=64, pattern=r"^[a-z0-9\-]+$")
    version: int = Field(1, ge=1)
    is_latest: bool = True

    # content
    name: str = Field(..., min_length=3, max_length=64)
    description: str = Field(..., min_length=8, max_length=500)
    category: SkillCategory
    skill_type: SkillType = SkillType.how_to  # v2 taxonomy — orthogonal action facet
    tags: list[str] = Field(default_factory=list, max_length=8)
    skill_md: str = Field(..., min_length=20)
    references: list[Reference] = Field(default_factory=list)
    constraints: list[Constraint] = Field(default_factory=list)

    # lifecycle
    status: SkillStatus = SkillStatus.active
    tenant_id: str = "default"

    # stats
    usage: UsageStats = Field(default_factory=UsageStats)

    # bookkeeping
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    created_by: str | None = None           # "creator_agent" / "manual" / user
    supersedes: str | None = None           # previous skill_id if merged
    source_event_ids: list[str] = Field(default_factory=list)

    # ---- validators --------------------------------------------------------
    @field_validator("tags")
    @classmethod
    def _tags_lower_unique(cls, v: list[str]) -> list[str]:
        seen: dict[str, None] = {}
        for t in v:
            s = t.strip().lower()
            if not s:
                continue
            if len(s) > 32:
                raise ValueError(f"tag too long: {s!r}")
            seen.setdefault(s, None)
        return list(seen.keys())

    # ---- mongo helpers -----------------------------------------------------
    def to_mongo(self) -> dict[str, Any]:
        """Serialise to a BSON-friendly ``dict`` with ``_id`` composite key."""
        d = self.model_dump(mode="python")
        d["_id"] = f"{self.skill_id}:{self.version}"
        return d

    @classmethod
    def from_mongo(cls, doc: dict[str, Any]) -> "Skill":
        """Rehydrate from a Mongo document, tolerating the synthetic ``_id``.

        v2 taxonomy compatibility layer
        -------------------------------
        Old docs may carry the deprecated ``category`` values
        (``backend_dev`` / ``frontend_dev`` / ``business_flow`` /
        ``troubleshooting``) and no ``skill_type`` field. We quietly normalise:

        * ``category`` → the canonical v2 value via
          :func:`canonical_category`;
        * if the original category was ``troubleshooting`` and no
          ``skill_type`` was stored, default ``skill_type`` to
          :attr:`SkillType.troubleshooting`;
        * otherwise missing ``skill_type`` defaults to :attr:`SkillType.how_to`.

        This keeps Mongo writes and Python reads decoupled: we never rewrite
        old documents in place — the migration script :mod:`scripts.migrate_categories_v2`
        does that as a separate, idempotent pass.
        """
        payload = {k: v for k, v in doc.items() if k != "_id"}

        raw_cat = payload.get("category")
        canonical = canonical_category(raw_cat)
        if canonical is not None:
            payload["category"] = canonical.value

        # Infer skill_type for legacy rows that predate the v2 schema.
        if "skill_type" not in payload or payload.get("skill_type") in (None, ""):
            if isinstance(raw_cat, str) and raw_cat == "troubleshooting":
                payload["skill_type"] = SkillType.troubleshooting.value
            else:
                payload["skill_type"] = SkillType.how_to.value

        return cls.model_validate(payload)


# ----------------------------------------------------------------- redirect


class SkillRedirect(BaseModel):
    """Permanent ``from → to`` mapping created when skills are merged."""

    from_skill_id: str
    to_skill_id: str
    reason: Literal["merged", "renamed", "split"] = "merged"
    created_at: datetime = Field(default_factory=utc_now)


# ---------------------------------------------------- request / response DTOs
# These are the public surface consumed by the FastAPI router and the SDK.
# Keeping them next to the domain model avoids duplicate source of truth.


class SkillSummary(BaseModel):
    """Lightweight view used in list / search responses (no ``skill_md``)."""

    skill_id: str
    name: str
    version: int
    description: str
    category: SkillCategory
    skill_type: SkillType = SkillType.how_to
    tags: list[str] = Field(default_factory=list)
    success_rate: float = 0.0
    call_count: int = 0
    updated_at: datetime | None = None

    model_config = ConfigDict(use_enum_values=True)

    @classmethod
    def from_skill(cls, s: Skill) -> "SkillSummary":
        return cls(
            skill_id=s.skill_id,
            name=s.name,
            version=s.version,
            description=s.description,
            category=SkillCategory(s.category)
            if not isinstance(s.category, SkillCategory)
            else s.category,
            skill_type=SkillType(s.skill_type)
            if not isinstance(s.skill_type, SkillType)
            else s.skill_type,
            tags=s.tags,
            success_rate=s.usage.success_rate,
            call_count=s.usage.call_count,
            updated_at=s.updated_at,
        )


class SkillDetail(SkillSummary):
    """Full payload including the SKILL.md body and side-car metadata."""

    skill_md: str = ""
    references: list[Reference] = Field(default_factory=list)
    constraints: list[Constraint] = Field(default_factory=list)
    status: SkillStatus = SkillStatus.active

    @classmethod
    def from_skill(cls, s: Skill) -> "SkillDetail":  # type: ignore[override]
        base = SkillSummary.from_skill(s).model_dump()
        base.update(
            skill_md=s.skill_md,
            references=s.references,
            constraints=s.constraints,
            status=SkillStatus(s.status)
            if not isinstance(s.status, SkillStatus)
            else s.status,
        )
        return cls.model_validate(base)


class SkillCreateRequest(BaseModel):
    """Manual skill creation payload (used before Creator Agent is wired)."""

    name: str = Field(..., min_length=3, max_length=64, pattern=r"^[a-z0-9\-]+$")
    description: str = Field(..., min_length=8, max_length=500)
    category: SkillCategory
    skill_type: SkillType = SkillType.how_to
    tags: list[str] = Field(default_factory=list, max_length=8)
    skill_md: str = Field(..., min_length=20)
    references: list[Reference] = Field(default_factory=list)

    model_config = ConfigDict(use_enum_values=True)


class SkillPatchRequest(BaseModel):
    """Atomic fuzzy-patch request (Updater Agent hook)."""

    expected_version: int = Field(..., ge=1)
    patches: list[dict[str, str]] = Field(
        ...,
        description="Ordered list of {old_text, new_text} pairs.",
        min_length=1,
    )

    @field_validator("patches")
    @classmethod
    def _shape(cls, v: list[dict[str, str]]) -> list[dict[str, str]]:
        for i, p in enumerate(v):
            if set(p.keys()) != {"old_text", "new_text"}:
                raise ValueError(
                    f"patches[{i}] must contain exactly 'old_text' and 'new_text'"
                )
            if not p["old_text"]:
                raise ValueError(f"patches[{i}].old_text must not be empty")
        return v


# ---------------------------------------------------------- usage reporting


class ReportUsageRequest(BaseModel):
    """SDK.report_usage payload, consumed by the Lifecycle module."""

    skill_id: str
    success: bool
    failure_reason_type: FailureReasonType | None = None
    failure_reason: str | None = Field(default=None, max_length=500)
    external_constraint: str | None = Field(default=None, max_length=500)
    agent_id: str | None = None
    session_id: str | None = None

    model_config = ConfigDict(use_enum_values=True)


class ReportUsageResponse(BaseModel):
    accepted: bool
    new_success_rate: float | None = None
