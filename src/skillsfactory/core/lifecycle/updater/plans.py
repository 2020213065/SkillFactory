"""Data classes describing the output of the Split / Merge planners.

These are the *contract* between LLM planning and actual Mongo writes:
planners produce one of these, agent validates, then calls
:class:`SkillService`. Keeping them as plain dataclasses (not Pydantic
BaseModel) avoids a hard dependency on Pydantic v2 validation nuances
and lets planners easily ``**kwargs``-splat parsed JSON.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from skillsfactory.models.common import SkillCategory, SkillType

# Same slug rule the Skill model enforces; replicated here so planners can
# fail fast without re-creating a Skill just to probe validation.
_SLUG_RE = re.compile(r"^[a-z0-9\-]+$")


class PlanValidationError(ValueError):
    """Raised when a planner returns something we refuse to apply."""


@dataclass
class ChildSkillDraft:
    """Shape for each of the skills produced by a split."""

    name: str                         # matches ``^[a-z0-9-]+$``, 3..64
    description: str                  # 8..500 chars
    category: SkillCategory
    # v2 taxonomy — orthogonal action facet. Defaults to the parent's
    # ``skill_type`` when the agent splats the draft; the planner itself
    # never chooses this value (it's inherited from the parent).
    skill_type: SkillType = SkillType.how_to
    tags: list[str] = field(default_factory=list)
    skill_md: str = ""                # >= 20 chars

    def validate(self) -> None:
        if not _SLUG_RE.match(self.name) or not (3 <= len(self.name) <= 64):
            raise PlanValidationError(f"child name invalid: {self.name!r}")
        if not (8 <= len(self.description) <= 500):
            raise PlanValidationError(
                f"child description length {len(self.description)} out of range"
            )
        if len(self.skill_md) < 20:
            raise PlanValidationError(
                f"child skill_md too short ({len(self.skill_md)} chars)"
            )
        if not isinstance(self.category, SkillCategory):
            raise PlanValidationError(
                f"child category must be SkillCategory, got {type(self.category)!r}"
            )
        if not isinstance(self.skill_type, SkillType):
            raise PlanValidationError(
                f"child skill_type must be SkillType, got {type(self.skill_type)!r}"
            )
        if len(self.tags) > 8:
            raise PlanValidationError("child has more than 8 tags")


@dataclass
class SplitPlan:
    """Full plan for splitting one oversize parent into N children."""

    parent_skill_id: str
    parent_version: int               # optimistic-lock token
    children: list[ChildSkillDraft] = field(default_factory=list)
    reason: str = "needs_split"

    def validate(self) -> None:
        if not self.parent_skill_id:
            raise PlanValidationError("parent_skill_id missing")
        if self.parent_version < 1:
            raise PlanValidationError("parent_version must be >= 1")
        if not (2 <= len(self.children) <= 6):
            raise PlanValidationError(
                f"split must produce 2..6 children, got {len(self.children)}"
            )
        seen: set[str] = set()
        for i, c in enumerate(self.children):
            c.validate()
            if c.name in seen:
                raise PlanValidationError(
                    f"duplicate child name at index {i}: {c.name!r}"
                )
            seen.add(c.name)


@dataclass
class MergePlan:
    """Full plan for merging two duplicate skills into one winner."""

    winner_id: str
    winner_version: int               # optimistic-lock token
    loser_id: str
    loser_version: int                # optimistic-lock token
    merged_name: str
    merged_description: str
    merged_tags: list[str]
    merged_skill_md: str
    merged_category: SkillCategory
    # v2 taxonomy — inherits from the winner, never chosen by the LLM.
    merged_skill_type: SkillType = SkillType.how_to
    report_id: str = ""               # dedup_reports _id (a::b)
    reason: str = "needs_merge"

    def validate(self) -> None:
        if not self.winner_id or not self.loser_id:
            raise PlanValidationError("winner/loser id missing")
        if self.winner_id == self.loser_id:
            raise PlanValidationError("winner and loser must differ")
        if self.winner_version < 1 or self.loser_version < 1:
            raise PlanValidationError("version must be >= 1")
        if not _SLUG_RE.match(self.merged_name) or not (
            3 <= len(self.merged_name) <= 64
        ):
            raise PlanValidationError(
                f"merged name invalid: {self.merged_name!r}"
            )
        if not (8 <= len(self.merged_description) <= 500):
            raise PlanValidationError(
                f"merged description length {len(self.merged_description)} out of range"
            )
        if len(self.merged_skill_md) < 20:
            raise PlanValidationError(
                f"merged skill_md too short ({len(self.merged_skill_md)} chars)"
            )
        if not isinstance(self.merged_category, SkillCategory):
            raise PlanValidationError(
                "merged_category must be SkillCategory"
            )
        if not isinstance(self.merged_skill_type, SkillType):
            raise PlanValidationError(
                "merged_skill_type must be SkillType"
            )
        if len(self.merged_tags) > 8:
            raise PlanValidationError("merged_tags > 8")
        if not self.report_id:
            raise PlanValidationError("report_id missing")
