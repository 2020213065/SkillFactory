"""Step 4: domain models — structural and round-trip tests.

These tests do NOT touch MongoDB. They exercise Pydantic validation, enum
defaults, Mongo ``to_mongo`` / ``from_mongo`` helpers and the
API-schemas re-export layer.
"""
from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from skillsfactory.api import schemas as api_schemas
from skillsfactory.models import (
    CandidatePoolEntry,
    DimensionScore,
    EvalReport,
    EvalVerdict,
    Event,
    EventIngestRequest,
    FailureReasonType,
    GetSkillsQuery,
    Reference,
    ReportUsageRequest,
    RetrievalMode,
    SignalHit,
    Skill,
    SkillCategory,
    SkillCreateRequest,
    SkillDetail,
    SkillPatchRequest,
    SkillStatus,
    SkillSummary,
    TriggerType,
    UsageStats,
)


# --------------------------------------------------------------------- Skill


def _valid_skill_kwargs() -> dict:
    return dict(
        skill_id="fix-docker-perm",
        name="fix-docker-perm",
        description="Fix docker volume permission issues on Linux hosts.",
        category=SkillCategory.devops,
        tags=["docker", "permission"],
        skill_md="# Fix docker perm\n\nSteps: chown the volume root.",
    )


def test_skill_defaults_and_success_rate_zero_when_no_calls() -> None:
    s = Skill(**_valid_skill_kwargs())
    assert s.version == 1
    assert s.is_latest is True
    assert s.status == SkillStatus.active.value  # use_enum_values
    assert s.usage.call_count == 0
    assert s.usage.success_rate == 0.0
    assert s.tenant_id == "default"
    assert isinstance(s.created_at, datetime)
    assert s.created_at.tzinfo is not None


def test_skill_id_pattern_rejected() -> None:
    kw = _valid_skill_kwargs()
    kw["skill_id"] = "BadID"
    with pytest.raises(ValidationError):
        Skill(**kw)


def test_skill_tags_lowercased_and_deduped() -> None:
    kw = _valid_skill_kwargs()
    kw["tags"] = ["Docker", "docker", "  PERMISSION  ", "permission"]
    s = Skill(**kw)
    assert s.tags == ["docker", "permission"]


def test_skill_to_mongo_and_back_roundtrip() -> None:
    s = Skill(**_valid_skill_kwargs())
    doc = s.to_mongo()
    assert doc["_id"] == "fix-docker-perm:1"
    restored = Skill.from_mongo(doc)
    assert restored.skill_id == s.skill_id
    assert restored.version == s.version
    assert restored.category == s.category
    assert restored.tags == s.tags


def test_usage_stats_success_rate_math() -> None:
    u = UsageStats(call_count=4, success_count=3)
    assert u.success_rate == 0.75


# ------------------------------------------------------------- Skill DTO


def test_skill_summary_from_skill_uses_usage_stats() -> None:
    s = Skill(
        **_valid_skill_kwargs(),
        usage=UsageStats(
            call_count=10, success_count=7, last_used_at=datetime.now(timezone.utc)
        ),
    )
    summary = SkillSummary.from_skill(s)
    assert summary.skill_id == s.skill_id
    assert summary.success_rate == 0.7
    assert summary.call_count == 10
    assert summary.category == SkillCategory.devops.value


def test_skill_detail_includes_body_and_references() -> None:
    s = Skill(
        **_valid_skill_kwargs(),
        references=[Reference(path="references/api.md", title="API")],
    )
    detail = SkillDetail.from_skill(s)
    assert detail.skill_md.startswith("# Fix docker perm")
    assert detail.references[0].path == "references/api.md"
    assert detail.status == SkillStatus.active.value


def test_skill_create_request_rejects_unknown_category() -> None:
    with pytest.raises(ValidationError):
        SkillCreateRequest(
            name="ok-name",
            description="a description long enough",
            category="made_up_cat",  # type: ignore[arg-type]
            skill_md="body long enough to pass the 20-char floor",
        )


def test_skill_patch_request_shape_validated() -> None:
    ok = SkillPatchRequest(
        expected_version=2,
        patches=[{"old_text": "a", "new_text": "b"}],
    )
    assert ok.expected_version == 2

    with pytest.raises(ValidationError):
        SkillPatchRequest(
            expected_version=1,
            patches=[{"old_text": "", "new_text": "x"}],
        )

    with pytest.raises(ValidationError):
        SkillPatchRequest(
            expected_version=1,
            patches=[{"only_one_key": "nope"}],  # type: ignore[list-item]
        )


# ------------------------------------------------------------- report_usage


def test_report_usage_request_enum_stored_as_value() -> None:
    r = ReportUsageRequest(
        skill_id="x",
        success=False,
        failure_reason_type=FailureReasonType.external_constraint,
        external_constraint="needs sudo",
    )
    # use_enum_values=True → serialises to string
    assert r.model_dump()["failure_reason_type"] == "external_constraint"


# ------------------------------------------------------------- retrieval


def test_get_skills_query_defaults_and_enum() -> None:
    q = GetSkillsQuery(query="hello world")
    assert q.n == 3
    assert q.mode == RetrievalMode.top_n.value
    assert q.category is None


def test_get_skills_query_bounds_enforced() -> None:
    with pytest.raises(ValidationError):
        GetSkillsQuery(query="h")  # min_length=2
    with pytest.raises(ValidationError):
        GetSkillsQuery(query="hello", n=99)  # le=20


# ------------------------------------------------------------- events


def test_event_mongo_roundtrip() -> None:
    e = Event(event_id="evt-1", session_id="s", trigger_type=TriggerType.tool_call)
    doc = e.to_mongo()
    assert doc["_id"] == "evt-1"
    assert "event_id" not in doc
    restored = Event.from_mongo(doc)
    assert restored.event_id == "evt-1"
    assert restored.trigger_type == TriggerType.tool_call.value


def test_event_ingest_request_rejects_unknown_type() -> None:
    with pytest.raises(ValidationError):
        EventIngestRequest(session_id="s", event_type="ghost")  # type: ignore[arg-type]


# ------------------------------------------------------------- eval report


def test_eval_report_dimensions_and_verdict() -> None:
    rep = EvalReport(
        snapshot_id="snap-1",
        total_score=7.5,
        max_score=10.0,
        verdict=EvalVerdict.immediate,
        category_guess=SkillCategory.ai_agent,
        dimensions=[
            DimensionScore(
                name="reproducibility",
                weight=3.0,
                score=2.5,
                signals=[SignalHit(name="has_tool_calls", score=2.0)],
            )
        ],
    )
    assert rep.verdict == EvalVerdict.immediate.value
    assert rep.dimensions[0].signals[0].matched is True


def test_candidate_pool_entry_mongo_roundtrip() -> None:
    rep = EvalReport(
        snapshot_id="snap-1",
        total_score=4.5,
        max_score=10.0,
        verdict=EvalVerdict.candidate,
    )
    entry = CandidatePoolEntry(
        candidate_id="cand-1",
        cluster_id="cluster-a",
        embedding_id="emb-1",
        eval_report=rep,
    )
    doc = entry.to_mongo()
    assert doc["_id"] == "cand-1"
    restored = CandidatePoolEntry.from_mongo(doc)
    assert restored.candidate_id == "cand-1"
    assert restored.eval_report.verdict == EvalVerdict.candidate.value


# --------------------------------------------------- api/schemas re-export


def test_api_schemas_re_exports_domain_models() -> None:
    # The router modules import from `skillsfactory.api.schemas`; that module
    # must forward the canonical classes unchanged.
    from skillsfactory.models import (
        SkillCreateRequest as DomainCreate,
        SkillPatchRequest as DomainPatch,
        ReportUsageRequest as DomainReport,
    )

    assert api_schemas.SkillCreateRequest is DomainCreate
    assert api_schemas.SkillPatchRequest is DomainPatch
    assert api_schemas.ReportUsageRequest is DomainReport


def test_api_schemas_still_owns_admin_dtos() -> None:
    # Admin-only DTOs remain local to the API layer (they don't belong in
    # the domain model).
    assert hasattr(api_schemas, "AdminReindexResponse")
    assert hasattr(api_schemas, "APIError")
