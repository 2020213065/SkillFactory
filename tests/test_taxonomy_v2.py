"""v2 taxonomy invariants — lock down the 6+1 category / 4-value skill_type
contract and the deprecated-alias read path.

These tests are the single source of truth for the v2 refactor (see
``docs/ARCHITECTURE.md`` §分类体系 and ``MEMORY.md``). If you change the
taxonomy you MUST update these tests in the same PR — the idea is to make
drift loud.
"""
from __future__ import annotations

import pytest

from skillsfactory.models.common import (
    CANONICAL_CATEGORIES,
    SkillCategory,
    SkillType,
    canonical_category,
)


# --------------------------------------------------------------- canonical set


def test_canonical_categories_are_exactly_six() -> None:
    # v2: L1 收敛到 6 个正交领域。增加或移除都必须同步更新 categories.yaml、
    # admin /v1/admin/config 合约以及本测试。
    assert len(CANONICAL_CATEGORIES) == 6
    assert {c.value for c in CANONICAL_CATEGORIES} == {
        "devops",
        "data_eng",
        "backend",
        "frontend",
        "ai_agent",
        "security",
    }


def test_skill_type_has_four_values() -> None:
    # v2 的"动作维"是 4 个正交值；LLM prompt 已锁死这 4 个字符串，
    # 别光改枚举不改 Creator / Updater 的 system prompt。
    assert {t.value for t in SkillType} == {
        "how_to",
        "troubleshooting",
        "best_practice",
        "reference",
    }


# ------------------------------------------------------------- alias read path


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("backend_dev", SkillCategory.backend),
        ("frontend_dev", SkillCategory.frontend),
        ("business_flow", SkillCategory.backend),
        ("troubleshooting", SkillCategory.backend),
        # canonical values go through untouched
        ("backend", SkillCategory.backend),
        ("devops", SkillCategory.devops),
        ("ai_agent", SkillCategory.ai_agent),
    ],
)
def test_canonical_category_maps_deprecated_to_v2(raw, expected) -> None:
    assert canonical_category(raw) is expected


def test_canonical_category_unknown_returns_none() -> None:
    assert canonical_category("") is None
    assert canonical_category(None) is None
    assert canonical_category("nonsense") is None


def test_canonical_category_accepts_enum_input() -> None:
    # Passing an already-canonical enum in is the common case from
    # ``Skill.from_mongo`` — must be idempotent.
    assert canonical_category(SkillCategory.backend) is SkillCategory.backend


# ------------------------------------------------------- skill_create_request


def test_skill_create_request_requires_v2_fields() -> None:
    from skillsfactory.models import SkillCreateRequest

    req = SkillCreateRequest(
        name="demo-skill",
        description="一条演示用的技能描述，长度必须过 8 字符的阈值才行。",
        category=SkillCategory.backend,
        tags=["demo"],
        skill_md="# Demo\n\n## Steps\n1. 占位步骤\n2. 占位步骤2",
    )
    # skill_type defaults to how_to so legacy callers stay compatible.
    # Pydantic with ``use_enum_values=True`` gives us the string form.
    assert req.skill_type == SkillType.how_to.value
    # category normalises to its string form too.
    assert req.category == SkillCategory.backend.value


def test_skill_create_request_rejects_unknown_skill_type() -> None:
    from pydantic import ValidationError

    from skillsfactory.models import SkillCreateRequest

    with pytest.raises(ValidationError):
        SkillCreateRequest(
            name="demo-skill",
            description="一条演示用的技能描述，长度必须过 8 字符的阈值才行。",
            category=SkillCategory.backend,
            skill_type="not-a-real-type",  # type: ignore[arg-type]
            tags=[],
            skill_md="# x\n\n## Steps\n1. foo\n2. bar",
        )


# ---------------------------------------------------------- creator draft v2


@pytest.mark.asyncio
async def test_creator_fallback_draft_carries_skill_type() -> None:
    """The deterministic fallback path must populate a valid SkillType.

    This is the single most common degradation path (no LLM key, CI), and
    without a skill_type the Trigger engine blows up at create time with
    ``SkillCreateRequest`` validation errors. Lock it down.
    """
    from skillsfactory.core.trigger.clusterer import Cluster
    from skillsfactory.core.trigger.creator import CreatorAgent

    cluster = Cluster(
        cluster_id="troubleshooting",  # deprecated alias path
        candidates=[
            {
                "_id": "e1",
                "payload": {"text": "docker 挂载权限排查步骤"},
            },
            {
                "_id": "e2",
                "payload": {"text": "docker 挂载失败报错 permission denied"},
            },
        ],
    )
    draft = await CreatorAgent(api_key="").draft(cluster)

    # Alias→backend + action facet captured on SkillType.
    assert draft.category is SkillCategory.backend
    assert draft.skill_type is SkillType.troubleshooting
    # Fallback body mentions both facets so operators can see them at a glance.
    assert "backend" in draft.skill_md
    assert "troubleshooting" in draft.skill_md
