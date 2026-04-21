"""
PR-3 离线单测：SkillEvolutionLLM

用 fake skill_service + fake LLM 响应，验证：
1. patch_type 校验（拒绝 FREEZE_SCRIPT / ROLLBACK 等非法类型）
2. 去重（已有 pitfall 相同标题不重复追加）
3. 应用逻辑（新版本 manifest 正确变化、旧版本 DEPRECATED、写了 SkillPatch）
4. 触发条件（<3 usages 不触发）

运行：python -m tests.test_skill_evolution_llm
"""

from __future__ import annotations

# ---- 兜底：若环境未装 pydantic_settings，mock 一个最小替身 ----
try:
    import pydantic_settings  # noqa: F401
except ImportError:
    import sys, types
    from pydantic import BaseModel

    class _BaseSettings(BaseModel):
        class Config:
            extra = "ignore"

    mod = types.ModuleType("pydantic_settings")
    mod.BaseSettings = _BaseSettings  # type: ignore
    sys.modules["pydantic_settings"] = mod

# ---- 兜底：若环境未装 loguru，mock 成最小替身 ----
try:
    import loguru  # noqa: F401
except ImportError:
    import sys, types

    class _Logger:
        def __getattr__(self, name):
            return lambda *a, **k: None

    mod = types.ModuleType("loguru")
    mod.logger = _Logger()  # type: ignore
    sys.modules["loguru"] = mod


import json
from types import SimpleNamespace
from copy import deepcopy
from datetime import datetime

from src.models.skill import (
    Skill, SkillStatus, SkillType, SkillManifest, Pitfall, VerificationCheck,
    UsageRecord, UsageOutcome, PatchType, SkillPatch, SkillCreate,
)
from src.services.evolution.skill_evolution_llm import SkillEvolutionLLM


# ========== 伪造一个最小的 skill_service + mongo_store ==========

class FakeMongo:
    def __init__(self):
        self.is_connected = True
        self.skills: dict[str, Skill] = {}
        self.usages: list[UsageRecord] = []
        self.patches: list[SkillPatch] = []
        self.events: list = []

    # ---- skills ----
    def insert_skill(self, skill: Skill):
        self.skills[skill.skill_id] = skill

    def update_skill(self, skill_id: str, updates: dict):
        s = self.skills[skill_id]
        data = s.model_dump()
        data.update(updates)
        # status 可能是字符串
        if isinstance(data.get("status"), str):
            data["status"] = SkillStatus(data["status"])
        if data.get("manifest") and isinstance(data["manifest"], dict):
            data["manifest"] = SkillManifest(**data["manifest"])
        self.skills[skill_id] = Skill(**data)

    def find_root_skill(self, skill_id: str):
        s = self.skills.get(skill_id)
        while s and s.parent_skill_id:
            s = self.skills.get(s.parent_skill_id)
        return s

    def list_versions_by_root(self, root_skill_id: str) -> list[Skill]:
        out = []
        for s in self.skills.values():
            cur = s
            while cur is not None:
                if cur.skill_id == root_skill_id:
                    out.append(s)
                    break
                cur = self.skills.get(cur.parent_skill_id) if cur.parent_skill_id else None
        out.sort(key=lambda x: x.version)
        return out

    # ---- usages ----
    def list_usage(self, skill_id=None, agent_id=None, skip=0, limit=50):
        res = [u for u in self.usages if (skill_id is None or u.skill_id == skill_id)]
        res.sort(key=lambda x: x.timestamp, reverse=True)
        return res[skip: skip + limit]

    def count_usage(self, skill_id: str) -> int:
        return sum(1 for u in self.usages if u.skill_id == skill_id)

    # ---- patches ----
    def insert_patch(self, patch: SkillPatch):
        self.patches.append(patch)

    def list_patches(self, from_skill_id=None, to_skill_id=None,
                     root_skill_id=None, patch_types=None, skip=0, limit=50):
        res = list(self.patches)
        if patch_types:
            res = [p for p in res if p.patch_type.value in patch_types]
        if from_skill_id:
            res = [p for p in res if p.from_skill_id == from_skill_id]
        res.sort(key=lambda x: x.timestamp, reverse=True)
        return res[skip: skip + limit]

    # ---- events ----
    def list_events(self, conversation_id=None, agent_id=None, subject=None,
                    predicate=None, skip=0, limit=50):
        return list(self.events)[:limit]


class FakeSkillService:
    def __init__(self, mongo: FakeMongo):
        self.mongo = mongo

    def get_skill(self, skill_id: str):
        return self.mongo.skills.get(skill_id)

    def create_skill(self, req: SkillCreate) -> Skill:
        import uuid
        sid = str(uuid.uuid4())
        skill = Skill(
            skill_id=sid,
            name=req.name,
            description=req.description,
            skill_type=req.skill_type,
            content=req.content,
            tags=list(req.tags),
            keywords=list(req.keywords),
            creator_agent_id=req.creator_agent_id,
        )
        self.mongo.insert_skill(skill)
        return skill


# ========== 测试用例 ==========

def _make_skill(mongo: FakeMongo, with_pitfall: bool = False) -> Skill:
    manifest = SkillManifest(
        steps=["step A", "step B"],
        pitfalls=([Pitfall(title="Existing Pitfall", description="already here")] if with_pitfall else []),
    )
    skill = Skill(
        skill_id="skill-v1",
        name="demo skill",
        description="demo",
        skill_type=SkillType.RECIPE,
        content="demo content",
        status=SkillStatus.ACTIVE,
        version=1,
        manifest=manifest,
    )
    mongo.insert_skill(skill)
    return skill


def _make_usages(mongo: FakeMongo, skill_id: str, count: int = 3,
                 outcome=UsageOutcome.FAILURE, with_issues: bool = True) -> list[UsageRecord]:
    usages = []
    for i in range(count):
        u = UsageRecord(
            skill_id=skill_id,
            skill_version=1,
            agent_id=f"a{i}",
            conversation_id=f"c{i}",
            outcome=outcome,
            observed_issues=(["timeout on big input"] if with_issues else []),
            suggested_steps=[],
            suggested_verifications=["check row count after load"],
            scripts_written=[],
        )
        mongo.usages.append(u)
        usages.append(u)
    return usages


def _patch_llm(evolver: SkillEvolutionLLM, fake_response_json: dict):
    """把 _call_llm 替换成返回固定 JSON 的 fake。"""
    fake_json_text = json.dumps(fake_response_json)
    evolver._llm._call_llm = lambda **kwargs: fake_json_text  # type: ignore


# --------- Test 1: 成功应用 APPEND_PITFALL + APPEND_VERIFICATION ---------

def test_apply_two_valid_patches():
    mongo = FakeMongo()
    svc = FakeSkillService(mongo)
    skill = _make_skill(mongo)
    usages = _make_usages(mongo, skill.skill_id, count=3)

    evolver = SkillEvolutionLLM(svc)  # type: ignore
    _patch_llm(evolver, {
        "patches": [
            {
                "patch_type": "APPEND_PITFALL",
                "rationale": "multiple timeouts observed",
                "evidence_usage_ids": [u.usage_id for u in usages],
                "payload": {
                    "title": "Timeout on large input",
                    "description": "Will time out when input > 1M rows",
                    "trigger": "input size > 1M",
                    "mitigation": "stream in chunks",
                },
            },
            {
                "patch_type": "APPEND_VERIFICATION",
                "rationale": "verify row count",
                "evidence_usage_ids": [usages[0].usage_id],
                "payload": {
                    "name": "row_count_check",
                    "description": "assert df row count > 0",
                    "command": "python -c 'import pandas; ...'",
                },
            },
        ]
    })

    patches = evolver.try_evolve(skill.skill_id)
    assert len(patches) == 2, f"预期 2 个 patch, 实际 {len(patches)}"
    # 旧 skill → DEPRECATED
    assert mongo.skills["skill-v1"].status == SkillStatus.DEPRECATED
    # 新 skill = v2 + ACTIVE
    new_active = next((s for s in mongo.skills.values() if s.status == SkillStatus.ACTIVE), None)
    assert new_active is not None and new_active.version == 2
    # manifest 变化
    assert len(new_active.manifest.pitfalls) == 1
    assert new_active.manifest.pitfalls[0].title == "Timeout on large input"
    assert len(new_active.manifest.verification) == 1
    # changelog 写了
    assert len(new_active.manifest.changelog) == 1
    assert set(new_active.manifest.changelog[0].patch_types) == {
        PatchType.APPEND_PITFALL, PatchType.APPEND_VERIFICATION
    }
    # patches 审计
    assert len(mongo.patches) == 2
    for p in mongo.patches:
        assert p.status == "applied"
        assert p.from_skill_id == "skill-v1"
        assert p.to_skill_id == new_active.skill_id
    print("✓ 成功应用 2 个 patch 并升版 v1→v2")


# --------- Test 2: 去重 ---------

def test_duplicate_pitfall_skipped():
    mongo = FakeMongo()
    svc = FakeSkillService(mongo)
    skill = _make_skill(mongo, with_pitfall=True)
    _make_usages(mongo, skill.skill_id, count=3)

    evolver = SkillEvolutionLLM(svc)  # type: ignore
    _patch_llm(evolver, {
        "patches": [{
            "patch_type": "APPEND_PITFALL",
            "rationale": "dup",
            "evidence_usage_ids": [],
            "payload": {
                "title": "existing pitfall",   # 大小写无关
                "description": "same",
                "trigger": "", "mitigation": "",
            },
        }]
    })

    patches = evolver.try_evolve(skill.skill_id)
    assert patches == [], f"重复 pitfall 应被去重，实际 {len(patches)}"
    assert mongo.skills["skill-v1"].status == SkillStatus.ACTIVE, "不应产生新版本"
    print("✓ 重复 pitfall 正确去重，不升版")


# --------- Test 3: 非法 patch_type 拒绝 ---------

def test_reject_illegal_patch_types():
    mongo = FakeMongo()
    svc = FakeSkillService(mongo)
    skill = _make_skill(mongo)
    _make_usages(mongo, skill.skill_id, count=3)

    evolver = SkillEvolutionLLM(svc)  # type: ignore
    _patch_llm(evolver, {
        "patches": [
            {
                "patch_type": "FREEZE_SCRIPT",  # 不允许
                "rationale": "x", "evidence_usage_ids": [],
                "payload": {"filename": "x.py", "code": "print('x')"},
            },
            {
                "patch_type": "ROLLBACK",  # 不允许
                "rationale": "x", "evidence_usage_ids": [],
                "payload": {"rollback_to_version": 1},
            },
        ]
    })
    patches = evolver.try_evolve(skill.skill_id)
    assert patches == [], "非法类型应全部被拒"
    print("✓ FREEZE_SCRIPT / ROLLBACK 等非法类型正确拒绝")


# --------- Test 4: usage 不足不触发 ---------

def test_min_usages_gate():
    mongo = FakeMongo()
    svc = FakeSkillService(mongo)
    skill = _make_skill(mongo)
    _make_usages(mongo, skill.skill_id, count=2)  # < 3

    evolver = SkillEvolutionLLM(svc)  # type: ignore
    _patch_llm(evolver, {"patches": []})  # 即使有响应也不该被调用
    patches = evolver.try_evolve(skill.skill_id)
    assert patches == [], "usage 数不足应跳过"
    print("✓ usage < EVOLVE_MIN_USAGES 时正确跳过")


# --------- Test 5: force 绕过门槛 ---------

def test_force_bypass_gate():
    mongo = FakeMongo()
    svc = FakeSkillService(mongo)
    skill = _make_skill(mongo)
    _make_usages(mongo, skill.skill_id, count=1, outcome=UsageOutcome.SUCCESS, with_issues=False)

    evolver = SkillEvolutionLLM(svc)  # type: ignore
    _patch_llm(evolver, {
        "patches": [{
            "patch_type": "APPEND_VERIFICATION",
            "rationale": "manual nudge",
            "evidence_usage_ids": [],
            "payload": {"name": "sanity check", "description": "desc", "command": None},
        }]
    })
    patches = evolver.try_evolve(skill.skill_id, force=True)
    assert len(patches) == 1, f"force=True 应绕过门槛，实际 {len(patches)}"
    print("✓ force=True 正确绕过触发门槛")


# --------- Test 6: OPTIMIZE_STEPS 相同步骤不升版 ---------

def test_same_steps_not_applied():
    mongo = FakeMongo()
    svc = FakeSkillService(mongo)
    skill = _make_skill(mongo)
    _make_usages(mongo, skill.skill_id, count=3)

    evolver = SkillEvolutionLLM(svc)  # type: ignore
    _patch_llm(evolver, {
        "patches": [{
            "patch_type": "OPTIMIZE_STEPS",
            "rationale": "same",
            "evidence_usage_ids": [],
            "payload": {"new_steps": ["step A", "step B"]},  # 与现状完全一样
        }]
    })
    patches = evolver.try_evolve(skill.skill_id)
    assert patches == [], "相同 steps 应被过滤"
    print("✓ OPTIMIZE_STEPS 完全相同的步骤正确过滤")


if __name__ == "__main__":
    for fn in [
        test_apply_two_valid_patches,
        test_duplicate_pitfall_skipped,
        test_reject_illegal_patch_types,
        test_min_usages_gate,
        test_force_bypass_gate,
        test_same_steps_not_applied,
    ]:
        print(f"\n--- {fn.__name__} ---")
        fn()
    print("\n全部通过 ✅")
