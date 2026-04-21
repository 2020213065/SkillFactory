"""
SkillMerger —— LLM 驱动的技能合并器（v5 新增）

合并流程：
1. 加载待合并的 ACTIVE 技能（校验状态）
2. LLM 合成：将 N 个技能的内容、步骤、Pitfalls、Verification 合并为一个规范技能
3. 三库写入：创建新规范技能（MongoDB + FAISS + BM25）
4. 构建 SkillManifest：合并所有结构化内容（步骤取并集去重、Pitfalls 追加）
5. 标记旧技能：status → MERGED，记录 merged_into_skill_id
6. 从 FAISS + BM25 移除旧技能（避免被检索到）
7. 写 SkillPatch 审计账本（每个旧技能一条）
8. 降级 fallback：LLM 不可用时用规则合并（代表技能 + 标签/关键词取并集）

面试要点：
- 为什么 fallback 不直接抛错？
  → 合并是离线 batch 操作，降级到规则合并仍能完成去重；
    下次 LLM 可用时可再次触发 evolve 优化内容。
- 为什么旧技能用 status=MERGED 而非物理删除？
  → append-only：保留审计链，支持通过 SkillPatch 追溯合并历史，
    也支持未来 rollback（从旧技能内容重建）。
- merged_from_skill_ids 和 merged_into_skill_id 的对称设计：
  → 双向指针：从规范技能可以找到所有来源；从来源可以找到规范技能。
"""

from __future__ import annotations

import json
from copy import deepcopy
from datetime import datetime
from typing import Optional, TYPE_CHECKING

from loguru import logger

from src.config import settings
from src.models.skill import (
    Skill, SkillCreate, SkillStatus, SkillManifest, PatchType,
    SkillPatch, ChangelogEntry, MergeRequest, MergeResult,
    Pitfall, VerificationCheck,
)

if TYPE_CHECKING:
    from src.services.skill_service import SkillService

_MERGE_SYSTEM = "你是一个技能知识库管理专家，请只输出 JSON，不要包含其他文本。"

_MERGE_PROMPT = """\
将以下 {n} 个相似技能合并为一个规范化的"典型技能"。

## 待合并技能

{skills_text}

## 合并规则

1. name：提炼最通用、最准确的名称（不超过30字）
2. description：综合所有技能描述，写一段完整介绍（50-200字）
3. skill_type：从原始技能中选择最准确的类型
4. content：综合所有技能内容，写成最佳实践版本
5. tags：取并集去重
6. keywords：取并集去重
7. when_to_use：综合所有使用时机，写一段描述
8. steps：合并所有步骤，去重后按最优顺序排列（字符串列表）
9. pitfalls：合并所有坑位，格式 [{{"text": "..."}}]
10. verification：合并所有验证项，格式 [{{"text": "...", "check_type": "manual"}}]
11. rationale：一句话说明为什么这些技能可以合并

## 输出 JSON

```json
{{
  "name": "...",
  "description": "...",
  "skill_type": "prompt_template",
  "content": "...",
  "tags": [],
  "keywords": [],
  "when_to_use": "...",
  "steps": [],
  "pitfalls": [],
  "verification": [],
  "rationale": "..."
}}
```"""


class SkillMerger:
    """LLM 驱动的技能合并器"""

    def __init__(self, skill_service: "SkillService"):
        self.skill_service = skill_service
        self._llm_client = None

    # ==================== 主入口 ====================

    def merge(self, req: MergeRequest) -> MergeResult:
        """
        合并指定的技能列表为一个规范技能。

        Args:
            req: MergeRequest，包含 skill_ids、operator、rationale

        Returns:
            MergeResult，包含新规范技能、被合并的旧 ID、SkillPatch 列表
        """
        # 1. 加载并校验技能
        skills = self._load_and_validate(req.skill_ids)

        # 2. LLM 合成（不可用时 fallback 到规则合并）
        merged_data = self._synthesize(skills)

        # 3. 创建规范技能（三库写入）
        canonical = self._create_canonical(merged_data, skills, req.operator)

        # 4. 标记旧技能 MERGED，从索引移除
        for old_skill in skills:
            self._deprecate_old(old_skill, canonical.skill_id)

        # 5. 写 SkillPatch 审计
        patches = self._write_patches(skills, canonical, merged_data, req)

        logger.info(
            f"[Merger] 合并完成: [{', '.join(s.name for s in skills)}] "
            f"→ '{canonical.name}' ({canonical.skill_id[:8]})"
        )

        return MergeResult(
            canonical_skill=canonical,
            merged_skill_ids=req.skill_ids,
            patches=patches,
            rationale=merged_data.get("rationale", ""),
        )

    # ==================== 私有方法 ====================

    def _load_and_validate(self, skill_ids: list[str]) -> list[Skill]:
        skills = []
        for sid in skill_ids:
            s = self.skill_service.get_skill(sid)
            if s is None:
                raise ValueError(f"skill_id={sid} 不存在")
            if s.status != SkillStatus.ACTIVE:
                raise ValueError(
                    f"skill_id={sid}（{s.name}）状态为 {s.status.value}，只能合并 ACTIVE 技能"
                )
            skills.append(s)
        return skills

    def _synthesize(self, skills: list[Skill]) -> dict:
        if settings.OPENAI_API_KEY:
            try:
                return self._llm_synthesize(skills)
            except Exception as e:
                logger.warning(f"[Merger] LLM 合成失败，降级到规则合并: {e}")
        return self._rule_merge(skills)

    def _llm_synthesize(self, skills: list[Skill]) -> dict:
        skills_text = ""
        for i, s in enumerate(skills, 1):
            skills_text += f"\n### 技能 {i}: {s.name}\n"
            skills_text += f"- 描述: {s.description}\n"
            skills_text += f"- 类型: {s.skill_type.value}\n"
            content_preview = s.content[:500] + "..." if len(s.content) > 500 else s.content
            skills_text += f"- 内容: {content_preview}\n"
            skills_text += f"- 标签: {', '.join(s.tags)}\n"
            if s.manifest:
                if s.manifest.when_to_use:
                    skills_text += f"- 使用时机: {s.manifest.when_to_use}\n"
                if s.manifest.steps:
                    skills_text += f"- 步骤: {json.dumps(s.manifest.steps, ensure_ascii=False)}\n"
                if s.manifest.pitfalls:
                    skills_text += f"- Pitfalls: {[p.text for p in s.manifest.pitfalls]}\n"

        prompt = _MERGE_PROMPT.format(n=len(skills), skills_text=skills_text)

        client = self._get_llm_client()
        from openai import OpenAI
        resp = client.chat.completions.create(
            model=settings.LLM_MODEL,
            messages=[
                {"role": "system", "content": _MERGE_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            max_tokens=3000,
        )
        raw = resp.choices[0].message.content

        import re
        raw = re.sub(r'^```(?:json)?\s*', '', raw.strip())
        raw = re.sub(r'\s*```$', '', raw.strip())
        return json.loads(raw)

    def _rule_merge(self, skills: list[Skill]) -> dict:
        """LLM 不可用时的规则合并：取代表技能 + 标签/关键词取并集"""
        representative = max(skills, key=lambda s: s.usage_count)
        all_tags = list(dict.fromkeys(t for s in skills for t in s.tags))
        all_kws = list(dict.fromkeys(k for s in skills for k in s.keywords))

        all_steps: list[str] = []
        seen_steps: set[str] = set()
        for s in skills:
            if s.manifest:
                for step in s.manifest.steps:
                    if step not in seen_steps:
                        all_steps.append(step)
                        seen_steps.add(step)

        all_pitfalls: list[dict] = []
        seen_texts: set[str] = set()
        for s in skills:
            if s.manifest:
                for p in s.manifest.pitfalls:
                    if p.text not in seen_texts:
                        all_pitfalls.append({"text": p.text})
                        seen_texts.add(p.text)

        return {
            "name": representative.name,
            "description": " | ".join(s.description for s in skills[:3]),
            "skill_type": representative.skill_type.value,
            "content": representative.content,
            "tags": all_tags,
            "keywords": all_kws,
            "when_to_use": representative.manifest.when_to_use if representative.manifest else "",
            "steps": all_steps,
            "pitfalls": all_pitfalls,
            "verification": [],
            "rationale": f"规则合并 {len(skills)} 个相似技能（LLM 不可用）",
        }

    def _create_canonical(
        self, data: dict, source_skills: list[Skill], operator: str
    ) -> Skill:
        skill_input = SkillCreate(
            name=data["name"],
            description=data["description"],
            skill_type=data.get("skill_type", source_skills[0].skill_type.value),
            content=data["content"],
            tags=data.get("tags", []),
            keywords=data.get("keywords", []),
            creator_agent_id=f"merger:{operator}",
        )
        canonical = self.skill_service.create_skill(skill_input)

        # 构建 SkillManifest
        manifest = self._build_manifest(data, source_skills, canonical)
        updates: dict = {
            "merged_from_skill_ids": [s.skill_id for s in source_skills],
        }
        if manifest:
            updates["manifest"] = manifest.model_dump(mode="json")

        if self.skill_service.mongo.is_connected:
            self.skill_service.mongo.update_skill(canonical.skill_id, updates)
            canonical = self.skill_service.get_skill(canonical.skill_id)

        return canonical

    def _build_manifest(
        self, data: dict, source_skills: list[Skill], canonical: Skill
    ) -> Optional[SkillManifest]:
        pitfalls: list[Pitfall] = []
        seen_pitfall_texts: set[str] = set()

        for raw in data.get("pitfalls", []):
            text = raw["text"] if isinstance(raw, dict) else str(raw)
            if text not in seen_pitfall_texts:
                pitfalls.append(Pitfall(text=text))
                seen_pitfall_texts.add(text)

        verifications: list[VerificationCheck] = []
        seen_ver_texts: set[str] = set()

        for raw in data.get("verification", []):
            text = raw["text"] if isinstance(raw, dict) else str(raw)
            check_type = raw.get("check_type", "manual") if isinstance(raw, dict) else "manual"
            if text not in seen_ver_texts:
                verifications.append(VerificationCheck(text=text, check_type=check_type))
                seen_ver_texts.add(text)

        # 继承来源 skill 的 manifest 内容（去重追加）
        for src in source_skills:
            if src.manifest:
                for p in src.manifest.pitfalls:
                    if p.text not in seen_pitfall_texts:
                        pitfalls.append(deepcopy(p))
                        seen_pitfall_texts.add(p.text)
                for v in src.manifest.verification:
                    if v.text not in seen_ver_texts:
                        verifications.append(deepcopy(v))
                        seen_ver_texts.add(v.text)

        if not (data.get("when_to_use") or data.get("steps") or pitfalls or verifications):
            return None

        return SkillManifest(
            when_to_use=data.get("when_to_use", ""),
            steps=data.get("steps", []),
            pitfalls=pitfalls,
            verification=verifications,
            changelog=[ChangelogEntry(
                from_version=0,
                to_version=1,
                patch_types=[PatchType.CLUSTER_MERGE],
                changes=[
                    f"合并自 {len(source_skills)} 个相似技能: "
                    + ", ".join(f"'{s.name}'" for s in source_skills)
                ],
                evolved_from_usage_ids=[],
                triggered_by="merge",
                timestamp=datetime.utcnow(),
            )],
        )

    def _deprecate_old(self, old_skill: Skill, canonical_id: str) -> None:
        if self.skill_service.mongo.is_connected:
            self.skill_service.mongo.update_skill(old_skill.skill_id, {
                "status": SkillStatus.MERGED.value,
                "merged_into_skill_id": canonical_id,
            })
        self.skill_service.vector_store.remove(old_skill.skill_id)
        self.skill_service.keyword_store.remove_document(old_skill.skill_id)

    def _write_patches(
        self,
        skills: list[Skill],
        canonical: Skill,
        merged_data: dict,
        req: MergeRequest,
    ) -> list[SkillPatch]:
        patches: list[SkillPatch] = []
        for old_skill in skills:
            patch = SkillPatch(
                from_skill_id=old_skill.skill_id,
                from_version=old_skill.version,
                to_skill_id=canonical.skill_id,
                to_version=canonical.version,
                patch_type=PatchType.CLUSTER_MERGE,
                diff={
                    "merged_skill_ids": [s.skill_id for s in skills],
                    "canonical_skill_id": canonical.skill_id,
                    "rationale": merged_data.get("rationale", ""),
                },
                rationale=req.rationale or merged_data.get(
                    "rationale", f"合并 {len(skills)} 个相似技能"
                ),
                triggered_by=f"merge:{req.operator}",
                status="applied",
            )
            if self.skill_service.mongo.is_connected:
                self.skill_service.mongo.insert_patch(patch)
            patches.append(patch)
        return patches

    def _get_llm_client(self):
        if self._llm_client is None:
            if not settings.OPENAI_API_KEY:
                raise ValueError("LLM 合并需要配置 OPENAI_API_KEY")
            from openai import OpenAI
            kwargs: dict = {"api_key": settings.OPENAI_API_KEY}
            if settings.OPENAI_BASE_URL:
                kwargs["base_url"] = settings.OPENAI_BASE_URL
            self._llm_client = OpenAI(**kwargs)
        return self._llm_client
