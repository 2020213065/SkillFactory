"""
SkillEvolutionLLM —— PR-3：LLM 驱动的 Skill 深度进化

职责：
1. 判定是否该进化（usage 数量 / 冷却窗口）
2. 拉取证据：最近 N 条 UsageRecord + 关联 EventLog 三元组
3. 调用 LLM 产出结构化 Patch 列表
4. 校验 Patch、过滤重复项
5. 按 Patch 序列"批量升版"（一次 LLM 运行 → 一个新版本，包含 K 条 patch）
6. 写审计账本（SkillPatch），失败时也写 status=failed

不做：
- 脚本固化（PR-2 职责）
- 回滚（PR-1 职责）

复用：
- BaseExtractor._call_llm / parse_json_safely
- Skill / SkillManifest / Pitfall / VerificationCheck / ChangelogEntry
"""

from __future__ import annotations

import json
from copy import deepcopy
from typing import Optional, TYPE_CHECKING

from loguru import logger

from src.config import settings
from src.models.skill import (
    Skill, SkillStatus, SkillCreate, SkillManifest,
    Pitfall, VerificationCheck, ChangelogEntry,
    PatchType, SkillPatch, UsageRecord,
)
from src.services.extractors.base import BaseExtractor
from src.services.prompts.evolution_prompts import (
    EVOLVE_SYSTEM_PROMPT, build_evolve_prompt,
)

if TYPE_CHECKING:
    from src.services.skill_service import SkillService


# LLM 允许提出的 patch 类型（其余类型由其它机制处理）
_ALLOWED_PATCH_TYPES = {
    PatchType.OPTIMIZE_STEPS,
    PatchType.APPEND_PITFALL,
    PatchType.APPEND_VERIFICATION,
}


class _LLMCaller(BaseExtractor):
    """仅用于复用 BaseExtractor 的 LLM 客户端 / JSON 解析能力。"""

    def extract(self, payload):  # noqa: D401
        raise NotImplementedError("LLMCaller 不直接做 extract")


class SkillEvolutionLLM:
    def __init__(self, skill_service: "SkillService"):
        self.skill_service = skill_service
        self._llm = _LLMCaller()

    # ==================== 对外入口 ====================

    def try_evolve(
        self,
        skill_id: str,
        triggered_by: str = "auto:evolver",
        force: bool = False,
    ) -> list[SkillPatch]:
        """
        尝试对 skill 做一次 LLM 深度进化。

        返回本次"已应用"（或"已提议"）的 SkillPatch 列表；不满足触发条件返回 []。
        """
        mongo = self.skill_service.mongo
        if not mongo.is_connected:
            return []

        # 1) 定位 ACTIVE 版本
        active = self._get_active_skill(skill_id)
        if active is None:
            return []

        # 2) 触发条件判定
        usages = mongo.list_usage(skill_id=skill_id, limit=settings.EVOLVE_USAGE_WINDOW)
        if not force and not self._should_trigger(active, usages):
            return []

        # 3) 拉证据
        events = self._load_related_events(usages)

        # 4) 调 LLM
        patches_raw = self._call_llm_for_patches(active, usages, events)
        if not patches_raw:
            return []

        # 5) 校验与去重
        valid = self._validate_patches(patches_raw, active, usages)
        if not valid:
            logger.info(f"[EvolveLLM] skill={active.name}: LLM 返回但无有效 patch")
            return []

        # 6) 应用（或仅提议）
        if settings.EVOLVE_AUTO_APPLY:
            return self._apply_patches(active, valid, triggered_by)
        return self._record_proposals(active, valid, triggered_by)

    # ==================== 触发判定 ====================

    def _should_trigger(self, active: Skill, usages: list[UsageRecord]) -> bool:
        if len(usages) < settings.EVOLVE_MIN_USAGES:
            return False

        # 冷却：自上次进化以来的 usage 数不足则跳过
        last_evolved_usage_count = self._last_evolve_usage_count(active.skill_id)
        total_usages = self.skill_service.mongo.count_usage(active.skill_id)
        if total_usages - last_evolved_usage_count < settings.EVOLVE_COOLDOWN_USAGES:
            return False

        # 只有出现过 failure/partial 或 suggestions 才值得让 LLM 分析
        has_signal = any(
            u.outcome.value in ("failure", "partial")
            or u.observed_issues
            or u.suggested_steps
            or u.suggested_verifications
            for u in usages
        )
        return has_signal

    def _last_evolve_usage_count(self, skill_id: str) -> int:
        """取该 skill 所在版本链上次 LLM 进化时的 total_usages 标记。"""
        mongo = self.skill_service.mongo
        root = mongo.find_root_skill(skill_id)
        if root is None:
            return 0
        patches = mongo.list_patches(
            root_skill_id=root.skill_id,
            patch_types=[
                PatchType.OPTIMIZE_STEPS.value,
                PatchType.APPEND_PITFALL.value,
                PatchType.APPEND_VERIFICATION.value,
            ],
            limit=1,
        )
        if not patches:
            return 0
        return patches[0].usage_count_at_apply or 0

    # ==================== 证据组装 ====================

    def _load_related_events(self, usages: list[UsageRecord]) -> list:
        """基于 usage 的 conversation_id 关联 EventLog 三元组。"""
        mongo = self.skill_service.mongo
        conv_ids = [u.conversation_id for u in usages if u.conversation_id]
        events = []
        seen = set()
        for cid in conv_ids:
            for e in mongo.list_events(conversation_id=cid, limit=settings.EVOLVE_EVENT_WINDOW):
                key = (e.subject, e.predicate.value if hasattr(e.predicate, "value") else e.predicate, e.object)
                if key in seen:
                    continue
                seen.add(key)
                events.append(e)
        return events[: settings.EVOLVE_EVENT_WINDOW]

    # ==================== LLM 调用 ====================

    def _call_llm_for_patches(
        self,
        skill: Skill,
        usages: list[UsageRecord],
        events: list,
    ) -> list[dict]:
        manifest = skill.manifest or SkillManifest()
        manifest_json = json.dumps(manifest.model_dump(mode="json"), ensure_ascii=False, indent=2)

        usage_text = self._format_usages(usages)
        event_text = self._format_events(events)

        prompt = build_evolve_prompt(
            skill_name=skill.name,
            skill_description=skill.description,
            current_manifest_json=manifest_json,
            usage_records_text=usage_text,
            event_log_text=event_text,
            max_patches=settings.EVOLVE_MAX_PATCHES_PER_RUN,
        )

        raw = self._llm._call_llm(
            prompt=prompt,
            system_prompt=EVOLVE_SYSTEM_PROMPT,
            max_tokens=2500,
        )
        parsed = BaseExtractor.parse_json_safely(raw)
        if not isinstance(parsed, dict):
            logger.warning(f"[EvolveLLM] LLM 未返回 JSON 对象: {type(parsed)}")
            return []
        patches = parsed.get("patches") or []
        if not isinstance(patches, list):
            return []
        return patches[: settings.EVOLVE_MAX_PATCHES_PER_RUN]

    @staticmethod
    def _format_usages(usages: list[UsageRecord]) -> str:
        if not usages:
            return "(no usage records)"
        lines = []
        for u in usages:
            lines.append(
                f"- usage_id={u.usage_id}  outcome={u.outcome.value}  task={u.task!r}\n"
                f"  observed_issues={u.observed_issues or []}\n"
                f"  suggested_steps={u.suggested_steps or []}\n"
                f"  suggested_verifications={u.suggested_verifications or []}"
            )
        return "\n".join(lines)

    @staticmethod
    def _format_events(events: list) -> str:
        if not events:
            return "(no events)"
        lines = []
        for e in events:
            pred = e.predicate.value if hasattr(e.predicate, "value") else e.predicate
            lines.append(f"- ({e.subject}, {pred}, {e.object})")
        return "\n".join(lines)

    # ==================== Patch 校验 ====================

    def _validate_patches(
        self,
        raw_patches: list[dict],
        skill: Skill,
        usages: list[UsageRecord],
    ) -> list[dict]:
        usage_ids = {u.usage_id for u in usages}
        manifest = skill.manifest or SkillManifest()
        valid: list[dict] = []

        for p in raw_patches:
            if not isinstance(p, dict):
                continue
            pt_raw = (p.get("patch_type") or "").upper()
            try:
                pt = PatchType[pt_raw] if pt_raw in PatchType.__members__ else PatchType(pt_raw.lower())
            except (KeyError, ValueError):
                logger.warning(f"[EvolveLLM] 跳过未知 patch_type: {pt_raw}")
                continue
            if pt not in _ALLOWED_PATCH_TYPES:
                logger.warning(f"[EvolveLLM] 跳过不允许的 patch_type: {pt}")
                continue

            payload = p.get("payload") or {}
            if not isinstance(payload, dict):
                continue

            # 证据 ID 过滤为真实存在的 usage
            ev_ids = [uid for uid in (p.get("evidence_usage_ids") or []) if uid in usage_ids]

            # 针对不同 patch_type 做 payload 规整
            if pt == PatchType.OPTIMIZE_STEPS:
                steps = payload.get("new_steps")
                if not isinstance(steps, list) or not all(isinstance(s, str) and s.strip() for s in steps):
                    continue
                # 与现有 steps 完全相同则视为无改动
                if [s.strip() for s in steps] == list(manifest.steps):
                    continue
                payload = {"new_steps": [s.strip() for s in steps]}

            elif pt == PatchType.APPEND_PITFALL:
                title = (payload.get("title") or "").strip()
                desc = (payload.get("description") or "").strip()
                if not title or not desc:
                    continue
                # 去重：title 已存在则跳过
                if any(pf.title.strip().lower() == title.lower() for pf in manifest.pitfalls):
                    continue
                payload = {
                    "title": title,
                    "description": desc,
                    "trigger": (payload.get("trigger") or "").strip(),
                    "mitigation": (payload.get("mitigation") or "").strip(),
                }

            elif pt == PatchType.APPEND_VERIFICATION:
                name = (payload.get("name") or "").strip()
                desc = (payload.get("description") or "").strip()
                if not name or not desc:
                    continue
                if any(vc.name.strip().lower() == name.lower() for vc in manifest.verification):
                    continue
                cmd = payload.get("command")
                payload = {
                    "name": name,
                    "description": desc,
                    "command": cmd.strip() if isinstance(cmd, str) and cmd.strip() else None,
                }

            valid.append({
                "patch_type": pt,
                "rationale": (p.get("rationale") or "").strip(),
                "evidence_usage_ids": ev_ids,
                "payload": payload,
            })

        return valid

    # ==================== 应用 Patch（升版） ====================

    def _apply_patches(
        self,
        active: Skill,
        patches: list[dict],
        triggered_by: str,
    ) -> list[SkillPatch]:
        mongo = self.skill_service.mongo

        manifest = deepcopy(active.manifest) if active.manifest else SkillManifest()
        applied_types: list[PatchType] = []
        human_changes: list[str] = []
        all_evidence: list[str] = []

        for p in patches:
            pt: PatchType = p["patch_type"]
            payload = p["payload"]
            all_evidence.extend(p["evidence_usage_ids"])

            if pt == PatchType.OPTIMIZE_STEPS:
                manifest.steps = list(payload["new_steps"])
                human_changes.append(f"Optimize steps ({len(manifest.steps)} total).")
            elif pt == PatchType.APPEND_PITFALL:
                manifest.pitfalls = list(manifest.pitfalls) + [Pitfall(**payload)]
                human_changes.append(f"Append pitfall: {payload['title']}.")
            elif pt == PatchType.APPEND_VERIFICATION:
                manifest.verification = list(manifest.verification) + [VerificationCheck(**payload)]
                human_changes.append(f"Append verification: {payload['name']}.")
            applied_types.append(pt)

        new_version = active.version + 1
        manifest.changelog = list(manifest.changelog) + [ChangelogEntry(
            from_version=active.version,
            to_version=new_version,
            patch_types=applied_types,
            changes=human_changes,
            evolved_from_usage_ids=list(dict.fromkeys(all_evidence)),
            triggered_by=triggered_by,
        )]

        # 旧 ACTIVE → DEPRECATED
        mongo.update_skill(active.skill_id, {"status": SkillStatus.DEPRECATED.value})

        # 新版本
        created = self.skill_service.create_skill(SkillCreate(
            name=active.name,
            description=active.description,
            skill_type=active.skill_type,
            content=active.content,
            tags=list(active.tags),
            keywords=list(active.keywords),
            creator_agent_id=triggered_by,
        ))
        mongo.update_skill(created.skill_id, {
            "version": new_version,
            "parent_skill_id": active.skill_id,
            "status": SkillStatus.ACTIVE.value,
            "manifest": manifest.model_dump(mode="json"),
        })
        new_skill = self.skill_service.get_skill(created.skill_id)

        # 逐条写 SkillPatch（一条 patch 一条审计）
        total_usages = mongo.count_usage(active.skill_id)
        written: list[SkillPatch] = []
        for p in patches:
            sp = SkillPatch(
                from_skill_id=active.skill_id,
                from_version=active.version,
                to_skill_id=new_skill.skill_id,
                to_version=new_version,
                patch_type=p["patch_type"],
                diff=p["payload"],
                rationale=p["rationale"],
                evolved_from_usage_ids=p["evidence_usage_ids"],
                triggered_by=triggered_by,
                status="applied",
                usage_count_at_apply=total_usages,
            )
            mongo.insert_patch(sp)
            written.append(sp)

        logger.info(
            f"[EvolveLLM] 应用 {len(patches)} 个 patch: "
            f"{active.name} v{active.version} → v{new_version}"
        )
        return written

    def _record_proposals(
        self,
        active: Skill,
        patches: list[dict],
        triggered_by: str,
    ) -> list[SkillPatch]:
        """仅写 proposed 账本，不升版；供人工审核后再 apply。"""
        mongo = self.skill_service.mongo
        total_usages = mongo.count_usage(active.skill_id)
        written: list[SkillPatch] = []
        for p in patches:
            sp = SkillPatch(
                from_skill_id=active.skill_id,
                from_version=active.version,
                to_skill_id=None,
                to_version=active.version + 1,
                patch_type=p["patch_type"],
                diff=p["payload"],
                rationale=p["rationale"],
                evolved_from_usage_ids=p["evidence_usage_ids"],
                triggered_by=triggered_by,
                status="proposed",
                usage_count_at_apply=total_usages,
            )
            mongo.insert_patch(sp)
            written.append(sp)
        logger.info(f"[EvolveLLM] 记录 {len(patches)} 条 proposed patch（未自动应用）")
        return written

    # ==================== ACTIVE 定位 ====================

    def _get_active_skill(self, skill_id: str) -> Optional[Skill]:
        mongo = self.skill_service.mongo
        root = mongo.find_root_skill(skill_id)
        if root is None:
            return None
        versions = mongo.list_versions_by_root(root.skill_id)
        for s in versions:
            if s.status == SkillStatus.ACTIVE:
                return s
        return versions[-1] if versions else None
