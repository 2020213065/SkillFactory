"""
ScriptFreezer —— 脚本固化判定与应用

触发条件：
  在针对某 skill 的最近 N（默认 3）次 UsageRecord 中，
  对于某个相同/相似的脚本（以 simhash Hamming 距离 ≤ 阈值判定），
  若该脚本被"每一次"都写出了 → 触发固化。

固化动作：
  1) 基于当前 ACTIVE skill 派生一个新版本（version +1）
  2) 新版本 manifest.scripts 追加 FrozenScript（若已存在相似签名则只 +1 usage_count 不重复追加）
  3) 新版本 changelog 追加 FREEZE_SCRIPT entry
  4) 旧 ACTIVE → DEPRECATED，新版本 ACTIVE
  5) 写一条 FREEZE_SCRIPT 类型的 SkillPatch 账本

设计原则：
- 纯 DB；脚本源码直接存 manifest.scripts[].code
- Append-only：老版本保留原貌
- 幂等：多次触发、签名相同不会无限膨胀
"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from typing import Optional, TYPE_CHECKING

from loguru import logger

from src.models.skill import (
    Skill, SkillStatus, SkillManifest, FrozenScript,
    ChangelogEntry, PatchType, SkillPatch,
    UsageRecord,
)
from src.services.evolution.script_signature import (
    compute_signature, is_similar,
)

if TYPE_CHECKING:
    from src.services.skill_service import SkillService


class ScriptFreezer:
    # --- 可调参数 ---
    CONSECUTIVE_WINDOW = 3        # 连续 N 次
    SIM_THRESHOLD = 3             # Hamming 距离阈值
    MIN_CODE_LENGTH = 20          # 低于此字符数的脚本不予固化（过短无意义）

    def __init__(self, skill_service: "SkillService"):
        self.skill_service = skill_service

    # ==================== 入口 ====================

    def check_and_freeze(self, skill_id: str) -> list[FrozenScript]:
        """
        对某 skill 检查并执行脚本固化，返回本次新固化的 FrozenScript 列表。
        通常在 record_usage 之后自动调用。
        """
        mongo = self.skill_service.mongo
        if not mongo.is_connected:
            return []

        # 取最近 N 次 usage（时间降序）
        recent = mongo.list_usage(skill_id=skill_id, limit=self.CONSECUTIVE_WINDOW)
        if len(recent) < self.CONSECUTIVE_WINDOW:
            return []

        # 找"所有 N 次都出现过"的脚本簇
        clusters = self._find_consecutive_clusters(recent)
        if not clusters:
            return []

        # 以 skill_id 所在版本链的 ACTIVE 版本为基底
        active = self._get_active_skill(skill_id)
        if active is None:
            logger.warning(f"[Freezer] 无法定位 skill_id={skill_id} 的 ACTIVE 版本，跳过固化")
            return []

        # 逐个 cluster 应用固化
        frozen_new: list[FrozenScript] = []
        current_skill = active
        for cluster in clusters:
            current_skill, newly = self._apply_freeze(
                active_skill=current_skill,
                cluster=cluster,
                evidence_usages=recent,
            )
            if newly is not None:
                frozen_new.append(newly)

        return frozen_new

    # ==================== 连续窗口判定 ====================

    def _find_consecutive_clusters(self, recent_usages: list[UsageRecord]) -> list[list[dict]]:
        """
        在 N 条 usage 中寻找"每条都至少有一个相似脚本"的 cluster。
        返回 [[script_dict_with_signature, ...], ...]  —— 每个 cluster 取每条 usage 中第一个命中的脚本
        """
        assert len(recent_usages) >= 1

        # 1. 每条 usage 计算所有脚本的签名
        per_usage: list[list[dict]] = []  # [[{filename, language, purpose, code, signature}]]
        for u in recent_usages:
            items = []
            for s in (u.scripts_written or []):
                code = (s.get("code") or "").strip()
                if len(code) < self.MIN_CODE_LENGTH:
                    continue
                language = s.get("language") or "python"
                sig = compute_signature(code, language)
                items.append({
                    "filename": s.get("filename") or "script.py",
                    "language": language,
                    "purpose": s.get("purpose") or "",
                    "code": code,
                    "signature": sig,
                    "usage_id": u.usage_id,
                })
            per_usage.append(items)

        # 2. 至少一条 usage 没写任何有效脚本 → 不可能构成连续 cluster
        if any(len(items) == 0 for items in per_usage):
            return []

        # 3. 以第一条 usage 的脚本逐一作为"种子"，看其他每条是否都有相似脚本
        clusters: list[list[dict]] = []
        seen_sig_groups: list[str] = []  # 已加入 cluster 的签名，避免重复
        seed_items = per_usage[0]
        for seed in seed_items:
            # 去重：与已有 cluster 相似则跳过
            if any(is_similar(seed["signature"], s, self.SIM_THRESHOLD) for s in seen_sig_groups):
                continue

            cluster = [seed]
            ok = True
            for others in per_usage[1:]:
                match = next(
                    (it for it in others if is_similar(seed["signature"], it["signature"], self.SIM_THRESHOLD)),
                    None,
                )
                if match is None:
                    ok = False
                    break
                cluster.append(match)

            if ok:
                clusters.append(cluster)
                seen_sig_groups.append(seed["signature"])

        return clusters

    # ==================== ACTIVE 版本定位 ====================

    def _get_active_skill(self, skill_id: str) -> Optional[Skill]:
        mongo = self.skill_service.mongo
        root = mongo.find_root_skill(skill_id)
        if root is None:
            return None
        versions = mongo.list_versions_by_root(root.skill_id)
        for s in versions:
            if s.status == SkillStatus.ACTIVE:
                return s
        # 找不到 ACTIVE 时退化为最新版本
        return versions[-1] if versions else None

    # ==================== 应用固化 ====================

    def _apply_freeze(
        self,
        active_skill: Skill,
        cluster: list[dict],
        evidence_usages: list[UsageRecord],
    ) -> tuple[Skill, Optional[FrozenScript]]:
        """
        把 cluster 代表的脚本固化到新版本中。
        返回 (新 ACTIVE skill, 新增的 FrozenScript 或 None)。
        """
        seed = cluster[0]
        mongo = self.skill_service.mongo

        # 取当前 manifest（若无则初始化一个）
        manifest = deepcopy(active_skill.manifest) if active_skill.manifest else SkillManifest()

        # 若已存在相似签名 → 仅累加 usage_count，不产生新版本
        existing = next(
            (fs for fs in manifest.scripts if is_similar(fs.signature_hash, seed["signature"], self.SIM_THRESHOLD)),
            None,
        )
        if existing is not None:
            existing.usage_count += 1
            # 就地更新当前版本（usage_count 是纯计数字段，不算语义变化）
            mongo.update_skill(active_skill.skill_id, {
                "manifest": manifest.model_dump(mode="json"),
            })
            logger.info(
                f"[Freezer] 已固化脚本命中（skill={active_skill.name} v{active_skill.version}"
                f" script={existing.filename}），usage_count+1 → {existing.usage_count}"
            )
            return active_skill, None

        # ---- 构造新版本 ----
        new_version = active_skill.version + 1
        new_script = FrozenScript(
            filename=seed["filename"],
            language=seed["language"],
            purpose=seed["purpose"],
            code=seed["code"],
            signature_hash=seed["signature"],
            usage_count=len(cluster),
            added_at_version=new_version,
            first_seen_usage=seed["usage_id"],
        )
        manifest.scripts = list(manifest.scripts) + [new_script]

        evidence_ids = [u.usage_id for u in evidence_usages]
        changelog_entry = ChangelogEntry(
            from_version=active_skill.version,
            to_version=new_version,
            patch_types=[PatchType.FREEZE_SCRIPT],
            changes=[f"Freeze script `{new_script.filename}` after {len(cluster)} consecutive uses."],
            evolved_from_usage_ids=evidence_ids,
            triggered_by="auto:freezer",
        )
        manifest.changelog = list(manifest.changelog) + [changelog_entry]

        # 1) 旧 ACTIVE → DEPRECATED
        mongo.update_skill(active_skill.skill_id, {
            "status": SkillStatus.DEPRECATED.value,
        })

        # 2) 创建新版本 Skill（复制元信息）
        from src.models.skill import SkillCreate
        created = self.skill_service.create_skill(SkillCreate(
            name=active_skill.name,
            description=active_skill.description,
            skill_type=active_skill.skill_type,
            content=active_skill.content,
            tags=list(active_skill.tags),
            keywords=list(active_skill.keywords),
            creator_agent_id="auto:freezer",
        ))
        mongo.update_skill(created.skill_id, {
            "version": new_version,
            "parent_skill_id": active_skill.skill_id,
            "status": SkillStatus.ACTIVE.value,
            "manifest": manifest.model_dump(mode="json"),
        })
        new_skill = self.skill_service.get_skill(created.skill_id)

        # 3) 写 SkillPatch
        patch = SkillPatch(
            from_skill_id=active_skill.skill_id,
            from_version=active_skill.version,
            to_skill_id=new_skill.skill_id,
            to_version=new_version,
            patch_type=PatchType.FREEZE_SCRIPT,
            diff={
                "append_script": {
                    "filename": new_script.filename,
                    "language": new_script.language,
                    "signature_hash": new_script.signature_hash,
                    "purpose": new_script.purpose,
                    "code_length": len(new_script.code),
                }
            },
            rationale=f"consecutive {len(cluster)} uses of similar script",
            evolved_from_usage_ids=evidence_ids,
            triggered_by="auto:freezer",
            status="applied",
        )
        mongo.insert_patch(patch)

        logger.info(
            f"[Freezer] 固化完成: {active_skill.name} v{active_skill.version} → v{new_version}"
            f"  +script `{new_script.filename}`"
        )
        return new_skill, new_script

    # ==================== 手动入口 ====================

    def manual_freeze(
        self,
        skill_id: str,
        filename: str,
        code: str,
        language: str = "python",
        purpose: str = "",
        operator: str = "human",
    ) -> Skill:
        """
        人工手动固化脚本，绕过连续窗口判定（但仍做签名去重）。
        """
        mongo = self.skill_service.mongo
        if not mongo.is_connected:
            raise ConnectionError("MongoDB 未连接")

        active = self._get_active_skill(skill_id)
        if active is None:
            raise ValueError(f"skill_id={skill_id} 不存在")

        sig = compute_signature(code, language)
        seed = {
            "filename": filename,
            "language": language,
            "purpose": purpose,
            "code": code.strip(),
            "signature": sig,
            "usage_id": None,
        }
        new_skill, newly = self._apply_freeze(
            active_skill=active,
            cluster=[seed],
            evidence_usages=[],
        )
        # 覆盖 triggered_by（日志/patch 已写了 auto:freezer，这里不追溯改写，保持简单）
        return new_skill
