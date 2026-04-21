"""
SkillEvolver —— Skill 进化编排器

已实现：
- PR-1：记录 UsageRecord、版本链查询、回滚、渲染 Markdown
- PR-2：脚本固化（连续 N 次相似脚本 → 自动升版加入 manifest.scripts）
- PR-3：LLM 驱动的深度进化（步骤优化 / Pitfalls / Verification）

设计原则（对齐"纯 DB"）：
- 所有版本都是独立的 Skill 文档，通过 parent_skill_id 链接
- 新版本 ACTIVE，旧版本 DEPRECATED
- 每次变更都会产生一条 SkillPatch（审计账本）
- 回滚 = 基于某旧版本创建一个新版本（而非修改旧记录，保持 append-only）
"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from typing import Optional, TYPE_CHECKING
from loguru import logger

from src.config import settings
from src.models.skill import (
    Skill, SkillStatus, SkillManifest, ChangelogEntry, PatchType,
    UsageRecord, UsageRecordCreate, UsageOutcome,
    SkillPatch, SkillVersionInfo, RenderedSkill,
    ClusterAnalysisResult, MergeRequest, MergeResult,
)
from src.services.rendering import render_skill
from src.services.evolution.script_freezer import ScriptFreezer
from src.services.evolution.skill_evolution_llm import SkillEvolutionLLM
from src.services.evolution.skill_clusterer import SkillClusterer
from src.services.evolution.skill_merger import SkillMerger

if TYPE_CHECKING:
    from src.services.skill_service import SkillService


class SkillEvolver:
    """Skill 进化编排器"""

    def __init__(self, skill_service: "SkillService"):
        self.skill_service = skill_service
        self._freezer: Optional[ScriptFreezer] = None
        self._llm: Optional[SkillEvolutionLLM] = None
        self._clusterer: Optional[SkillClusterer] = None
        self._merger: Optional[SkillMerger] = None

    @property
    def freezer(self) -> ScriptFreezer:
        if self._freezer is None:
            self._freezer = ScriptFreezer(self.skill_service)
        return self._freezer

    @property
    def llm(self) -> SkillEvolutionLLM:
        if self._llm is None:
            self._llm = SkillEvolutionLLM(self.skill_service)
        return self._llm

    @property
    def clusterer(self) -> SkillClusterer:
        if self._clusterer is None:
            self._clusterer = SkillClusterer(self.skill_service)
        return self._clusterer

    @property
    def merger(self) -> SkillMerger:
        if self._merger is None:
            self._merger = SkillMerger(self.skill_service)
        return self._merger

    # ==================== 1. UsageRecord ====================

    def record_usage(
        self,
        req: UsageRecordCreate,
        auto_freeze: bool = True,
        auto_evolve: bool = True,
    ) -> UsageRecord:
        """
        记录一次 Skill 使用。

        - 写 usage_records 集合
        - 同步调用 SkillService.record_feedback 更新 skill 的 usage_count / score
        - auto_freeze=True 时，尝试脚本固化（PR-2）
        - auto_evolve=True 时，尝试 LLM 深度进化（PR-3）
        """
        skill = self.skill_service.get_skill(req.skill_id)
        if skill is None:
            raise ValueError(f"skill_id={req.skill_id} 不存在")

        success = req.outcome == UsageOutcome.SUCCESS
        usage = UsageRecord(
            skill_id=skill.skill_id,
            skill_version=skill.version,
            agent_id=req.agent_id,
            conversation_id=req.conversation_id,
            task=req.task,
            outcome=req.outcome,
            success=success,
            duration_seconds=req.duration_seconds,
            observed_issues=req.observed_issues,
            suggested_steps=req.suggested_steps,
            suggested_verifications=req.suggested_verifications,
            scripts_written=req.scripts_written,
            comment=req.comment,
        )

        if self.skill_service.mongo.is_connected:
            self.skill_service.mongo.insert_usage(usage)

        # 同步更新 skill 的统计
        from src.models.skill import SkillFeedback
        self.skill_service.record_feedback(SkillFeedback(
            skill_id=skill.skill_id,
            agent_id=req.agent_id,
            success=success,
            comment=req.comment,
        ))

        logger.info(
            f"[Evolver] 记录使用: skill={skill.name} v{skill.version} "
            f"outcome={req.outcome.value}"
        )

        # —— PR-2：连续窗口触发脚本固化 ——
        if auto_freeze and req.scripts_written:
            try:
                frozen_list = self.freezer.check_and_freeze(skill.skill_id)
                if frozen_list:
                    logger.info(
                        f"[Evolver] 自动触发脚本固化 {len(frozen_list)} 个: "
                        + ", ".join(fs.filename for fs in frozen_list)
                    )
            except Exception as e:
                # 固化失败不能影响 usage 写入
                logger.exception(f"[Evolver] auto freeze failed: {e}")

        # —— PR-3：LLM 深度进化 ——
        if auto_evolve and settings.OPENAI_API_KEY:
            try:
                patches = self.llm.try_evolve(skill.skill_id)
                if patches:
                    logger.info(
                        f"[Evolver] LLM 进化产生 {len(patches)} 条 patch: "
                        + ", ".join(p.patch_type.value for p in patches)
                    )
            except Exception as e:
                logger.exception(f"[Evolver] auto evolve failed: {e}")

        return usage

    def list_usage(
        self,
        skill_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        skip: int = 0,
        limit: int = 50,
    ) -> list[UsageRecord]:
        if not self.skill_service.mongo.is_connected:
            return []
        return self.skill_service.mongo.list_usage(
            skill_id=skill_id, agent_id=agent_id, skip=skip, limit=limit,
        )

    # ==================== 2. 版本链 ====================

    def list_versions(self, skill_id: str) -> list[SkillVersionInfo]:
        """
        返回 skill_id 所在版本链的所有版本（按 version 升序）。
        """
        if not self.skill_service.mongo.is_connected:
            return []
        root = self.skill_service.mongo.find_root_skill(skill_id)
        if root is None:
            return []
        versions = self.skill_service.mongo.list_versions_by_root(root.skill_id)
        infos: list[SkillVersionInfo] = []
        for s in versions:
            changelog_summary: list[str] = []
            if s.manifest and s.manifest.changelog:
                for c in s.manifest.changelog[-3:]:
                    types = ",".join(
                        t.value if hasattr(t, "value") else str(t) for t in c.patch_types
                    )
                    changelog_summary.append(f"v{c.from_version}→v{c.to_version} [{types}]")
            infos.append(SkillVersionInfo(
                skill_id=s.skill_id,
                name=s.name,
                version=s.version,
                status=s.status,
                parent_skill_id=s.parent_skill_id,
                created_at=s.created_at,
                changelog_summary=changelog_summary,
            ))
        return infos

    def get_active_version(self, skill_id: str) -> Optional[Skill]:
        """返回 skill_id 所在版本链上当前 ACTIVE 的那个版本。"""
        versions_info = self.list_versions(skill_id)
        for info in versions_info:
            if info.status == SkillStatus.ACTIVE:
                return self.skill_service.get_skill(info.skill_id)
        return None

    # ==================== 3. 回滚 ====================

    def rollback_skill(
        self,
        skill_id: str,
        to_version: int,
        rationale: str = "",
        operator: str = "human",
    ) -> Skill:
        """
        回滚到版本链上的某个旧版本：
        - 找到目标版本
        - 把当前 ACTIVE 版本置为 DEPRECATED
        - 基于目标版本创建一个新版本（version = max_version + 1），状态 ACTIVE
        - 写一条 ROLLBACK 类型的 SkillPatch 审计
        """
        if not self.skill_service.mongo.is_connected:
            raise ConnectionError("MongoDB 未连接，无法回滚")

        root = self.skill_service.mongo.find_root_skill(skill_id)
        if root is None:
            raise ValueError(f"skill_id={skill_id} 不存在")

        versions = self.skill_service.mongo.list_versions_by_root(root.skill_id)
        if not versions:
            raise ValueError(f"skill_id={skill_id} 的版本链为空")

        target = next((s for s in versions if s.version == to_version), None)
        if target is None:
            raise ValueError(f"版本 v{to_version} 不存在（版本链最大 v{versions[-1].version}）")

        active = next((s for s in versions if s.status == SkillStatus.ACTIVE), None)
        max_version = max(s.version for s in versions)
        new_version = max_version + 1

        # 1) 旧 ACTIVE → DEPRECATED
        if active is not None:
            self.skill_service.mongo.update_skill(
                active.skill_id,
                {"status": SkillStatus.DEPRECATED.value},
            )

        # 2) 基于 target 复制一个新版本
        manifest = deepcopy(target.manifest) if target.manifest else None
        changelog_entry = ChangelogEntry(
            from_version=(active.version if active else target.version),
            to_version=new_version,
            patch_types=[PatchType.ROLLBACK],
            changes=[
                f"Rollback to v{target.version}."
                + (f" Rationale: {rationale}" if rationale else "")
            ],
            triggered_by=f"rollback:{operator}",
            timestamp=datetime.utcnow(),
        )
        if manifest is not None:
            manifest.changelog = list(manifest.changelog) + [changelog_entry]

        new_skill_input = dict(
            name=target.name,
            description=target.description,
            skill_type=target.skill_type,
            content=target.content,
            tags=list(target.tags),
            keywords=list(target.keywords),
            creator_agent_id=operator,
        )
        from src.models.skill import SkillCreate
        created = self.skill_service.create_skill(SkillCreate(**new_skill_input))

        # 回填版本/父子/状态/manifest
        updates = {
            "version": new_version,
            "parent_skill_id": active.skill_id if active else target.skill_id,
            "status": SkillStatus.ACTIVE.value,
        }
        if manifest is not None:
            updates["manifest"] = manifest.model_dump(mode="json")
        self.skill_service.mongo.update_skill(created.skill_id, updates)
        created = self.skill_service.get_skill(created.skill_id)

        # 3) 写 SkillPatch
        patch = SkillPatch(
            from_skill_id=active.skill_id if active else target.skill_id,
            from_version=active.version if active else target.version,
            to_skill_id=created.skill_id,
            to_version=new_version,
            patch_type=PatchType.ROLLBACK,
            diff={"rollback_to_version": target.version},
            rationale=rationale or f"rollback to v{target.version}",
            triggered_by=f"rollback:{operator}",
            status="applied",
        )
        self.skill_service.mongo.insert_patch(patch)

        logger.info(
            f"[Evolver] 回滚完成: {target.name} v{target.version} → new v{new_version}"
        )
        return created

    # ==================== 4. 渲染 ====================

    def render(self, skill_id: str) -> Optional[RenderedSkill]:
        skill = self.skill_service.get_skill(skill_id)
        if skill is None:
            return None
        return render_skill(skill)

    # ==================== 5. LLM 深度进化（PR-3） ====================

    def evolve(
        self,
        skill_id: str,
        operator: str = "human",
        force: bool = False,
    ) -> list[SkillPatch]:
        """
        手动触发一次 LLM 深度进化。

        参数:
            force=True: 忽略冷却与最小 usage 数限制（仍需至少有 1 条 usage）
        返回:
            此次应用（或提议）的 SkillPatch 列表
        """
        return self.llm.try_evolve(
            skill_id=skill_id,
            triggered_by=f"manual:{operator}",
            force=force,
        )

    def freeze_script(
        self,
        skill_id: str,
        filename: str,
        code: str,
        language: str = "python",
        purpose: str = "",
        operator: str = "human",
    ) -> Skill:
        """手动固化某个脚本到 skill（绕过连续窗口判定，仍做签名去重）。"""
        return self.freezer.manual_freeze(
            skill_id=skill_id,
            filename=filename,
            code=code,
            language=language,
            purpose=purpose,
            operator=operator,
        )

    # ==================== 6. 聚类合并（v5） ====================

    def analyze_clusters(
        self,
        similarity_threshold: float = 0.85,
        min_cluster_size: int = 2,
    ) -> ClusterAnalysisResult:
        """
        扫描所有活跃技能，发现相似技能簇（纯分析，不修改数据）。

        Args:
            similarity_threshold: 余弦相似度阈值，超过此值视为相似（默认 0.85）
            min_cluster_size: 最小簇大小（默认 2）

        Returns:
            ClusterAnalysisResult，包含所有发现的簇及统计
        """
        return self.clusterer.analyze(
            similarity_threshold=similarity_threshold,
            min_cluster_size=min_cluster_size,
        )

    def merge_skills(self, req: MergeRequest) -> MergeResult:
        """
        将指定技能列表合并为一个规范技能。

        - LLM 可用：调用 LLM 合成最优内容
        - LLM 不可用：降级到规则合并（取代表技能 + 标签/关键词取并集）

        Args:
            req: MergeRequest，包含 skill_ids、operator、rationale

        Returns:
            MergeResult，包含新规范技能、审计 SkillPatch 列表
        """
        return self.merger.merge(req)
