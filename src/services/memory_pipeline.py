"""
MemoryPipeline —— 三层记忆提取的统一编排层

核心职责：
1. 接收 ConversationPayload
2. 并行调用三个 Extractor（Episode / Skill / EventLog）
3. 统一持久化：
   - Episode → episodes 集合
   - Skill   → skills 集合 + FAISS + BM25（复用 SkillService.create_skill）
   - Event   → events 集合（幂等 upsert）
4. 返回 IngestResult

设计要点：
- 使用 asyncio.gather + run_in_executor 实现并行（OpenAI SDK 是同步的）
- Skill 提取后会关联 conversation_id 和 episode_id，便于追溯
- Skill 去重复用 SkillService 中已有的 _check_duplicate
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING
from loguru import logger

from src.models.skill import (
    ConversationPayload, IngestResult, EpisodeLog, EventLog, Skill,
)
from src.services.extractors import (
    EpisodeExtractor, SkillExtractor, EventLogExtractor,
)

if TYPE_CHECKING:
    from src.services.skill_service import SkillService


class MemoryPipeline:
    """三层记忆抽取 + 持久化编排"""

    def __init__(self, skill_service: "SkillService"):
        self.skill_service = skill_service
        self.episode_extractor = EpisodeExtractor()
        self.skill_extractor = SkillExtractor()
        self.event_extractor = EventLogExtractor()

    # ==================== 同步入口 ====================

    def process(self, payload: ConversationPayload) -> IngestResult:
        """
        同步入口（内部跑异步并行）。

        返回一个 IngestResult，包含三层产物及统计信息。
        """
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # 在已有事件循环中（罕见，如 FastAPI 异步路由）：退化为顺序执行
                return self._process_sequential(payload)
        except RuntimeError:
            pass

        return asyncio.run(self._process_async(payload))

    # ==================== 并行实现 ====================

    async def _process_async(self, payload: ConversationPayload) -> IngestResult:
        """三路并行抽取"""
        loop = asyncio.get_running_loop()

        episode_task = loop.run_in_executor(None, self.episode_extractor.extract, payload)
        skills_task  = loop.run_in_executor(None, self.skill_extractor.extract, payload)
        events_task  = loop.run_in_executor(None, self.event_extractor.extract, payload)

        episode, extracted_skills, events = await asyncio.gather(
            episode_task, skills_task, events_task,
            return_exceptions=False,
        )
        return self._persist(payload, episode, extracted_skills, events)

    def _process_sequential(self, payload: ConversationPayload) -> IngestResult:
        """顺序兜底实现"""
        logger.warning("[MemoryPipeline] 在已有 event loop 中，退化为顺序执行")
        episode = self.episode_extractor.extract(payload)
        extracted_skills = self.skill_extractor.extract(payload)
        events = self.event_extractor.extract(payload)
        return self._persist(payload, episode, extracted_skills, events)

    # ==================== 持久化 ====================

    def _persist(
        self,
        payload: ConversationPayload,
        episode: EpisodeLog | None,
        extracted_skills: list,
        events: list[EventLog],
    ) -> IngestResult:
        """将三路抽取结果统一写入存储"""
        result = IngestResult(
            conversation_id=payload.conversation_id,
            agent_id=payload.agent_id,
        )
        duplicates_skipped = 0
        events_new = 0
        events_merged = 0

        # ① Episode
        if episode is not None:
            try:
                if self.skill_service.mongo.is_connected:
                    self.skill_service.mongo.insert_episode(episode)
                result.episodes.append(episode)
            except Exception as e:
                logger.error(f"[Pipeline] 写入 Episode 失败: {e}")

        episode_id = result.episodes[0].episode_id if result.episodes else None

        # ② Skills
        for extracted in extracted_skills:
            try:
                if self.skill_service._check_duplicate(extracted.name, extracted.description):
                    duplicates_skipped += 1
                    logger.info(f"[Pipeline] 跳过重复 skill: {extracted.name}")
                    continue

                skill_create = self.skill_extractor.to_skill_create(extracted, payload.agent_id)
                skill: Skill = self.skill_service.create_skill(skill_create)

                # 回填来源
                skill.source_conversation_id = payload.conversation_id
                skill.source_episode_id = episode_id
                if "anti_pattern" in extracted.tags:
                    skill.anti_pattern = True

                if self.skill_service.mongo.is_connected:
                    self.skill_service.mongo.update_skill(
                        skill.skill_id,
                        {
                            "source_conversation_id": payload.conversation_id,
                            "source_episode_id": episode_id,
                            "anti_pattern": skill.anti_pattern,
                        },
                    )
                result.skills.append(skill)
            except Exception as e:
                logger.error(f"[Pipeline] 写入 Skill 失败: {e}")

        # ③ Events（幂等 upsert）
        for event in events:
            try:
                if self.skill_service.mongo.is_connected:
                    _, is_new = self.skill_service.mongo.upsert_event(event)
                    if is_new:
                        events_new += 1
                    else:
                        events_merged += 1
                result.events.append(event)
            except Exception as e:
                logger.error(f"[Pipeline] 写入 Event 失败: {e}")

        result.stats = {
            "episodes": len(result.episodes),
            "skills": len(result.skills),
            "events_total": len(result.events),
            "events_new": events_new,
            "events_merged": events_merged,
            "duplicates_skipped": duplicates_skipped,
        }
        logger.info(f"[Pipeline] 完成: {result.stats}")
        return result
