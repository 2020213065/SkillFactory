"""
EpisodeExtractor —— 从对话载荷中抽取段落级叙事摘要
"""

from typing import Optional
from loguru import logger

from src.models.skill import ConversationPayload, EpisodeLog, EpisodeLogCreate
from src.services.extractors.base import BaseExtractor
from src.services.prompts.episode_prompts import EPISODE_EXTRACTION_PROMPT


class EpisodeExtractor(BaseExtractor):
    """提取 EpisodeLog（叙事摘要）"""

    max_tokens = 1500

    def extract(self, payload: ConversationPayload) -> Optional[EpisodeLog]:
        """
        抽取单个 EpisodeLog

        注：当前简化实现是"一段对话 → 一个 Episode"，
        P1 可扩展为基于 topic shift 的边界切分。
        """
        conversation_text = self.format_conversation(payload)
        prompt = EPISODE_EXTRACTION_PROMPT.format(conversation_content=conversation_text)

        logger.info(f"[EpisodeExtractor] 正在提取 conv={payload.conversation_id[:8]}...")
        raw = self._call_llm(
            prompt,
            system_prompt="你是一个对话叙事分析专家。请只输出 JSON 对象。",
        )
        if not raw:
            return None

        parsed = self.parse_json_safely(raw)
        if not isinstance(parsed, dict):
            logger.warning("[EpisodeExtractor] LLM 返回非对象，跳过")
            return None

        try:
            create = EpisodeLogCreate(
                title=parsed.get("title", "未命名对话"),
                summary=parsed.get("summary", ""),
                key_actions=parsed.get("key_actions", []) or [],
                outcome=parsed.get("outcome", ""),
                participants=parsed.get("participants", []) or [],
                tags=parsed.get("tags", []) or [],
            )
        except Exception as e:
            logger.warning(f"[EpisodeExtractor] 解析失败: {e}, 原始: {parsed}")
            return None

        episode = EpisodeLog(
            conversation_id=payload.conversation_id,
            agent_id=payload.agent_id,
            title=create.title,
            summary=create.summary,
            key_actions=create.key_actions,
            outcome=create.outcome,
            participants=create.participants,
            tags=create.tags,
            message_range=(0, len(payload.messages)),
        )
        logger.info(f"[EpisodeExtractor] 提取完成: {episode.title}")
        return episode
