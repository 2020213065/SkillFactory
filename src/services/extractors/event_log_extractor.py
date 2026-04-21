"""
EventLogExtractor —— 从对话载荷中抽取原子事实三元组

谓词采用受控词表（Predicate 枚举），LLM 输出的原始谓词会映射到枚举，
映射失败时归入 OTHER 并保留 predicate_raw。
"""

from loguru import logger

from src.models.skill import (
    ConversationPayload, EventLog, EventLogCreate, Predicate,
)
from src.services.extractors.base import BaseExtractor
from src.services.prompts.event_log_prompts import EVENT_LOG_EXTRACTION_PROMPT


# 预计算枚举值集合，加速映射
_PREDICATE_VALUES = {p.value for p in Predicate}


def _map_predicate(raw: str) -> tuple[Predicate, str | None]:
    """
    将 LLM 原始谓词映射到受控词表。

    返回：(Predicate 枚举, predicate_raw_or_None)
    - 命中枚举 → (枚举值, None)
    - 未命中   → (Predicate.OTHER, 原始字符串)
    """
    if not raw:
        return Predicate.OTHER, "(empty)"
    normalized = raw.strip().lower().replace(" ", "_").replace("-", "_")
    if normalized in _PREDICATE_VALUES:
        return Predicate(normalized), None
    # 常见同义词映射（轻量启发式）
    synonyms = {
        "like": "prefers", "likes": "prefers", "prefer": "prefers",
        "use": "uses", "using": "uses",
        "need": "requires", "needs": "requires", "require": "requires",
        "avoid": "avoids", "dislike": "avoids", "hates": "avoids",
        "know": "knows", "knowing": "knows",
        "own": "owns",
        "located": "located_in", "locate_in": "located_in", "in": "located_in",
        "depend": "depends_on", "depends": "depends_on",
        "is": "equals", "equal": "equals", "eq": "equals",
        "contain": "contains", "include": "contains", "includes": "contains",
        "produce": "produces", "outputs": "produces", "output": "produces",
        "fail_on": "fails_on", "fails": "fails_on",
        "succeed_on": "succeeds_on", "succeeds": "succeeds_on",
        "role": "has_role",
    }
    if normalized in synonyms:
        return Predicate(synonyms[normalized]), None
    return Predicate.OTHER, raw


class EventLogExtractor(BaseExtractor):
    """提取 EventLog 三元组事实"""

    max_tokens = 2000

    def extract(self, payload: ConversationPayload) -> list[EventLog]:
        conversation_text = self.format_conversation(payload)
        prompt = EVENT_LOG_EXTRACTION_PROMPT.format(conversation_content=conversation_text)

        logger.info(f"[EventLogExtractor] 正在提取 conv={payload.conversation_id[:8]}...")
        raw = self._call_llm(
            prompt,
            system_prompt="你是一个事实抽取专家。请只输出 JSON 数组。",
        )
        if not raw:
            return []

        parsed = self.parse_json_safely(raw)
        if isinstance(parsed, dict):
            parsed = [parsed]
        if not isinstance(parsed, list):
            logger.warning("[EventLogExtractor] LLM 返回非数组，跳过")
            return []

        events: list[EventLog] = []
        for item in parsed:
            if not isinstance(item, dict):
                continue
            try:
                create = EventLogCreate(
                    subject=str(item.get("subject", "")).strip(),
                    predicate=str(item.get("predicate", "other")).strip(),
                    object=str(item.get("object", "")).strip(),
                    polarity=bool(item.get("polarity", True)),
                    confidence=float(item.get("confidence", 0.7)),
                    source_quote=item.get("source_quote"),
                    tags=item.get("tags", []) or [],
                )
                if not create.subject or not create.object:
                    continue
                # 置信度过滤
                if create.confidence < 0.5:
                    continue

                pred_enum, pred_raw = _map_predicate(create.predicate)

                event = EventLog(
                    conversation_id=payload.conversation_id,
                    agent_id=payload.agent_id,
                    subject=create.subject,
                    predicate=pred_enum,
                    predicate_raw=pred_raw,
                    object=create.object,
                    polarity=create.polarity,
                    confidence=create.confidence,
                    source_quote=create.source_quote,
                    tags=create.tags,
                )
                events.append(event)
            except Exception as e:
                logger.warning(f"[EventLogExtractor] 解析单条失败: {e}, 数据: {item}")
                continue

        logger.info(f"[EventLogExtractor] 提取完成: {len(events)} 条事实")
        return events
