"""
SkillExtractor —— 从对话载荷中抽取可复用技能（新版）

与旧的 src/services/skill_extractor.py 相比：
- 继承 BaseExtractor，复用统一的 LLM 调用与 JSON 解析
- 输入从 AgentTrace 升级为 ConversationPayload（向后兼容）
- 支持 anti_pattern（反模式技能）
"""

from loguru import logger

from src.models.skill import (
    ConversationPayload, ExtractedSkill, SkillCreate, SkillType, AgentTrace,
)
from src.services.extractors.base import BaseExtractor
from src.services.prompts.skill_prompts import (
    SKILL_EXTRACTION_PROMPT,
    KEYWORD_EXTRACTION_PROMPT,
)


class SkillExtractor(BaseExtractor):
    """提取可复用 Skill"""

    max_tokens = 2000

    # ==================== 主入口 ====================

    def extract(self, payload: ConversationPayload) -> list[ExtractedSkill]:
        """从 ConversationPayload 中提取 Skills"""
        conversation_text = self.format_conversation(payload)
        prompt = SKILL_EXTRACTION_PROMPT.format(trace_content=conversation_text)

        logger.info(f"[SkillExtractor] 正在提取 conv={payload.conversation_id[:8]}...")
        raw = self._call_llm(
            prompt,
            system_prompt="你是一个专业的 AI 技能分析师。请只输出 JSON 数组，不要包含其他文本。",
        )
        if not raw:
            return []

        parsed = self.parse_json_safely(raw)
        if isinstance(parsed, dict):
            parsed = [parsed]
        if not isinstance(parsed, list):
            return []

        valid_types = {t.value for t in SkillType}
        results: list[ExtractedSkill] = []
        for item in parsed:
            if not isinstance(item, dict):
                continue
            try:
                st = item.get("skill_type", "prompt_template")
                if st not in valid_types:
                    st = "prompt_template"

                skill = ExtractedSkill(
                    name=item.get("name", "未命名技能"),
                    description=item.get("description", ""),
                    skill_type=st,
                    content=item.get("content", ""),
                    tags=item.get("tags", []) or [],
                    keywords=item.get("keywords", []) or [],
                    confidence=float(item.get("confidence", 0.5)),
                )
                # anti_pattern 通过 tags 传递（ExtractedSkill 未定义该字段，用 tag 兜底）
                if item.get("anti_pattern"):
                    if "anti_pattern" not in skill.tags:
                        skill.tags.append("anti_pattern")

                results.append(skill)
            except Exception as e:
                logger.warning(f"[SkillExtractor] 解析单条失败: {e}, 数据: {item}")
                continue

        filtered = [s for s in results if s.confidence >= 0.4]
        logger.info(
            f"[SkillExtractor] 提取完成: {len(results)} 候选, "
            f"{len(filtered)} 个通过置信度过滤 (>= 0.4)"
        )
        return filtered

    # ==================== 向后兼容：支持 AgentTrace 入口 ====================

    def extract_from_trace(self, trace: AgentTrace) -> list[ExtractedSkill]:
        """旧接口：从 AgentTrace 提取 Skills（内部转换为 ConversationPayload）"""
        payload = ConversationPayload.from_agent_trace(trace)
        return self.extract(payload)

    # ==================== 关键词提取（给 BM25 用） ====================

    def extract_keywords(self, text: str) -> list[str]:
        """从任意文本中提取关键词"""
        try:
            prompt = KEYWORD_EXTRACTION_PROMPT.format(text=text[:2000])
            raw = self._call_llm(prompt, max_tokens=200,
                                 system_prompt="你是一个关键词抽取助手，只输出 JSON 数组。")
            parsed = self.parse_json_safely(raw)
            if isinstance(parsed, list):
                return [str(k) for k in parsed[:10]]
        except Exception as e:
            logger.warning(f"[SkillExtractor] 关键词提取失败: {e}")

        return self._extract_keywords_rule_based(text)

    @staticmethod
    def _extract_keywords_rule_based(text: str) -> list[str]:
        """规则兜底：当 LLM 不可用时使用"""
        import re
        english_terms = re.findall(r'[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*', text)
        tech_terms = re.findall(r'\b[a-z]+[-_]?[a-z0-9]+\b', text.lower())
        keywords = list(set(english_terms + tech_terms))
        return keywords[:10]

    # ==================== 工具方法 ====================

    @staticmethod
    def to_skill_create(extracted: ExtractedSkill, agent_id: str) -> SkillCreate:
        """将 ExtractedSkill 转换为 SkillCreate（准备入库）"""
        return SkillCreate(
            name=extracted.name,
            description=extracted.description,
            skill_type=SkillType(extracted.skill_type),
            content=extracted.content,
            tags=extracted.tags,
            keywords=extracted.keywords,
            creator_agent_id=agent_id,
        )
