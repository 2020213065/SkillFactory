"""
Extractor 基类 —— 抽取 LLM 调用 / JSON 解析等共用逻辑

设计参考 EverOS 的 BaseMemoryExtractor：
- 子类只需实现 `build_prompt` 和 `parse_result`
- LLM 调用、鲁棒 JSON 解析等通用行为由基类提供
"""

import json
import re
from abc import ABC, abstractmethod
from typing import Any, Optional
from loguru import logger

from src.config import settings
from src.models.skill import ConversationPayload, ConversationMessage


class BaseExtractor(ABC):
    """LLM 驱动的抽取器抽象基类"""

    #: 子类可覆盖：单次 LLM 调用的最大 token
    max_tokens: int = 2000

    def __init__(self):
        self._llm_client = None

    # ==================== LLM 客户端 ====================

    def _get_llm_client(self):
        if self._llm_client is None:
            if not settings.OPENAI_API_KEY:
                raise ValueError(
                    "自动提取需要 LLM API。请配置 OPENAI_API_KEY。"
                    "你可以使用 OpenAI、DeepSeek、或任何兼容 OpenAI API 的服务。"
                )
            from openai import OpenAI
            kwargs = {"api_key": settings.OPENAI_API_KEY}
            if settings.OPENAI_BASE_URL:
                kwargs["base_url"] = settings.OPENAI_BASE_URL
            self._llm_client = OpenAI(**kwargs)
        return self._llm_client

    def _call_llm(
        self,
        prompt: str,
        system_prompt: str = "你是一个专业的信息抽取助手。请只输出 JSON，不要包含其他文本。",
        max_tokens: Optional[int] = None,
    ) -> Optional[str]:
        try:
            client = self._get_llm_client()
            response = client.chat.completions.create(
                model=settings.LLM_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                temperature=settings.LLM_TEMPERATURE,
                max_tokens=max_tokens or self.max_tokens,
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"{self.__class__.__name__} LLM 调用失败: {e}")
            return None

    # ==================== 对话格式化 ====================

    @staticmethod
    def format_conversation(
        payload: ConversationPayload,
        max_messages: int = 40,
        max_content_len: int = 600,
    ) -> str:
        """
        将 ConversationPayload 格式化为 LLM 可读的纯文本

        控制单条消息与总消息数，避免超长 context。
        """
        parts: list[str] = []

        # 元信息块
        meta_lines = [f"[Conversation ID] {payload.conversation_id}",
                      f"[Agent] {payload.agent_id}"]
        if payload.task:
            meta_lines.append(f"[Task] {payload.task}")
        if payload.success is not None:
            meta_lines.append(f"[Success] {payload.success}")
        if payload.duration_seconds is not None:
            meta_lines.append(f"[Duration] {payload.duration_seconds:.1f}s")
        parts.append("\n".join(meta_lines))

        # 消息列表（取末尾 max_messages 条，保留最相关的上下文）
        messages = payload.messages[-max_messages:]
        parts.append("\n---- Messages ----")

        for idx, msg in enumerate(messages):
            parts.append(BaseExtractor._format_message(msg, idx, max_content_len))

        return "\n".join(parts)

    @staticmethod
    def _format_message(msg: ConversationMessage, idx: int, max_len: int) -> str:
        role = msg.role
        header = f"[{idx}] {role}"
        if msg.name:
            header += f"({msg.name})"

        body_parts: list[str] = []
        if msg.content:
            content = msg.content if len(msg.content) <= max_len else msg.content[:max_len] + "..."
            body_parts.append(content)

        if msg.tool_calls:
            for tc in msg.tool_calls:
                fn = tc.get("function", {}) if isinstance(tc, dict) else {}
                name = fn.get("name", "unknown")
                args = str(fn.get("arguments", ""))[:200]
                body_parts.append(f"<tool_call name={name} args={args}>")

        if msg.tool_call_id:
            body_parts.append(f"<tool_result id={msg.tool_call_id}>")

        body = "\n  ".join(body_parts) if body_parts else "(empty)"
        return f"{header}: {body}"

    # ==================== JSON 鲁棒解析 ====================

    @staticmethod
    def parse_json_safely(text: Optional[str]) -> Any:
        """
        安全解析 JSON（处理 LLM 输出的格式问题）

        处理：markdown 代码块包裹 / 前后额外文本 / 纯对象或数组
        """
        if not text:
            return None

        text = re.sub(r'^```(?:json)?\s*', '', text.strip())
        text = re.sub(r'\s*```$', '', text.strip())

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        for pattern in [r'\[[\s\S]*\]', r'\{[\s\S]*\}']:
            match = re.search(pattern, text)
            if match:
                try:
                    return json.loads(match.group())
                except json.JSONDecodeError:
                    continue

        logger.warning(f"JSON 解析失败，原始文本前200字: {text[:200]}...")
        return None

    # ==================== 抽象接口 ====================

    @abstractmethod
    def extract(self, payload: ConversationPayload):
        """子类实现：从对话载荷中抽取特定类型的产物"""
        raise NotImplementedError
