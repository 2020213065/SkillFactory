"""
Episode 叙事摘要提取 Prompt

对标 EverOS 的 episode_mem_prompts.py：
从对话历史中提炼"发生了什么、结果如何"，是段落级的叙事记忆。
"""

EPISODE_EXTRACTION_PROMPT = """你是一个对话叙事分析专家。你的任务是从 AI Agent 与用户的对话历史中，
提炼出**段落级的叙事摘要（Episode）**，完整保留事件脉络。

## 设计原则

1. **保留脉络**：不要只给一句话总结，要保留关键动作序列
2. **忠实事实**：只描述对话中真实发生的事，不要推测未发生的
3. **可检索**：summary 应包含关键技术名词，便于后续检索

## 输入

你会收到 OpenAI ChatCompletions 格式的对话消息（role + content + tool_calls）。

## 输出要求

输出 JSON 对象，包含以下字段：

```json
{{
  "title": "一句话标题，20字以内（如：使用pandas分析销售数据并可视化）",
  "summary": "段落级叙事摘要，150-400字，描述整个对话做了什么，按时间顺序",
  "key_actions": [
    "关键动作1（动词开头，简洁）",
    "关键动作2",
    "..."
  ],
  "outcome": "最终结果描述（成功/失败/部分完成，以及达成的产出）",
  "participants": ["user", "agent", "python_repl", "..."],
  "tags": ["领域标签1", "领域标签2"]
}}
```

## 约束

- 一次对话只提取 1 个 Episode（除非对话主题发生明显切换）
- key_actions 最多 8 条
- participants 包含所有参与方：user / agent / 以及具体工具名
- 输出纯 JSON，不要包含 markdown 代码块标记

## 对话历史

{conversation_content}
"""
