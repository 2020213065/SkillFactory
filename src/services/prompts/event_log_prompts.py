"""
EventLog 原子事实提取 Prompt

对标 EverOS 的 event_log_prompts.py：
从对话历史中提取 (subject, predicate, object) 三元组形式的原子事实。
谓词采用受控词表，保证一致性。
"""

# 注：{{ }} 是 str.format 的转义，用于在模板中保留字面的 {} 符号
EVENT_LOG_EXTRACTION_PROMPT = """你是一个事实抽取专家。你的任务是从 AI Agent 与用户的对话历史中，
提取**原子级的事实三元组（EventLog）**。

每条事实的形式为 `(subject, predicate, object)`，用于记录：
- 用户偏好（user prefers X）
- 项目事实（repo_X uses Y）
- 约束规则（project requires Z）
- 反面模式（tool avoids Q）

## 谓词词表（predicate 必须从以下值中选一个）

| 谓词 | 含义 | 示例 |
|---|---|---|
| prefers | 偏好 | (user, prefers, Python 3.11) |
| uses | 使用 | (repo_main, uses, pnpm) |
| requires | 必需 | (build, requires, Node>=18) |
| avoids | 避免 | (user, avoids, tab 缩进) |
| knows | 知道/掌握 | (agent, knows, LangChain) |
| owns | 拥有 | (alice, owns, repo_foo) |
| located_in | 位于 | (config.yaml, located_in, src/config) |
| depends_on | 依赖 | (module_A, depends_on, module_B) |
| has_role | 具有角色 | (alice, has_role, admin) |
| equals | 等同 | (project_id, equals, "abc123") |
| contains | 包含 | (utils.py, contains, parse_json) |
| produces | 产出 | (build_script, produces, dist.zip) |
| fails_on | 在...失败 | (tool_X, fails_on, large_input) |
| succeeds_on | 在...成功 | (strategy_Y, succeeds_on, retry) |
| other | 兜底 | 以上都不合适时用 other，并在 predicate_raw 保留原词 |

## 设计原则

1. **原子性**：一条事实只表达一个 (subject, predicate, object)，不要嵌套
2. **可审计**：如果可以，附上原文引用片段到 source_quote
3. **置信度**：越明确直接的陈述置信度越高（0.9+），推断得出的较低（0.5-0.7）
4. **否定事实**：polarity=false 表示否定（如 user 明确说"不要用 X"）
5. **不要提取临时对话内容**：如"请帮我..."这种请求本身不是事实

## 输入

你会收到 OpenAI ChatCompletions 格式的对话消息。

## 输出要求

输出 JSON 数组（每条一个事实），**谓词字段直接用英文词表的值**：

```json
[
  {{
    "subject": "user",
    "predicate": "prefers",
    "object": "Python 3.11",
    "polarity": true,
    "confidence": 0.9,
    "source_quote": "我习惯用 Python 3.11 写项目",
    "tags": ["语言偏好"]
  }},
  {{
    "subject": "repo_skill-memory-os",
    "predicate": "uses",
    "object": "FastAPI",
    "polarity": true,
    "confidence": 0.95,
    "source_quote": "from fastapi import FastAPI",
    "tags": ["技术栈"]
  }}
]
```

## 约束

- 一次对话最多提取 15 条事实
- 不确定的事实不要提取（confidence 会过低）
- 如果对话中没有可提取的原子事实，返回 []
- 输出纯 JSON，不要包含 markdown 代码块标记

## 对话历史

{conversation_content}
"""
