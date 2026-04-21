"""
Prompt 模板 —— LLM 驱动的 Skill 提取

设计思路（对标 EverOS）：

EverOS 有三种提取 prompt：
- episode_mem_prompts.py  → 提取叙事摘要
- foresight_prompts.py    → 提取未来计划
- event_log_prompts.py    → 提取原子事实

我们也有两种 prompt：
- SKILL_EXTRACTION_PROMPT → 从 Agent Trace 中提取可复用技能
- KEYWORD_EXTRACTION_PROMPT → 从 Skill 文本中提取关键词（给 BM25 用）

EverOS 的 prompt 设计原则（我们也遵循）：
1. 明确角色定义
2. 给出输入格式说明
3. 给出输出 JSON schema
4. 用 few-shot 示例引导
5. 加约束条件（防止幻觉、格式错误）
"""


SKILL_EXTRACTION_PROMPT = """你是一个 Skill 提取专家。你的任务是从 AI Agent 的执行轨迹（trace）中，
识别并提取出**可复用的技能模式（Skills）**。

一个好的 Skill 应该满足：
1. **可复用性**：不是针对特定任务的一次性操作，而是可以泛化到类似任务的模式
2. **原子性**：每个 skill 聚焦一个能力点，不要把多个无关能力混在一起
3. **可操作性**：描述足够具体，另一个 Agent 看到后能直接执行

## 输入格式

你会收到一个 Agent 执行轨迹，包含：
- **task**: Agent 接收的任务
- **steps**: Agent 的思考和行动步骤
- **tool_calls**: Agent 调用的工具及结果
- **final_output**: 最终输出
- **success**: 任务是否成功

## 输出要求

请输出 JSON 数组，每个元素代表一个提取出的 Skill：

```json
[
  {{
    "name": "技能名称（简短，10字以内）",
    "description": "技能描述（1-2句话，说明什么场景下用、解决什么问题）",
    "skill_type": "类型：prompt_template / tool_strategy / task_decompose / code_snippet / reasoning_chain",
    "content": "技能的具体内容（可以是 prompt 模板、代码片段、策略描述等）",
    "tags": ["标签1", "标签2"],
    "keywords": ["关键词1", "关键词2", "关键词3"],
    "anti_pattern": false,
    "confidence": 0.8
  }}
]
```

## 约束

- 从**成功**的执行步骤中提取可复用技能（anti_pattern=false）
- 从**失败**的执行步骤中提取"避坑/反模式"技能（anti_pattern=true）
- confidence 取值 0.0-1.0，表示你对该 skill 可复用性的判断
- 如果 trace 中没有可复用的 skill，返回空数组 []
- 每个 trace 最多提取 3 个 skills
- 输出纯 JSON，不要包含 markdown 代码块标记

## Agent 执行轨迹

{trace_content}
"""


KEYWORD_EXTRACTION_PROMPT = """从以下文本中提取 5-10 个关键词/短语，用于搜索检索。
关键词应该是：专业术语、工具名称、方法名称、领域词汇。
不要提取通用词汇（如"使用"、"实现"、"方法"）。

文本：
{text}

请输出 JSON 数组格式：
["关键词1", "关键词2", ...]

输出纯 JSON，不要包含 markdown 代码块标记。
"""


SKILL_MERGE_PROMPT = """你是一个 Skill 优化专家。以下是两个语义相似的 Skills，
请将它们合并为一个更好的版本。

## Skill A
名称: {skill_a_name}
描述: {skill_a_description}
内容: {skill_a_content}
使用次数: {skill_a_usage}，成功率: {skill_a_score}

## Skill B
名称: {skill_b_name}
描述: {skill_b_description}
内容: {skill_b_content}
使用次数: {skill_b_usage}，成功率: {skill_b_score}

请输出合并后的 Skill（JSON 格式）：

```json
{{
  "name": "合并后的名称",
  "description": "合并后的描述",
  "content": "合并后的内容（取两者精华，去除冗余）",
  "tags": ["标签"],
  "keywords": ["关键词"]
}}
```

输出纯 JSON，不要包含 markdown 代码块标记。
"""
