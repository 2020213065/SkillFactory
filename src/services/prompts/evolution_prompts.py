"""
PR-3 Evolution Prompts —— 基于 UsageRecord 证据让 LLM 生成结构化 Patch

LLM 输出严格 schema:
{
  "patches": [
    {
      "patch_type": "OPTIMIZE_STEPS" | "APPEND_PITFALL" | "APPEND_VERIFICATION",
      "rationale": "<1-2 句解释为什么要这么改>",
      "evidence_usage_ids": ["uuid", ...],
      "payload": { ... 依 patch_type 而定 ... }
    }
  ]
}

各 patch_type 的 payload 约定：
  OPTIMIZE_STEPS:      {"new_steps": [str, ...]}              # 完整替换 manifest.steps
  APPEND_PITFALL:      {"title": str, "description": str,     # 追加到 manifest.pitfalls
                        "trigger": str, "mitigation": str}
  APPEND_VERIFICATION: {"name": str, "description": str,      # 追加到 manifest.verification
                        "command": str | null}
"""

from __future__ import annotations


EVOLVE_SYSTEM_PROMPT = (
    "你是一个 Skill 进化评审员。你的任务是阅读某个 Skill 的当前定义，"
    "并根据最近若干次真实使用记录（UsageRecord）和关联的原子事实（EventLog），"
    "判断 Skill 是否需要改进。"
    "\n\n严格遵守："
    "\n1. 只输出 JSON，不要添加任何说明文字或 markdown 代码块。"
    "\n2. 只在有明确证据支撑时才提出 patch；没有就返回 {\"patches\": []}。"
    "\n3. 每个 patch 必须引用具体的 evidence_usage_ids。"
    "\n4. 不允许提出 FREEZE_SCRIPT / ROLLBACK / EDIT_METADATA 类型（它们由其它机制处理）。"
    "\n5. 不允许重复现有 manifest 中已存在的内容。"
)


def build_evolve_prompt(
    skill_name: str,
    skill_description: str,
    current_manifest_json: str,
    usage_records_text: str,
    event_log_text: str,
    max_patches: int = 3,
) -> str:
    return f"""## 任务
分析该 Skill 的使用情况，提出最多 {max_patches} 条改进 patch。

## Skill 当前定义
- name: {skill_name}
- description: {skill_description}
- manifest:
```json
{current_manifest_json}
```

## 最近的使用记录（UsageRecord）
{usage_records_text}

## 关联原子事实（EventLog 三元组）
{event_log_text}

## 输出 Schema
严格按以下格式输出 JSON：

```json
{{
  "patches": [
    {{
      "patch_type": "OPTIMIZE_STEPS" | "APPEND_PITFALL" | "APPEND_VERIFICATION",
      "rationale": "为什么要改",
      "evidence_usage_ids": ["<usage_id>", ...],
      "payload": {{
        // OPTIMIZE_STEPS:      {{"new_steps": ["step1", "step2", ...]}}
        // APPEND_PITFALL:      {{"title": "...", "description": "...", "trigger": "...", "mitigation": "..."}}
        // APPEND_VERIFICATION: {{"name": "...", "description": "...", "command": "..." | null}}
      }}
    }}
  ]
}}
```

## 判定原则
- 若多次 usage 的 `observed_issues` 指向同一个失败模式 → 建议 APPEND_PITFALL。
- 若多次 usage 的 `suggested_steps` 收敛到一个更优顺序，或明显缺少关键步骤 → 建议 OPTIMIZE_STEPS。
- 若 usage 的 `suggested_verifications` 给出新的检查方法 → 建议 APPEND_VERIFICATION。
- 若现有 manifest 中已有完全相同的 pitfall/verification，则不要重复提出。
- 没有明确证据则返回空数组：{{"patches": []}}。
"""
