"""
SkillMemOS MCP Server —— 基于官方 MCP Python SDK（FastMCP）

对外暴露的工具（面向 OpenClaw 等 MCP 客户端）：

1. ingest_conversation(messages, agent_id, task?, success?)
   对话结束后调用。系统会并行提取 Episode / Skill / EventLog。

2. search_skills(query, top_k?, retrieve_method?)
   Agent 运行时检索可复用技能。

3. list_active_skills(tags?, limit?)
   加载 system prompt 时拉取"激活状态"的技能集合。

启动方式（stdio transport）：
    python -m src.mcp.server

依赖：
    pip install "mcp>=1.0"  (官方 Python SDK)
"""

from __future__ import annotations

from typing import Any, Optional
from loguru import logger

from src.models.skill import (
    ConversationPayload, ConversationMessage,
    SkillSearchRequest, RetrieveMethod, SkillStatus,
    UsageRecordCreate, UsageOutcome,
)
from src.services.skill_service import SkillService


# ---------- 延迟导入 MCP SDK ----------
# 注：本模块位于 `src.mcp` 子包下，但 Python 3 默认绝对导入，
# 下面的 `from mcp.server.fastmcp` 会解析到顶层 pip 安装的 `mcp` SDK，而非本地子包。
try:
    from mcp.server.fastmcp import FastMCP
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "MCP SDK 未安装。请执行: pip install 'mcp>=1.0'"
    ) from e


# ---------- 全局服务实例（stdio server 生命周期内复用） ----------

_service: Optional[SkillService] = None


def _get_service() -> SkillService:
    global _service
    if _service is None:
        svc = SkillService()
        svc.initialize()
        _service = svc
    return _service


# ---------- FastMCP Server ----------

mcp = FastMCP("skillmemos")


@mcp.tool()
def ingest_conversation(
    messages: list[dict[str, Any]],
    agent_id: str,
    task: Optional[str] = None,
    system_prompt: Optional[str] = None,
    success: Optional[bool] = None,
    duration_seconds: Optional[float] = None,
    metadata: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    将对话历史推送到 SkillMemOS，触发三层记忆提取（Episode / Skill / EventLog）。

    参数:
        messages: OpenAI ChatCompletions 格式的消息列表
                  [{"role": "user|assistant|system|tool", "content": ..., "tool_calls": [...]}, ...]
        agent_id: 发起对话的 Agent 标识
        task: 可选，用户任务描述
        system_prompt: 可选，Agent 使用的 system prompt
        success: 可选，任务是否成功
        duration_seconds: 可选，执行耗时
        metadata: 可选，任意扩展元信息

    返回:
        {
          "conversation_id": ...,
          "stats": {"episodes": N, "skills": N, "events_total": N, ...},
          "skill_ids": [...],
          "episode_ids": [...]
        }
    """
    service = _get_service()

    parsed_messages = [ConversationMessage(**m) for m in messages]
    payload = ConversationPayload(
        agent_id=agent_id,
        messages=parsed_messages,
        task=task,
        system_prompt=system_prompt,
        success=success,
        duration_seconds=duration_seconds,
        metadata=metadata or {},
    )
    result = service.ingest_conversation(payload)
    return {
        "conversation_id": result.conversation_id,
        "stats": result.stats,
        "skill_ids": [s.skill_id for s in result.skills],
        "episode_ids": [e.episode_id for e in result.episodes],
        "event_ids": [e.event_id for e in result.events],
    }


@mcp.tool()
def search_skills(
    query: str,
    top_k: int = 5,
    retrieve_method: str = "rrf",
    tags: Optional[list[str]] = None,
) -> list[dict[str, Any]]:
    """
    检索可复用技能。

    参数:
        query: 查询文本
        top_k: 返回条数（1-20）
        retrieve_method: keyword / vector / hybrid / rrf（默认 rrf）
        tags: 可选，标签过滤

    返回: [{skill_id, name, description, content, similarity, match_source}, ...]
    """
    service = _get_service()
    try:
        method = RetrieveMethod(retrieve_method)
    except ValueError:
        method = RetrieveMethod.RRF

    request = SkillSearchRequest(
        query=query,
        retrieve_method=method,
        top_k=max(1, min(top_k, 20)),
        tags=tags,
    )
    results = service.search_skills(request)
    return [
        {
            "skill_id": r.skill.skill_id,
            "name": r.skill.name,
            "description": r.skill.description,
            "skill_type": r.skill.skill_type.value,
            "content": r.skill.content,
            "tags": r.skill.tags,
            "similarity": r.similarity,
            "match_source": r.match_source,
        }
        for r in results
    ]


@mcp.tool()
def list_active_skills(
    tags: Optional[list[str]] = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """
    列出当前 ACTIVE 状态的技能（适合加载进 system prompt）。

    参数:
        tags: 可选，标签过滤
        limit: 返回条数上限（1-100）

    返回: [{skill_id, name, description, skill_type, tags}, ...]
    """
    service = _get_service()
    skills = service.list_skills(
        status=SkillStatus.ACTIVE,
        tags=tags,
        skip=0,
        limit=max(1, min(limit, 100)),
    )
    return [
        {
            "skill_id": s.skill_id,
            "name": s.name,
            "description": s.description,
            "skill_type": s.skill_type.value,
            "tags": s.tags,
        }
        for s in skills
    ]


# ---------- v4 / PR-1: Skill 进化相关工具 ----------

@mcp.tool()
def record_skill_usage(
    skill_id: str,
    agent_id: str,
    outcome: str = "success",
    conversation_id: Optional[str] = None,
    task: Optional[str] = None,
    duration_seconds: Optional[float] = None,
    observed_issues: Optional[list[str]] = None,
    suggested_steps: Optional[list[str]] = None,
    suggested_verifications: Optional[list[str]] = None,
    scripts_written: Optional[list[dict[str, Any]]] = None,
    comment: Optional[str] = None,
) -> dict[str, Any]:
    """
    Agent 复用某 skill 后调用，记录一次使用。

    参数:
        skill_id: 被使用的 skill_id
        agent_id: 调用方
        outcome: success / failure / partial（默认 success）
        observed_issues: 遇到的新坑/边界情况
        suggested_steps: Agent 认为更优的步骤顺序
        suggested_verifications: Agent 认为应补充的验证方法
        scripts_written: 本次执行中写过的脚本，格式 [{filename, language, purpose, code}]
    """
    service = _get_service()
    try:
        outcome_enum = UsageOutcome(outcome)
    except ValueError:
        outcome_enum = UsageOutcome.SUCCESS

    req = UsageRecordCreate(
        skill_id=skill_id,
        agent_id=agent_id,
        outcome=outcome_enum,
        conversation_id=conversation_id,
        task=task,
        duration_seconds=duration_seconds,
        observed_issues=observed_issues or [],
        suggested_steps=suggested_steps or [],
        suggested_verifications=suggested_verifications or [],
        scripts_written=scripts_written or [],
        comment=comment,
    )
    usage = service.record_skill_usage(req)
    return {
        "usage_id": usage.usage_id,
        "skill_id": usage.skill_id,
        "skill_version": usage.skill_version,
        "outcome": usage.outcome.value,
    }


@mcp.tool()
def list_skill_versions(skill_id: str) -> list[dict[str, Any]]:
    """
    查询某 skill 所在版本链上的所有版本（按 version 升序）。
    """
    service = _get_service()
    infos = service.list_skill_versions(skill_id)
    return [
        {
            "skill_id": i.skill_id,
            "name": i.name,
            "version": i.version,
            "status": i.status.value,
            "parent_skill_id": i.parent_skill_id,
            "created_at": i.created_at.isoformat(),
            "changelog_summary": i.changelog_summary,
        }
        for i in infos
    ]


@mcp.tool()
def rollback_skill(
    skill_id: str,
    to_version: int,
    rationale: str = "",
    operator: str = "human",
) -> dict[str, Any]:
    """
    回滚到某历史版本。会生成一条新的 ACTIVE 版本（内容复制自目标版本），
    旧 ACTIVE 被标为 DEPRECATED。
    """
    service = _get_service()
    new_skill = service.rollback_skill(
        skill_id=skill_id,
        to_version=to_version,
        rationale=rationale,
        operator=operator,
    )
    return {
        "skill_id": new_skill.skill_id,
        "name": new_skill.name,
        "version": new_skill.version,
        "status": new_skill.status.value,
        "parent_skill_id": new_skill.parent_skill_id,
    }


@mcp.tool()
def render_skill_as_markdown(skill_id: str) -> dict[str, Any]:
    """
    把 skill 渲染为 SKILL.md 文本 + scripts 字典。

    返回:
        {
          "skill_id": ...,
          "name": ...,
          "version": N,
          "markdown": "<SKILL.md 完整文本>",
          "scripts": {"file.py": "<源码>", ...}
        }

    消费方（如 OpenClaw）可直接把 markdown 写入 `<skill_dir>/SKILL.md`,
    把 scripts 里每条写入 `<skill_dir>/scripts/<filename>`,以供热加载。
    """
    service = _get_service()
    rendered = service.render_skill_as_markdown(skill_id)
    if rendered is None:
        return {"error": f"skill_id={skill_id} not found"}
    return {
        "skill_id": rendered.skill_id,
        "name": rendered.name,
        "version": rendered.version,
        "markdown": rendered.markdown,
        "scripts": rendered.scripts,
    }


@mcp.tool()
def freeze_skill_script(
    skill_id: str,
    filename: str,
    code: str,
    language: str = "python",
    purpose: str = "",
    operator: str = "human",
) -> dict[str, Any]:
    """
    人工固化某个脚本到 skill。

    说明:
      - 会基于当前 ACTIVE 版本派生新版本，把该脚本加入 manifest.scripts
      - 若 skill 中已存在签名相似的脚本，则只累加 usage_count，不创建新版本
      - 连续相似脚本的"自动固化"无需手动调用本工具，record_skill_usage 会自动触发
    """
    service = _get_service()
    try:
        new_skill = service.freeze_skill_script(
            skill_id=skill_id, filename=filename, code=code,
            language=language, purpose=purpose, operator=operator,
        )
    except ValueError as e:
        return {"error": str(e)}
    return {
        "skill_id": new_skill.skill_id,
        "name": new_skill.name,
        "version": new_skill.version,
        "status": new_skill.status.value,
        "scripts_count": len(new_skill.manifest.scripts) if new_skill.manifest else 0,
    }


@mcp.tool()
def evolve_skill(
    skill_id: str,
    operator: str = "human",
    force: bool = False,
) -> dict[str, Any]:
    """
    手动触发一次 LLM 深度进化（PR-3）。

    LLM 会结合最近的 UsageRecord 与 EventLog，提出三类改进：
      - OPTIMIZE_STEPS：步骤顺序优化 / 补遗漏
      - APPEND_PITFALL：新的失败模式/边界情况
      - APPEND_VERIFICATION：新的验证方法

    返回:
      {
        "patches": [
          {"patch_type": "...", "rationale": "...", "to_version": N,
           "status": "applied|proposed", ...}
        ],
        "count": K
      }
    若返回 count=0，说明未达到触发条件或 LLM 未提出有效改动。
    """
    service = _get_service()
    try:
        patches = service.evolve_skill(skill_id=skill_id, operator=operator, force=force)
    except ValueError as e:
        return {"error": str(e)}
    return {
        "count": len(patches),
        "patches": [
            {
                "patch_id": p.patch_id,
                "patch_type": p.patch_type.value,
                "from_version": p.from_version,
                "to_version": p.to_version,
                "status": p.status,
                "rationale": p.rationale,
                "evolved_from_usage_ids": p.evolved_from_usage_ids,
            }
            for p in patches
        ],
    }


@mcp.tool()
def list_skill_patches(
    skill_id: str,
    include_chain: bool = False,
    patch_type: Optional[str] = None,
    limit: int = 50,
) -> dict[str, Any]:
    """
    查询 skill 的进化账本。

    参数:
      - include_chain=True：返回该版本链上所有版本的 patches
      - patch_type：筛选类型（OPTIMIZE_STEPS / APPEND_PITFALL / APPEND_VERIFICATION
                               / FREEZE_SCRIPT / ROLLBACK / EDIT_METADATA）
    """
    service = _get_service()
    types = [patch_type] if patch_type else None
    if include_chain:
        patches = service.list_skill_patches(
            root_skill_id=skill_id, patch_types=types, limit=limit,
        )
    else:
        patches = service.list_skill_patches(
            skill_id=skill_id, patch_types=types, limit=limit,
        )
    return {
        "count": len(patches),
        "patches": [
            {
                "patch_id": p.patch_id,
                "patch_type": p.patch_type.value,
                "from_skill_id": p.from_skill_id,
                "from_version": p.from_version,
                "to_skill_id": p.to_skill_id,
                "to_version": p.to_version,
                "status": p.status,
                "rationale": p.rationale,
                "triggered_by": p.triggered_by,
                "timestamp": p.timestamp.isoformat(),
            }
            for p in patches
        ],
    }


# ---------- 入口 ----------

def main():
    logger.info("启动 SkillMemOS MCP Server (stdio transport)...")
    _get_service()  # 预热
    mcp.run()


if __name__ == "__main__":
    main()
