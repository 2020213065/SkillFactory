"""
MCP 服务封装包 —— 将 SkillMemOS 能力通过 Model Context Protocol 暴露给 Agent。

当前暴露工具：
- ingest_conversation：对话结束后推送对话历史，触发三层提取
- search_skills：语义 + 关键词混合检索
- list_active_skills：列出当前可用技能（用于加载到 system prompt）

启动方式（stdio）：
    python -m src.mcp.server
"""
