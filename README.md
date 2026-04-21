# SkillMemOS — Multi-Agent Shared Skill Memory System

让多个 AI Agent 共享、检索、进化可复用技能的记忆操作系统。

## Architecture (v3)

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Client Layer                                 │
│   OpenClaw  ──MCP──►   Any Agent ──HTTP──►   Agent C ──query──►     │
└─────────────────────────────┬───────────────────────────────────────┘
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│          FastAPI Gateway  /  MCP Server (stdio)                     │
│   POST /ingest     POST /skills/search     GET /episodes  /events   │
└─────────────────────────────┬───────────────────────────────────────┘
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│                MemoryPipeline (3-way Extraction)                    │
│                                                                     │
│   ConversationPayload (OpenAI ChatCompletions 格式)                 │
│            │                                                        │
│            ▼    asyncio.gather(并行)                                │
│   ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐      │
│   │ Episode      │  │ Skill        │  │ EventLog             │      │
│   │ 叙事摘要      │  │ 可复用技能    │  │ 三元组原子事实        │      │
│   │ (段落级)      │  │ (模式级)      │  │ (subj, pred, obj)    │      │
│   └──────┬───────┘  └──────┬───────┘  └──────────┬───────────┘      │
└──────────┼─────────────────┼──────────────────────┼────────────────┘
           ▼                 ▼                      ▼
      episodes 集合     skills 集合              events 集合
                    + FAISS + BM25          (幂等：triple_key)
```

## Three-Layer Memory

| 层 | 定位 | 粒度 | 用途 |
|---|---|---|---|
| **EpisodeLog** | 发生了什么（叙事记忆） | 段落级 | 回放、检索上下文 |
| **Skill** | 可以怎么做（程序性记忆） | 模式级 | 被复用 / 加载进 system prompt |
| **EventLog** | 什么是真的（语义记忆） | 原子级三元组 | 长期偏好、冲突检测 |

## Key Features

- **三层记忆并行提取**：Episode / Skill / EventLog，`asyncio.gather` 并行
- **EventLog 三元组 + 受控词表**：`Predicate` 枚举保证一致性，`triple_key` 幂等
- **Hybrid Retrieval**：关键词(BM25) + 语义(FAISS) + RRF 融合检索
- **MCP Server**：对接 OpenClaw，`python -m src.mcp.server` stdio 暴露工具

## Quick Start

```bash
pip install -r requirements.txt

# 启动 MongoDB (Docker)
docker run -d -p 27017:27017 --name skill-mongo mongo:7

# 配置 (复制并编辑 .env)
cp env.template .env

# ① HTTP API 模式
python -m src.main
python -m demo.quick_start

# ② MCP Server 模式（对接 OpenClaw）
python -m src.mcp.server
```

## MCP Tools (for OpenClaw)

| Tool | 作用 |
|---|---|
| `ingest_conversation(messages, agent_id, ...)` | 对话结束后推送，触发三层提取 |
| `search_skills(query, top_k, retrieve_method)` | 运行时检索可复用技能 |
| `list_active_skills(tags, limit)` | 加载进 system prompt |

## API Endpoints

- `POST /api/v1/ingest` — **v3 三层提取主入口**（推荐）
- `POST /api/v1/extract` — 旧的 AgentTrace 接口（向后兼容）
- `POST /api/v1/skills/search` — 多策略检索
- `GET  /api/v1/episodes` / `GET /api/v1/events` — 三层产物查询
- 其他 CRUD 见 `/docs`

## Tech Stack

- **API**: FastAPI + Uvicorn + MCP Python SDK
- **Storage**: MongoDB (3 collections: skills / episodes / events) + FAISS + BM25
- **LLM**: OpenAI API / 兼容接口 (DeepSeek, etc.)
- **Embedding**: text-embedding-3-small / 本地 BGE

## Inspired By

- [EverMemOS](https://github.com/EverMind-AI/EverOS) — Memory OS for AI agents
