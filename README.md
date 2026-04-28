# SkillsFactory

> Skill 全生命周期管理平台。以 Plugin 形式集成到多 Agent 系统（OpenClaw / Claude / ...），统一负责 Skill 的生成、进化、检索、去重与归档。

---

## 目录

- [SkillsFactory](#skillsfactory)
  - [目录](#目录)
  - [一句话概览](#一句话概览)
  - [先决条件](#先决条件)
  - [快速上手（本地开发）](#快速上手本地开发)
  - [配置体系](#配置体系)
    - [1. 密钥与环境相关 → `.env`](#1-密钥与环境相关--env)
    - [2. 结构化配置 → `config/*.yaml`](#2-结构化配置--configyaml)
      - [分类体系 v2（2026-04-28 重构）](#分类体系-v22026-04-28-重构)
      - [Embedding provider 切换](#embedding-provider-切换)
    - [3. 配置读取入口](#3-配置读取入口)
  - [运行方式](#运行方式)
    - [方式 A：`./start.sh`（推荐，含端口清理）](#方式-astartsh推荐含端口清理)
    - [方式 B：`skillsfactory serve`（CLI）](#方式-bskillsfactory-serve-cli)
    - [方式 C：Docker Compose（一键带 Mongo）](#方式-cdocker-compose一键带-mongo)
  - [常用运维命令](#常用运维命令)
  - [API 速览](#api-速览)
  - [目录结构](#目录结构)
  - [开发与测试](#开发与测试)
  - [M1 路线图](#m1-路线图)
  - [更多文档](#更多文档)

---

## 一句话概览

SkillsFactory 跑在 **FastAPI + MongoDB + FAISS + Kimi Embedding** 上，对外暴露 `get_skills / create / update / patch / report_usage` 五个核心接口，后台由 6 个 Lifecycle Daemon（size_monitor / dedup_inspector / archiver / constraint_digest / git_archiver / updater）驱动 Skill 的自动演化。

完整架构与数据流见 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)。

---

## 先决条件

| 依赖 | 版本 | 说明 |
|---|---|---|
| Python | `>=3.11, <3.13` | faiss-cpu / motor 在 3.13+ 无稳定 wheel |
| [uv](https://github.com/astral-sh/uv) | 最新 | 包管理器，`pip install uv` 即可 |
| MongoDB | 6.0+ | 本地起一个或用 `docker-compose` |
| Kimi API Key | — | 从 [Moonshot 开放平台](https://platform.moonshot.cn/) 申请 |

---

## 快速上手（本地开发）

```bash
# 1. 克隆后进入仓库
cd skillsfactory

# 2. 配置密钥
cp .env.example .env
#   编辑 .env，至少填入 SF_KIMI_API_KEY

# 3. 启动 Mongo（任选其一）
#   (a) 本地已装：mongod --dbpath /path/to/data
#   (b) 只起 Mongo 容器：docker compose up -d mongo

# 4. 初始化 Mongo 索引（首次必跑，幂等）
uv run skillsfactory bootstrap-mongo

# 5. 启动服务（开发模式，热重载）
./start.sh dev

# 6. 健康检查
curl http://localhost:8080/healthz
curl http://localhost:8080/readyz    # 会探 Mongo / Faiss / Embedding 各组件
```

第一次启动时，`start.sh` 会自动：

1. **清理 8080 端口上的旧进程**（用户习惯：build/deploy 前先停服）；
2. `uv sync --extra dev` 同步依赖；
3. 创建 `var/faiss`、`var/logs`、`skills/` 运行时目录；
4. 用 `uvicorn --factory` 启动 `skillsfactory.api.app:create_app`。

---

## 配置体系

配置严格分两层，**所有模块只能通过 `skillsfactory.config.get_settings()` 读配置**，禁止直接读环境变量或 YAML。

### 1. 密钥与环境相关 → `.env`

所有 `SF_` 前缀的环境变量会覆盖 YAML 里的同名字段。模板见 [`.env.example`](.env.example)：

```dotenv
# 只需要填当前 embedding/llm provider 对应的那一个 key
SF_KIMI_API_KEY=sk-xxxxxxxx           # provider=kimi（默认）
# SF_OPENAI_API_KEY=sk-xxxxxxxx       # provider=openai
# SF_DASHSCOPE_API_KEY=sk-xxxxxxxx    # provider=dashscope
# SF_ZHIPU_API_KEY=xxxxxxxx           # provider=zhipu
# provider=local 不需要任何 key

# --- MongoDB（可选，覆盖 config/settings.yaml:mongo.uri）---
# SF_MONGO_URI=mongodb://localhost:27017

# --- 服务监听（可选）---
# SF_PORT=8080
# SF_HOST=0.0.0.0
```

### 2. 结构化配置 → `config/*.yaml`

| 文件 | 内容 |
|---|---|
| `config/settings.yaml` | 服务器、Mongo、**Embedding**（pluggable）、**LLM**（pluggable）、FAISS 基础参数 |
| `config/categories.yaml` | **v2 分类体系**：6 个 canonical L1 领域 + `deprecated_aliases` 兼容段 |
| `config/trigger.yaml` | Trigger Engine 的触发阈值 |
| `config/value_judge.yaml` | 4 维度规则引擎权重与阈值（`domain_focus` 拆 category/type/tag 三信号） |
| `config/lifecycle.yaml` | 6 个 daemon 的 cron 与参数 |

#### 分类体系 v2（2026-04-28 重构）

两条正交轴，Creator / Updater planner 必须遵守：

| 轴 | 枚举 | 值 |
|---|---|---|
| **L1 领域** `SkillCategory` | 6 个 canonical | `devops` / `data_eng` / `backend` / `frontend` / `ai_agent` / `security` |
| **动作维** `SkillType` | 4 个独立值 | `how_to`（默认） / `troubleshooting` / `best_practice` / `reference` |

- 老值兼容读：`backend_dev → backend`、`frontend_dev → frontend`、`business_flow → backend`、`troubleshooting → backend + skill_type=troubleshooting`，由 `canonical_category()` 在 `Skill.from_mongo` 路径做映射。老枚举值保留在 `SkillCategory` 中做 read-only alias，**新 skill 禁用**。
- Split 子 skill 继承**父的** `skill_type`，Merge 结果继承 **winner 的** `skill_type`，LLM 不参与选动作维，避免 4 值枚举跨边界漂移。
- 历史数据迁移：`uv run python scripts/migrate_taxonomy_v2.py`（默认 dry-run，加 `--apply` 才实写，幂等，不 bump version 不发事件）。
- 不变式测试：`tests/test_taxonomy_v2.py` 14 条，改 taxonomy 必须同 PR 更新。

#### Embedding provider 切换

`config/settings.yaml` 的 `embedding.provider` 支持：

| provider | 说明 | 需要的 env 变量 |
|---|---|---|
| `kimi` | Moonshot（默认） | `SF_KIMI_API_KEY` |
| `openai` | OpenAI | `SF_OPENAI_API_KEY` |
| `dashscope` | 阿里百炼 | `SF_DASHSCOPE_API_KEY` |
| `zhipu` | 智谱 GLM | `SF_ZHIPU_API_KEY` |
| `local` | sentence-transformers 本地跑 | 无需 key |
| `custom` | 通用 OpenAI 兼容（自填 `api_base` + `api_key_env`） | 由你指定 |

示例——切到本地 embedding 零成本运行：

```yaml
# config/settings.yaml
embedding:
  provider: local
  model: all-MiniLM-L6-v2
  dim: 384
  local_model_path: sentence-transformers/all-MiniLM-L6-v2
  local_device: cpu
```

```bash
# 安装可选依赖（torch + transformers，~2GB）
uv sync --extra local-embedding
./start.sh dev
```

示例——用 OpenAI 做 embedding、Kimi 做 LLM：

```yaml
# config/settings.yaml
embedding:
  provider: openai
  model: text-embedding-3-small
  dim: 1536

llm:
  provider: kimi
  model: moonshot-v1-8k
```

```dotenv
# .env
SF_OPENAI_API_KEY=sk-...
SF_KIMI_API_KEY=sk-...
```

示例：`config/settings.yaml` 片段

```yaml
server:
  host: 0.0.0.0
  port: 8080
  log_level: INFO

mongo:
  uri: mongodb://localhost:27017
  db_name: skillsfactory

embedding:
  provider: kimi
  model: moonshot-v1-embedding
  dim: 1024

llm:
  provider: kimi
  model: moonshot-v1-8k
```

### 3. 配置读取入口

```python
from skillsfactory.config import get_settings

cfg = get_settings()            # 单例，带 .env + YAML 合并
print(cfg.mongo.uri)            # → mongodb://localhost:27017
print(cfg.embedding.dim)        # → 1024
```

长期资源（Mongo client / FAISS store / Embedding client）一律通过容器单例拿：

```python
from skillsfactory.container import get_container

container = get_container()
await container.startup()       # 由 FastAPI lifespan 自动触发
```

---

## 运行方式

### 方式 A：`./start.sh`（推荐，含端口清理）

```bash
./start.sh dev        # 开发模式：--reload，单 worker
./start.sh prod       # 生产模式：--workers 2，无 reload
```

环境变量覆盖：

```bash
SF_PORT=9090 ./start.sh dev        # 换端口
SF_HOST=127.0.0.1 ./start.sh dev   # 只绑本机
```

### 方式 B：`skillsfactory serve`（CLI）

`start.sh` 的轻量替代，**不含端口清理**，适合已确定端口空闲时用：

```bash
uv run skillsfactory serve --host 0.0.0.0 --port 8080 --reload
```

### 方式 C：Docker Compose（一键带 Mongo）

```bash
# 把 .env 里的 SF_KIMI_API_KEY 准备好
docker compose up -d

# 首次启动后照样要跑一次索引初始化
docker compose exec skillsfactory uv run skillsfactory bootstrap-mongo

# 看日志
docker compose logs -f skillsfactory
```

容器内已自动把 `SF_MONGO_URI` 指向 `mongodb://mongo:27017`，本地 `.env` 的 `SF_KIMI_API_KEY` 会透传进容器。

---

## 常用运维命令

| 场景 | 命令 |
|---|---|
| 创建/修复 Mongo 索引（幂等） | `uv run skillsfactory bootstrap-mongo` |
| 跑 Kimi embedding POC | `uv run python scripts/poc_kimi_embedding.py` |
| 重建 FAISS（Mongo 为 source of truth） | `uv run skillsfactory rebuild-faiss` |
| 分类体系 v1→v2 迁移（dry-run） | `uv run python scripts/migrate_taxonomy_v2.py` |
| 分类体系 v1→v2 迁移（实写） | `uv run python scripts/migrate_taxonomy_v2.py --apply` |
| 手动触发某个 Lifecycle Daemon | `curl -X POST 'http://localhost:8080/v1/admin/lifecycle/run?name=updater'` |
| 查看当前生效配置（脱敏） | `curl http://localhost:8080/v1/admin/config` |
| 查看计数指标 | `curl http://localhost:8080/v1/admin/stats` |

支持的 daemon name：`size_monitor` / `dedup_inspector` / `archiver` / `constraint_digest` / `git_archiver` / `updater`。

---

## API 速览

| Method | Path | 作用 |
|---|---|---|
| GET  | `/healthz` | 存活探针 |
| GET  | `/readyz` | 就绪探针（Mongo / FAISS / Embedding） |
| GET  | `/v1/skills` | 检索 skills（SDK.get_skills 入口） |
| GET  | `/v1/skills/{id}` | 获取单个 skill（最新版本） |
| POST | `/v1/skills` | 创建 skill（Creator Agent 落地前的手动入口） |
| PUT  | `/v1/skills/{id}` | 整体更新（发新版本） |
| POST | `/v1/skills/{id}/patch` | 模糊 find-and-replace（Updater Agent 钩子） |
| POST | `/v1/skills/{id}/usage` | 上报 success/failure（feeds success_rate / constraints） |
| POST | `/v1/events` | Event ingest（value_judge / trigger 的上游） |
| POST | `/v1/admin/lifecycle/run` | 手动触发 daemon |

完整接口契约见 `src/skillsfactory/api/schemas.py` 与 `docs/ARCHITECTURE.md` §4。

---

## 目录结构

```
src/skillsfactory/       # Python 源码（src layout）
  api/                   # FastAPI 路由层
  core/                  # 业务核心（SkillService / Retriever / Lifecycle / Updater / ...）
  storage/               # Mongo / FAISS / Embedding cache 客户端
  models/                # Pydantic 数据模型
  config.py              # Settings（.env + YAML 合并）
  container.py           # 资源容器单例
  cli.py                 # `skillsfactory` CLI 入口

config/                  # YAML 结构化配置（非密钥）
skills/                  # Skill 的 Git 归档镜像（运行时只读 Mongo，该目录仅供人工审计）
var/                     # 运行时数据（FAISS 索引、SQLite embedding 缓存），.gitignore
scripts/                 # 运维脚本（POC / 批量导入等）
tests/                   # pytest（asyncio mode=auto）
docs/                    # 人类可读的架构文档
.workbuddy/              # WorkBuddy Agent 的长期记忆与自动化配置
```

---

## 开发与测试

```bash
# 一次性装齐 dev 依赖
uv sync --extra dev

# 跑全量测试
uv run pytest

# 只跑某一 step
uv run pytest tests/test_step9_updater_llm.py -q

# Lint & type-check（已在 pyproject 配好 ruff + mypy）
uv run ruff check .
uv run mypy src/
```

测试约定：

- 所有异步测试走 `pytest-asyncio`（`asyncio_mode = "auto"`）；
- Mongo 相关测试优先用 `tests/fake_mongo.py` 的 `FakeMongo/FakeCollection/FakeContainer`，避免本地必须装 Mongo；
- `/readyz` 的测试要兼容「有本地 Mongo」和「无本地 Mongo」两种环境（断言 200 或 503 都接受）。

---

## M1 路线图

- [x] Step 1: 项目初始化（uv + 目录骨架 + 配置雏形）
- [x] Step 2: 存储层（Mongo + FAISS + Kimi embedding + SQLite 缓存）
- [x] Step 3: API 层（`get/create/update/patch/report_usage`）
- [x] Step 4: 数据模型与 schema
- [x] Step 5: 最小闭环
- [x] Step 6: value_judge 规则引擎
- [x] Step 7: Trigger Engine + Creator/Updater
- [x] Step 8: Lifecycle Daemon + Git Archiver
- [x] Step 9: Updater Agent（Split / Merge，Kimi LLM 落地）
- [x] 分类体系 v2 重构（6 类 L1 + 4 值 SkillType，2026-04-28）
- [ ] Step 10: SDK / Dashboard（待定）
- [ ] Retriever 模块独立化（双字段 allow-list + 空桶降级 + tag_overlap rerank）

---

## 更多文档

- 📐 **技术架构**：[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Step 1–9 完整架构、数据流、daemon 细节、踩坑速查
- 🤖 **Agent 协作记忆**：`.workbuddy/memory/MEMORY.md` — 项目长期约定与踩坑经验（WorkBuddy Agent 使用）

遇到问题可以：

1. 先 `curl http://localhost:8080/readyz` 看组件状态；
2. 查 `var/logs/` 或 stdout 结构化日志（`structlog` JSON 输出）；
3. 翻 `docs/ARCHITECTURE.md` §10 的踩坑表。
