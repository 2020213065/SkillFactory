# SkillsFactory

Skill 全生命周期管理平台。以 Plugin 形式集成到多 Agent 系统（OpenClaw / Claude / ...），负责 Skill 的生成、进化、检索、去重与归档。

> 当前状态：**M1 骨架搭建中** — Step 1 (项目初始化) 完成。

## 快速开始

```bash
# 1. 配置密钥
cp .env.example .env
# 在 .env 里填入 SF_KIMI_API_KEY

# 2. 启动服务（开发模式，带热重载）
./start.sh dev

# 3. 健康检查
curl http://localhost:8080/healthz
```

或用 Docker Compose 一键起：

```bash
docker-compose up -d
```

## 目录约定

```
src/skillsfactory/       # Python 源码
config/                  # YAML 配置（value_judge / trigger / lifecycle / ...）
skills/                  # Git 归档目标，运行时不读（只读镜像）
var/                     # 运行时数据（faiss 索引、sqlite 缓存），不入库
scripts/                 # 运维脚本（bootstrap、rebuild-faiss、导入）
tests/
docs/
```

## M1 路线图

- [x] Step 1: 项目初始化（uv + 目录骨架 + 配置雏形）
- [x] Step 2: 存储层（Mongo + Faiss + Kimi embedding + SQLite 缓存）
- [x] Step 3: API 层（`get/create/update/patch/report_usage`）
- [x] Step 4: 数据模型与 schema
- [x] Step 5: 最小闭环
- [x] Step 6: value_judge 规则引擎
- [x] Step 7: Trigger Engine + Creator/Updater
- [x] Step 8: Lifecycle Daemon + Git Archiver

## 配置说明

所有**结构化配置**在 `config/*.yaml`，所有**密钥**通过 `.env` 注入，详见 `src/skillsfactory/config.py` 的分层逻辑。
