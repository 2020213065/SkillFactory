# SkillMemOS v2 —— 大模型应用岗位面试准备

> 项目定位：多 Agent 共享技能记忆系统，让 AI Agent 能自动提取、检索、进化和合并可复用技能。

---

## 一、项目一句话 Pitch

> "SkillMemOS 是一个 Multi-Agent 共享技能记忆基础设施。Agent 完成任务后，系统自动从对话中提取三层记忆（情节、技能、语义事实），通过 BM25 + FAISS + RRF 混合检索服务后续 Agent，并通过 LLM 驱动的使用反馈闭环不断优化技能质量，最终通过聚类合并消除知识库冗余。"

---

## 二、系统架构图（文字版）

```
┌────────────────────────────────────────────────────────────┐
│                    外部 Agent / OpenClaw                    │
│          POST /ingest  │  POST /skills/search               │
│          POST /skills/usage  │  GET /skills/clusters         │
└──────────────────┬──────────────────────────────────────────┘
                   │ HTTP REST / MCP stdio
                   ▼
┌────────────────────────────────────────────────────────────┐
│                  FastAPI Gateway Layer                      │
└──────┬───────────────────┬────────────────────┬────────────┘
       │                   │                    │
       ▼                   ▼                    ▼
┌────────────┐   ┌──────────────────┐   ┌─────────────────┐
│MemoryPipeline│  │  SkillService     │   │  SkillEvolver   │
│(async 三层  │  │ (CRUD + 混合检索)  │   │ (进化编排器)     │
│ 并行提取)   │  └──────────────────┘   └────────┬────────┘
└─────┬──────┘                                   │
      │                             ┌────────────┼────────────┐
      ▼                             ▼            ▼            ▼
┌──────────────┐           ScriptFreezer  EvolutionLLM  SkillClusterer
│ 三层 Extractor│           (脚本固化)    (步骤优化)    (相似度聚类)
│ - Episode     │                                              │
│ - Skill       │                                       SkillMerger
│ - EventLog    │                                       (LLM 合并)
└──────┬───────┘
       │
       ▼
┌─────────────────────────────────────┐
│         三库同步存储层               │
│  MongoDB（元数据）                  │
│  FAISS（语义向量索引）               │
│  BM25Store（关键词倒排索引）          │
└─────────────────────────────────────┘
```

---

## 三、核心技术亮点 & 面试高频问题

### 3.1 三层记忆体系

**Q: 为什么要设计三层记忆？**

> A: 参考认知科学的记忆分层：
> - **EpisodeLog（情节记忆）**：记录"发生了什么"，段落级别，用于上下文回溯
> - **Skill（程序记忆）**：记录"怎么做"，可复用的技能模式，是核心产物
> - **EventLog（语义记忆）**：记录"什么是真的"，原子三元组 (Subject, Predicate, Object)，用于长期偏好和冲突检测
>
> 单一记忆类型（v1 只有 Skill）信息密度不够，无法支撑复杂的 Agent 上下文管理。

**Q: EventLog 的 Predicate 枚举有什么意义？**

> A: Controlled vocabulary（受控词表）。
> LLM 自由提取的谓词会导致 `likes`、`prefers`、`favors` 混用，无法做结构化查询。
> 枚举限制为 15 个标准谓词，LLM 被强制选择最接近的，`OTHER` 作为兜底。
> 这是一个"宁缺毋滥"的设计决策——精确性 > 覆盖率。

---

### 3.2 三库同步架构

**Q: 为什么要用三个存储而不是一个？**

> A: 每个存储解决不同的问题：
> - **MongoDB**：灵活文档存储，支持复杂元数据查询（按状态、标签过滤）
> - **FAISS**：毫秒级近似最近邻（ANN）语义搜索，向量维度 1536
> - **BM25**：关键词精确匹配，对专业术语/代码名称效果远好于向量
>
> 三者互补，写入时三库同步，读取时 RRF 融合排名。

**Q: 三库写入的一致性怎么保证？**

> A: 目前是 best-effort（尽力而为）一致性，不是强一致：
> 1. 先写 MongoDB（元数据），成功后再写 FAISS 和 BM25
> 2. 若 FAISS/BM25 写入失败，`has_embedding=False` 标记，skill 仍可通过关键词找到
> 3. 系统关闭时 `vector_store.save()` 持久化到磁盘
>
> 面试追问：生产级别需要分布式事务或最终一致性补偿（定期扫描 has_embedding=False 的技能重建索引）。

---

### 3.3 混合检索与 RRF

**Q: 什么是 RRF，为什么比 score 加权平均好？**

> A: RRF（Reciprocal Rank Fusion）公式：
> ```
> score(d) = Σ 1 / (k + rank_i(d))
> ```
> k=60 是平滑参数（防止排名第 1 的文档权重过大）。
>
> **优于加权平均的原因：量纲不同**。
> BM25 分数可能是 0-20，余弦相似度是 0-1。
> 直接加权平均会被 BM25 绝对分数主导。
> RRF 只看排名（序数），天然消除量纲差异。
>
> 论文（Cormack 2009）表明 RRF 效果接近甚至超过 learned reranking。

**Q: BM25 里的关键词 3× boost 是什么策略？**

> A: 在 BM25 的 token 列表中，将 `keywords` 字段中的词重复 3 次，
> 相当于提高这些词的词频（TF），让精确关键词命中的权重更高。
> 这是 Elasticsearch 的 `boost` 参数的简化实现——不改算法结构，通过数据预处理达到相同效果。

---

### 3.4 LLM 驱动的自动提取

**Q: /ingest 接口的并行提取是怎么实现的？**

> A: `asyncio.gather` 并发执行三个 LLM 调用：
> ```python
> episode, skills, events = await asyncio.gather(
>     episode_extractor.extract(payload),
>     skill_extractor.extract(payload),
>     event_extractor.extract(payload),
> )
> ```
> 三个 LLM 调用独立，无依赖关系，并行节省 ~2/3 时间。
> 使用 `parse_json_safely` 处理 LLM 输出的 markdown 包裹、缺失括号等格式问题。

**Q: 为什么用 OpenAI ChatCompletions 格式（ConversationPayload）而不是自定义格式？**

> A: 兼容性设计。
> - OpenAI 格式是事实标准，大多数 Agent 框架（LangChain、CrewAI）原生输出这个格式
> - 无需额外转换，直接接入
> - 保留了 AgentTrace → ConversationPayload 的向后兼容适配器

---

### 3.5 技能演化系统（v4）

**Q: 技能演化的触发条件是什么？**

> A: 三条独立的演化触发链：
> 1. **ScriptFreezer（PR-2）**：连续 N 次使用中写了相似脚本（AST simhash Hamming距离≤3）→ 自动升版固化脚本
> 2. **SkillEvolutionLLM（PR-3）**：累积足够 UsageRecord 且有失败/问题反馈 → LLM 分析提出优化 patch
> 3. **手动触发**：`POST /skills/{id}/evolve` 或 `POST /skills/{id}/freeze-script`

**Q: 为什么版本是 append-only 而不是原地更新？**

> A: 三个理由：
> 1. **可审计性**：每次变更都有 SkillPatch 审计记录，可追溯谁/什么时候/为什么做了改动
> 2. **可回滚**：rollback = 基于旧版本创建新版本，不需要撤销操作
> 3. **并发安全**：新版本是新文档，不存在并发写入同一文档的竞争条件
>
> 代价是存储空间，用空间换可靠性。

**Q: SkillManifest 的设计意图是什么？**

> A: 把 Skill 从"内容字符串"升级为"结构化知识对象"：
> - `when_to_use`：Agent 的选择器条件，LLM 可以用这个字段做意图匹配
> - `steps`：有序步骤，LLM 进化时可精确替换
> - `pitfalls`：累积的失败教训，对 Agent 有直接价值
> - `scripts`：被 simhash 去重固化的可执行代码
> - `changelog`：每次演化的 diff 记录
>
> 消费方（如 OpenClaw）可以将其渲染为 `SKILL.md` + `scripts/` 目录，实现"技能即代码"。

---

### 3.6 技能聚类与合并（v5，本次新增）

**Q: 聚类算法是怎么设计的？**

> A: 三步：
> 1. **一次性 pairwise cosine 计算**：向量已 L2 归一化，`matrix @ matrix.T` 得到 N×N 相似度矩阵，时间复杂度 O(N²·dim)
> 2. **Union-Find（带路径压缩）**：遍历矩阵，相似度 ≥ threshold 的两技能 union。路径压缩确保 find() 近似 O(1)
> 3. **连通分量过滤**：簇大小 ≥ min_cluster_size 才输出

**Q: 为什么用 Union-Find 而不是 K-Means？**

> A: 几个原因：
> - **不预设 K**：K-Means 需要指定簇数，但技能库的冗余程度未知
> - **传递闭包**：如果 A≈B 且 B≈C，则 A、B、C 在同一簇。K-Means 不保证这一点
> - **无需迭代**：Union-Find 是一次性扫描，不需要 EM 迭代收敛
> - **任意形状**：不像 K-Means 假设球形簇，Union-Find 支持链式相似

**Q: 为什么合并后旧技能不物理删除，而是 status=MERGED？**

> A: append-only 哲学的延伸：
> - 保留审计链：SkillPatch（patch_type=CLUSTER_MERGE）记录了合并历史
> - 双向指针：旧技能有 `merged_into_skill_id`，新技能有 `merged_from_skill_ids`，可双向追溯
> - 支持 rollback：如果合并效果不好，可以从旧技能内容重建
> - 从检索索引（FAISS + BM25）移除，确保不会被检索到

**Q: LLM 合并失败了怎么办？**

> A: 规则合并 fallback：
> - 取 usage_count 最高的技能作为代表
> - 标签、关键词取并集去重
> - Pitfalls 取并集去重
> - 这确保合并操作的鲁棒性，不因 LLM 不可用而整个失败
>
> 降级的合并内容质量较低，但完成了去重的核心目标。下次 LLM 可用时可再 evolve 优化。

---

### 3.7 MCP Server 集成

**Q: MCP Server 的作用是什么？**

> A: Model Context Protocol 是 Anthropic 定义的 Agent-Tool 通信标准。
> SkillMemOS 实现了 MCP Server，让 Agent（如 OpenClaw）可以：
> - `list_active_skills()` → 在启动时把高质量技能注入 system prompt
> - `search_skills()` → 运行时动态检索相关技能
> - `record_skill_usage()` → 使用后回调，形成反馈闭环
>
> 本质：把记忆系统从"后台存储"变成 Agent 运行时的"认知基础设施"。

---

## 四、系统设计亮点总结（面试回答模板）

| 亮点 | 技术实现 | 面试价值 |
|------|---------|---------|
| 三层记忆 | EpisodeLog + Skill + EventLog 并行提取 | 体现对 Agent 记忆系统的深度理解 |
| 三库同步 | MongoDB + FAISS + BM25 写入一致性 | 分布式系统设计意识 |
| RRF 混合检索 | Rank Fusion 解决量纲不一致 | 检索系统工程经验 |
| Append-only 演化 | SkillPatch 审计链 + 可回滚 | 数据可靠性设计 |
| Union-Find 聚类 | 传递闭包 + 路径压缩 | 算法选型能力 |
| LLM Fallback | 规则合并兜底 | 生产级容错意识 |
| MCP 集成 | 标准协议实现 | 跟进最新 Agent 生态 |

---

## 五、STAR 故事框架（用于面试自我介绍）

**Situation（背景）**：
多 Agent 系统中，每个 Agent 独立学习，经验无法共享，导致重复犯错、重复开发相同的解决方案。

**Task（任务）**：
设计一个 shared skill memory 基础设施，让 Agent 的经验能自动沉淀、共享、持续优化。

**Action（行动）**：
从 v1 的手动技能存储，逐步迭代到 v2：
- 三层记忆提取（对话 → 技能/情节/事实，asyncio 并行 LLM 调用）
- 混合检索（BM25 + FAISS + RRF，解决关键词召回和语义理解的互补）
- LLM 驱动演化（Usage反馈 → ScriptFreezer → EvolutionLLM，append-only 版本链）
- 聚类合并（Union-Find + LLM 合成，消除知识库冗余）

**Result（结果）**：
完整实现了从"技能写入"到"检索-使用-演化-合并"的完整生命周期，具备 MCP 协议集成能力，可直接接入 Agent 框架。

---

## 六、可能的追问与回答

**Q: 如果 Agent 数量增长到 1000 个，系统的瓶颈在哪？**
> A: 瓶颈在于：
> 1. `/ingest` 的 3 次并行 LLM 调用（延迟固定，但并发会消耗 token 配额）
> 2. FAISS 是单机内存索引，N>100万向量时需要换成 Milvus/Weaviate
> 3. BM25 是自研实现，需要换成 Elasticsearch
> 4. MongoDB 单机写入瓶颈约 10k/s，需要分片

**Q: 为什么不用现成的向量数据库（Pinecone/Weaviate）？**
> A: 学习目的优先——自己实现让我理解了 FAISS 的 IndexFlatIP、向量 L2 归一化、HNSW 等底层机制。
> 生产系统应该用 Weaviate 或 Milvus，支持水平扩展、持久化、混合搜索。

**Q: EventLog 三元组如何处理冲突？**
> A: 通过 `triple_key`（subject||predicate||object||agent_id）做幂等 upsert：
> - 如果 key 已存在，取 max(confidence) 更新
> - 新 event 可以通过 `supersedes` 字段覆盖旧 event（冲突检测）
> - 未来可以加冲突解决策略：LLM 评判哪条更可信

**Q: RRF 的 k 参数 60 是怎么来的？**
> A: Cormack 2009 原始论文的推荐值，对大多数检索场景实验效果最好。
> 直觉上：k 越大，排名靠后的文档贡献越均匀（分母越大，差异越小）；
> k 越小，第 1 名和第 10 名的差异越大（1/61 vs 1/70 vs 1/(1+1) vs 1/(1+10)）。

**Q: 聚类的相似度阈值 0.85 是如何选择的？**
> A: 经验值，建议先用 0.9 保守扫描，再逐步降低。
> 理论上可以用 precision/recall 曲线或人工评估一批样本来校准阈值。
> API 暴露为参数，允许调用方根据业务需求调整。

---

## 七、代码亮点速查表

| 文件 | 核心亮点 |
|------|---------|
| `src/models/skill.py` | Predicate 枚举、SkillManifest 结构化、ClusterGroup/MergeResult 新模型 |
| `src/storage/vector_store.py` | FAISS IndexFlatIP + numpy fallback + `get_all_vectors()` 批量获取 |
| `src/storage/keyword_store.py` | 自研 BM25 + jieba 中文分词 + keywords 3× boost |
| `src/services/memory_pipeline.py` | asyncio.gather 三路并行 LLM 提取 |
| `src/services/skill_service.py` | _search_rrf：RRF 融合实现 |
| `src/services/evolution/skill_clusterer.py` | pairwise cosine + Union-Find 聚类 |
| `src/services/evolution/skill_merger.py` | LLM 合成 + 规则 fallback + append-only 审计 |
| `src/services/evolution/skill_evolver.py` | 演化编排器：脚本固化 + LLM 深度进化 + 聚类合并 |
| `src/mcp/server.py` | MCP stdio server：list/search/record 三工具 |
