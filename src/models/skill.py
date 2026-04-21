"""
数据模型 - 升级版

相比 v1 的变化：
1. 新增 AgentTrace —— Agent 执行轨迹，用于自动提取 Skill
2. 新增 RetrieveMethod —— 支持多种检索策略（keyword/vector/hybrid/rrf）
3. Skill 模型增加 keywords 字段 —— 支持关键词检索
4. 新增 ExtractedSkill —— LLM 提取结果的中间表示
"""

from datetime import datetime
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field
import uuid


# ============================================================
# 枚举定义
# ============================================================

class SkillType(str, Enum):
    PROMPT_TEMPLATE = "prompt_template"
    TOOL_STRATEGY = "tool_strategy"
    TASK_DECOMPOSE = "task_decompose"
    CODE_SNIPPET = "code_snippet"
    REASONING_CHAIN = "reasoning_chain"


class SkillStatus(str, Enum):
    DRAFT = "draft"
    ACTIVE = "active"
    DEPRECATED = "deprecated"
    MERGED = "merged"
    ARCHIVED = "archived"


class RetrieveMethod(str, Enum):
    """
    检索策略 —— 参考 EverOS 的 5 种模式，我们实现前 4 种

    学习要点：
    - keyword: 传统关键词匹配（精确匹配场景）
    - vector: 语义向量检索（理解"意思"）
    - hybrid: keyword + vector 结果取并集，再由 reranker 排序
    - rrf: Reciprocal Rank Fusion，不需要额外模型的融合算法
    """
    KEYWORD = "keyword"
    VECTOR = "vector"
    HYBRID = "hybrid"
    RRF = "rrf"


# ============================================================
# Agent Trace —— 自动提取 Skill 的输入
# ============================================================

class ToolCall(BaseModel):
    """Agent 执行过程中的单次工具调用"""
    tool_name: str
    arguments: dict = Field(default_factory=dict)
    result: Optional[str] = None


class AgentTrace(BaseModel):
    """
    Agent 执行轨迹 —— 这是 Skill 自动提取的输入

    设计思路（对标 EverOS 的 MemCell）：
    - EverOS 的输入是对话消息，输出是 Episode/Foresight/EventLog
    - 我们的输入是 Agent 执行轨迹，输出是 Skill

    一个 AgentTrace 记录了 Agent 从接收任务到完成任务的全过程：
    - task: 用户下达的任务
    - system_prompt: Agent 使用的 system prompt
    - steps: Agent 的思考/行动步骤
    - tool_calls: 调用了哪些工具
    - final_output: 最终输出
    - success: 任务是否成功
    """
    trace_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    agent_id: str
    task: str = Field(..., description="用户下达的任务描述")
    system_prompt: Optional[str] = Field(default=None, description="Agent 使用的 system prompt")
    steps: list[str] = Field(default_factory=list, description="Agent 的思考/行动步骤")
    tool_calls: list[ToolCall] = Field(default_factory=list, description="工具调用记录")
    final_output: Optional[str] = Field(default=None, description="最终输出结果")
    success: bool = Field(default=True, description="任务是否成功完成")
    duration_seconds: Optional[float] = Field(default=None, description="执行耗时")
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class ExtractedSkill(BaseModel):
    """
    LLM 从 AgentTrace 中提取出的 Skill 中间表示

    为什么需要中间表示？
    - LLM 输出的 JSON 可能不完整或格式有问题
    - 需要校验、补全、去重后才能存入正式的 Skill 表
    - 类似 EverOS 中 LLM 输出 → parse → post-process → persist 的流程
    """
    name: str
    description: str
    skill_type: str = "prompt_template"
    content: str
    tags: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list, description="关键词，用于 keyword 检索")
    confidence: float = Field(default=0.5, ge=0.0, le=1.0, description="LLM 对提取结果的置信度")


# ============================================================
# Skill 核心模型（升级版）
# ============================================================

class SkillCreate(BaseModel):
    """创建 Skill 的输入"""
    name: str = Field(..., examples=["数据分析流程模板"])
    description: str
    skill_type: SkillType = Field(default=SkillType.PROMPT_TEMPLATE)
    content: str
    tags: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list, description="关键词列表，用于 keyword 检索")
    creator_agent_id: str = Field(default="human")


class Skill(BaseModel):
    """完整 Skill 模型"""
    skill_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    description: str
    skill_type: SkillType = SkillType.PROMPT_TEMPLATE
    content: str
    tags: list[str] = Field(default_factory=list)

    # === v2 新增：关键词（支持 keyword 检索） ===
    keywords: list[str] = Field(
        default_factory=list,
        description="从 name/description/content 中提取的关键词，用于 BM25 检索"
    )

    # === 版本与状态 ===
    version: int = Field(default=1)
    status: SkillStatus = Field(default=SkillStatus.ACTIVE)
    parent_skill_id: Optional[str] = Field(default=None)
    source_trace_id: Optional[str] = Field(default=None, description="来源 AgentTrace 的 ID（向后兼容）")

    # === v3 新增：三层体系的来源追溯 ===
    source_conversation_id: Optional[str] = Field(
        default=None, description="来源 ConversationPayload 的 ID"
    )
    source_episode_id: Optional[str] = Field(
        default=None, description="关联的 EpisodeLog ID"
    )
    anti_pattern: bool = Field(
        default=False,
        description="是否是反模式/避坑技能（从失败 trace 中提取）"
    )

    # === 使用统计 ===
    creator_agent_id: str = Field(default="human")
    usage_count: int = Field(default=0)
    success_count: int = Field(default=0)
    score: float = Field(default=0.0)

    # === 时间戳 ===
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    has_embedding: bool = Field(default=False)

    # === v4 新增：结构化 Manifest（进化核心） ===
    manifest: Optional["SkillManifest"] = Field(
        default=None,
        description="结构化的 SKILL.md 内容，用于进化与渲染。None 表示遗留 skill（仅有 content）",
    )

    # === v5 新增：聚类合并溯源 ===
    merged_from_skill_ids: list[str] = Field(
        default_factory=list,
        description="该技能由哪些旧技能合并而来（仅合并产生的规范技能有值）",
    )
    merged_into_skill_id: Optional[str] = Field(
        default=None,
        description="该技能被合并进哪个规范技能的 skill_id（status=MERGED 时有值）",
    )

    def to_mongo_dict(self) -> dict:
        # 使用 mode="json" 确保嵌套的 Enum / datetime / manifest 被正确序列化
        data = self.model_dump(mode="json")
        # 保持显式 ISO 字符串（与下方 from_mongo_dict 对齐）
        data["created_at"] = self.created_at.isoformat()
        data["updated_at"] = self.updated_at.isoformat()
        return data

    @classmethod
    def from_mongo_dict(cls, data: dict) -> "Skill":
        if "_id" in data:
            del data["_id"]
        return cls(**data)

    def update_score(self):
        if self.usage_count > 0:
            self.score = self.success_count / self.usage_count


# ============================================================
# 检索相关模型
# ============================================================

class SkillSearchRequest(BaseModel):
    """搜索请求 —— 支持选择检索策略"""
    query: str
    retrieve_method: RetrieveMethod = Field(
        default=RetrieveMethod.RRF,
        description="检索策略：keyword/vector/hybrid/rrf"
    )
    skill_type: Optional[SkillType] = None
    tags: Optional[list[str]] = None
    top_k: int = Field(default=5, ge=1, le=20)
    min_score: float = Field(default=0.0, ge=0.0, le=1.0)
    rrf_k: int = Field(default=60, description="RRF 算法的 k 参数，通常取 60")


class SkillSearchResult(BaseModel):
    """搜索结果"""
    skill: Skill
    similarity: float = Field(description="综合相关度得分")
    match_source: str = Field(
        default="vector",
        description="命中来源：keyword / vector / both"
    )


class SkillFeedback(BaseModel):
    """使用反馈"""
    skill_id: str
    agent_id: str
    success: bool
    comment: Optional[str] = None


# ============================================================
# v3: 三层记忆体系 —— Conversation / Episode / Event
# ============================================================

class ConversationMessage(BaseModel):
    """
    对话消息 —— 对齐 OpenAI ChatCompletions 格式

    支持 role: system / user / assistant / tool
    支持 tool_calls（assistant 消息）和 tool_call_id（tool 消息）
    """
    role: str = Field(..., description="system / user / assistant / tool")
    content: Optional[str] = Field(default=None)
    name: Optional[str] = Field(default=None, description="消息作者名（可选）")
    tool_calls: Optional[list[dict]] = Field(
        default=None,
        description="assistant 消息中的工具调用（OpenAI 格式）"
    )
    tool_call_id: Optional[str] = Field(
        default=None,
        description="tool 消息对应的 tool_call_id"
    )


class ConversationPayload(BaseModel):
    """
    Hook / MCP 传入的对话历史载荷 —— 三层提取的统一输入

    设计目标：
    - 兼容 OpenAI ChatCompletions 格式
    - 同时携带足够的元信息（agent_id / task / success）以便提取更精准的技能
    - 允许从旧的 AgentTrace 转换而来（向后兼容）
    """
    conversation_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    agent_id: str = Field(..., description="发起对话的 Agent 标识")
    messages: list[ConversationMessage] = Field(
        default_factory=list,
        description="OpenAI ChatCompletions 格式的消息列表"
    )
    task: Optional[str] = Field(default=None, description="用户任务描述（若可识别）")
    system_prompt: Optional[str] = Field(default=None)
    success: Optional[bool] = Field(default=None, description="任务是否成功（若可判定）")
    duration_seconds: Optional[float] = Field(default=None)
    metadata: dict = Field(default_factory=dict, description="任意扩展元信息")
    timestamp: datetime = Field(default_factory=datetime.utcnow)

    @classmethod
    def from_agent_trace(cls, trace: "AgentTrace") -> "ConversationPayload":
        """
        从旧的 AgentTrace 转换为 ConversationPayload（向后兼容）

        把 task → user 消息；steps → assistant thoughts；
        tool_calls → assistant(tool_calls)+tool 成对消息；final_output → assistant 最终消息。
        """
        messages: list[ConversationMessage] = []

        if trace.system_prompt:
            messages.append(ConversationMessage(role="system", content=trace.system_prompt))

        messages.append(ConversationMessage(role="user", content=trace.task))

        if trace.steps:
            thoughts = "\n".join(f"- {s}" for s in trace.steps)
            messages.append(ConversationMessage(
                role="assistant",
                content=f"[思考步骤]\n{thoughts}"
            ))

        for idx, tc in enumerate(trace.tool_calls):
            call_id = f"call_{idx}"
            messages.append(ConversationMessage(
                role="assistant",
                content=None,
                tool_calls=[{
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": tc.tool_name,
                        "arguments": str(tc.arguments),
                    },
                }],
            ))
            if tc.result is not None:
                messages.append(ConversationMessage(
                    role="tool",
                    tool_call_id=call_id,
                    name=tc.tool_name,
                    content=str(tc.result),
                ))

        if trace.final_output:
            messages.append(ConversationMessage(role="assistant", content=trace.final_output))

        return cls(
            conversation_id=trace.trace_id,
            agent_id=trace.agent_id,
            messages=messages,
            task=trace.task,
            system_prompt=trace.system_prompt,
            success=trace.success,
            duration_seconds=trace.duration_seconds,
            timestamp=trace.timestamp,
        )


# ============================================================
# EpisodeLog —— 叙事记忆（"发生了什么"）
# ============================================================

class EpisodeLog(BaseModel):
    """
    叙事摘要 —— 保留对话的完整脉络（段落级）

    对标 EverOS 的 Episode：关注"发生过什么、结果如何"，
    是 Skill 的上游素材、也是检索时给 Agent 的上下文背景。
    """
    episode_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    conversation_id: str
    agent_id: str
    title: str = Field(..., description="一句话标题（20字以内）")
    summary: str = Field(..., description="段落级叙事摘要")
    key_actions: list[str] = Field(default_factory=list, description="关键动作序列")
    outcome: str = Field(default="", description="最终结果描述")
    participants: list[str] = Field(
        default_factory=list,
        description="参与方：user / agent / 具体工具名"
    )
    tags: list[str] = Field(default_factory=list)
    message_range: Optional[tuple[int, int]] = Field(
        default=None,
        description="对应原对话 messages 的 [start, end) 下标区间"
    )
    timestamp: datetime = Field(default_factory=datetime.utcnow)

    def to_mongo_dict(self) -> dict:
        data = self.model_dump()
        data["timestamp"] = self.timestamp.isoformat()
        if self.message_range is not None:
            # tuple → list（Mongo 不支持 tuple）
            data["message_range"] = list(self.message_range)
        return data

    @classmethod
    def from_mongo_dict(cls, data: dict) -> "EpisodeLog":
        if "_id" in data:
            del data["_id"]
        if isinstance(data.get("message_range"), list) and len(data["message_range"]) == 2:
            data["message_range"] = tuple(data["message_range"])
        return cls(**data)


class EpisodeLogCreate(BaseModel):
    """LLM 提取出的 Episode 中间表示"""
    title: str
    summary: str
    key_actions: list[str] = Field(default_factory=list)
    outcome: str = ""
    participants: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


# ============================================================
# EventLog —— 语义记忆（"什么是真的"，三元组）
# ============================================================

class Predicate(str, Enum):
    """
    三元组谓词枚举 —— 受控词表保证一致性

    设计原则：
    - 覆盖最常见的事实类型
    - LLM 提取时优先从中选择，找不到合适的才用 "other"
    """
    PREFERS = "prefers"         # user prefers Python3.11
    USES = "uses"               # repo_X uses pnpm
    REQUIRES = "requires"       # project requires Node>=18
    AVOIDS = "avoids"           # user avoids tabs
    KNOWS = "knows"             # agent knows REST API
    OWNS = "owns"               # user owns repo_X
    LOCATED_IN = "located_in"   # config_file located_in src/config
    DEPENDS_ON = "depends_on"   # module_A depends_on module_B
    HAS_ROLE = "has_role"       # user has_role admin
    EQUALS = "equals"           # project_id equals "abc123"
    CONTAINS = "contains"       # file contains function_X
    PRODUCES = "produces"       # script produces json
    FAILS_ON = "fails_on"       # tool fails_on large_input
    SUCCEEDS_ON = "succeeds_on" # strategy succeeds_on small_input
    OTHER = "other"             # 兜底


class EventLog(BaseModel):
    """
    原子事实三元组 —— (subject, predicate, object)

    对标 EverOS 的 EventLog：最细粒度的事实断言，
    用途：长期偏好、冲突检测、技能校验
    """
    event_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    conversation_id: str
    agent_id: str

    # 三元组核心
    subject: str = Field(..., description="主语：user/repo_X/tool_Y/...")
    predicate: Predicate = Field(..., description="谓词（受控词表）")
    predicate_raw: Optional[str] = Field(
        default=None,
        description="LLM 原始谓词（当枚举映射到 OTHER 时保留原文）"
    )
    object: str = Field(..., description="宾语")

    # 附加信息
    polarity: bool = Field(default=True, description="True=正向事实 / False=否定事实")
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    source_quote: Optional[str] = Field(
        default=None, description="原文引用片段（可审计）"
    )
    tags: list[str] = Field(default_factory=list)

    # 冲突/演化
    superseded_by: Optional[str] = Field(
        default=None, description="被哪个新 event 覆盖（冲突检测用）"
    )
    supersedes: Optional[str] = Field(
        default=None, description="覆盖了哪个旧 event"
    )

    timestamp: datetime = Field(default_factory=datetime.utcnow)

    @property
    def triple_key(self) -> str:
        """唯一键：subject|predicate|object|agent_id（用于幂等）"""
        pred = self.predicate.value if isinstance(self.predicate, Predicate) else str(self.predicate)
        return f"{self.subject}||{pred}||{self.object}||{self.agent_id}"

    def to_mongo_dict(self) -> dict:
        data = self.model_dump()
        data["timestamp"] = self.timestamp.isoformat()
        # Enum → value
        if isinstance(self.predicate, Predicate):
            data["predicate"] = self.predicate.value
        data["triple_key"] = self.triple_key
        return data

    @classmethod
    def from_mongo_dict(cls, data: dict) -> "EventLog":
        if "_id" in data:
            del data["_id"]
        data.pop("triple_key", None)
        return cls(**data)


class EventLogCreate(BaseModel):
    """LLM 提取出的 EventLog 中间表示"""
    subject: str
    predicate: str = Field(..., description="LLM 原始谓词，后续映射到 Predicate 枚举")
    object: str
    polarity: bool = True
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    source_quote: Optional[str] = None
    tags: list[str] = Field(default_factory=list)


# ============================================================
# IngestResult —— /ingest 接口统一返回
# ============================================================

class IngestResult(BaseModel):
    """三层提取后的统一返回结果"""
    conversation_id: str
    agent_id: str
    episodes: list[EpisodeLog] = Field(default_factory=list)
    skills: list[Skill] = Field(default_factory=list)
    events: list[EventLog] = Field(default_factory=list)
    stats: dict = Field(
        default_factory=dict,
        description="提取统计：{episodes:N, skills:N, events:N, duplicates_skipped:N}"
    )


# ============================================================
# v4: Skill 自动进化（纯 DB 形态）
# ============================================================

class PatchType(str, Enum):
    """Skill 进化补丁类型"""
    OPTIMIZE_STEPS = "optimize_steps"         # 步骤优化
    APPEND_PITFALL = "append_pitfall"         # 累积 pitfall
    APPEND_VERIFICATION = "append_verification"  # 完善验证
    FREEZE_SCRIPT = "freeze_script"           # 脚本固化
    EDIT_METADATA = "edit_metadata"           # 元信息修订（name/description/when_to_use 等）
    ROLLBACK = "rollback"                     # 回滚
    CLUSTER_MERGE = "cluster_merge"           # 聚类合并（v5 新增）


class UsageOutcome(str, Enum):
    """使用结果"""
    SUCCESS = "success"
    FAILURE = "failure"
    PARTIAL = "partial"


class Pitfall(BaseModel):
    """一条 Pitfall 条目（可追加、可去重）"""
    text: str = Field(..., description="Pitfall 描述")
    added_at_version: int = Field(default=1)
    first_seen_usage: Optional[str] = Field(
        default=None, description="首次触发的 usage_record_id"
    )
    hit_count: int = Field(default=1, description="被多少次 usage 触发")
    tags: list[str] = Field(default_factory=list)


class VerificationCheck(BaseModel):
    """一条 Verification 检查项"""
    text: str = Field(..., description="检查描述")
    added_at_version: int = Field(default=1)
    check_type: str = Field(
        default="manual",
        description="manual / command / regex / script",
    )
    expected: Optional[str] = Field(default=None, description="期望结果")


class FrozenScript(BaseModel):
    """被固化的脚本（直接存 DB，不落文件系统）"""
    filename: str = Field(..., description="逻辑文件名，如 load_csv.py")
    language: str = Field(default="python", description="python / bash / js / ...")
    purpose: str = Field(default="", description="用途说明")
    code: str = Field(..., description="脚本源码（直接入库）")
    signature_hash: str = Field(..., description="AST 归一化后的 simhash，用于相似判定")
    usage_count: int = Field(default=1)
    added_at_version: int = Field(default=1)
    first_seen_usage: Optional[str] = Field(default=None)


class ChangelogEntry(BaseModel):
    """版本变更记录"""
    from_version: int
    to_version: int
    patch_types: list[PatchType] = Field(default_factory=list)
    changes: list[str] = Field(
        default_factory=list, description="人类可读的改动清单"
    )
    evolved_from_usage_ids: list[str] = Field(
        default_factory=list, description="驱动本次进化的 usage_record_id 列表"
    )
    triggered_by: str = Field(
        default="auto", description="auto / manual / rollback"
    )
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class SkillManifest(BaseModel):
    """
    结构化的 SKILL.md 内容 —— 进化的核心对象

    说明：
    - 这是 Skill 的"结构化身"，用于进化、渲染为 Markdown、向消费方（如 OpenClaw）传输。
    - 完全以字段形式存 DB，不落盘。
    - OpenClaw 等消费方自行决定如何渲染为本地文件做热加载。
    """
    # 基础段落
    when_to_use: str = Field(default="", description="何时使用本 skill（选择器）")
    steps: list[str] = Field(default_factory=list, description="执行步骤（有序）")
    pitfalls: list[Pitfall] = Field(default_factory=list, description="坑位清单")
    verification: list[VerificationCheck] = Field(
        default_factory=list, description="验证检查清单"
    )
    scripts: list[FrozenScript] = Field(
        default_factory=list, description="被固化的脚本"
    )
    examples: list[str] = Field(default_factory=list, description="使用示例")
    references: list[str] = Field(default_factory=list, description="外部引用")

    # 进化审计（随 manifest 一起版本化）
    changelog: list[ChangelogEntry] = Field(
        default_factory=list, description="本 skill 的版本变更链（只存到当前版本）"
    )


# 解决 Skill 对 SkillManifest 的前向引用
Skill.model_rebuild()


# ============================================================
# UsageRecord —— 每次调用 Skill 的证据
# ============================================================

class UsageRecord(BaseModel):
    """
    单次 Skill 使用记录（在线证据）

    - record_skill_usage 接口会写入一条本记录；
    - 深度进化（offline）会把属于同一 skill_id 的多条 UsageRecord 作为证据。
    """
    usage_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    skill_id: str = Field(..., description="被使用的 skill_id（记录时的版本）")
    skill_version: int = Field(..., description="使用时的 skill 版本号")
    agent_id: str

    # 调用上下文
    conversation_id: Optional[str] = Field(default=None)
    task: Optional[str] = Field(default=None)

    # 执行结果
    outcome: UsageOutcome = Field(default=UsageOutcome.SUCCESS)
    success: bool = Field(default=True, description="等价于 outcome==SUCCESS 的便利字段")
    duration_seconds: Optional[float] = Field(default=None)

    # 进化证据
    observed_issues: list[str] = Field(
        default_factory=list, description="观察到的新问题/新坑（将喂给 append_pitfall）"
    )
    suggested_steps: list[str] = Field(
        default_factory=list, description="Agent 认为更优的步骤顺序/补充步骤"
    )
    suggested_verifications: list[str] = Field(
        default_factory=list, description="Agent 认为应补充的验证方法"
    )
    scripts_written: list[dict] = Field(
        default_factory=list,
        description="本次执行中写过的脚本 [{filename, language, purpose, code}]，用于脚本固化判定",
    )
    comment: Optional[str] = Field(default=None)

    timestamp: datetime = Field(default_factory=datetime.utcnow)

    def to_mongo_dict(self) -> dict:
        data = self.model_dump()
        data["timestamp"] = self.timestamp.isoformat()
        if isinstance(self.outcome, UsageOutcome):
            data["outcome"] = self.outcome.value
        return data

    @classmethod
    def from_mongo_dict(cls, data: dict) -> "UsageRecord":
        if "_id" in data:
            del data["_id"]
        return cls(**data)


class UsageRecordCreate(BaseModel):
    """record_skill_usage 接口的输入"""
    skill_id: str
    agent_id: str
    outcome: UsageOutcome = UsageOutcome.SUCCESS
    conversation_id: Optional[str] = None
    task: Optional[str] = None
    duration_seconds: Optional[float] = None
    observed_issues: list[str] = Field(default_factory=list)
    suggested_steps: list[str] = Field(default_factory=list)
    suggested_verifications: list[str] = Field(default_factory=list)
    scripts_written: list[dict] = Field(default_factory=list)
    comment: Optional[str] = None


# ============================================================
# SkillPatch —— 一次进化的"账本"
# ============================================================

class SkillPatch(BaseModel):
    """
    一次 Skill 进化的完整记录（append-only）

    - 每次 evolve 或 freeze_script 都会生成一条 SkillPatch；
    - 应用后会产生新的 Skill 版本（旧版本置 DEPRECATED，新版本 ACTIVE）。
    """
    patch_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    from_skill_id: str = Field(..., description="作用的源 skill_id（旧版本）")
    from_version: int
    to_skill_id: Optional[str] = Field(
        default=None, description="应用后产生的新 skill_id"
    )
    to_version: Optional[int] = Field(default=None)

    patch_type: PatchType
    diff: dict = Field(
        default_factory=dict,
        description="该补丁的结构化 diff（如 {'append_pitfalls': [...]}, {'replace_steps': [...]}）",
    )
    rationale: str = Field(default="", description="为什么要打这个补丁")
    evolved_from_usage_ids: list[str] = Field(default_factory=list)

    triggered_by: str = Field(default="auto", description="auto / manual / rollback")
    status: str = Field(
        default="applied",
        description="applied / proposed / rejected / failed",
    )
    usage_count_at_apply: int = Field(
        default=0,
        description="应用该 patch 时该 skill 版本链已积累的 usage 总数（用于冷却窗口判定）",
    )
    timestamp: datetime = Field(default_factory=datetime.utcnow)

    def to_mongo_dict(self) -> dict:
        data = self.model_dump()
        data["timestamp"] = self.timestamp.isoformat()
        if isinstance(self.patch_type, PatchType):
            data["patch_type"] = self.patch_type.value
        return data

    @classmethod
    def from_mongo_dict(cls, data: dict) -> "SkillPatch":
        if "_id" in data:
            del data["_id"]
        return cls(**data)


# ============================================================
# 渲染 & 版本列表 响应模型
# ============================================================

class RenderedSkill(BaseModel):
    """render_skill_as_markdown 返回值"""
    skill_id: str
    name: str
    version: int
    markdown: str = Field(..., description="渲染后的 SKILL.md 文本")
    scripts: dict[str, str] = Field(
        default_factory=dict,
        description="文件名 → 脚本源码（用于 OpenClaw 写入本地 scripts/ 目录）",
    )


class SkillVersionInfo(BaseModel):
    """skill 版本链的单条信息"""
    skill_id: str
    name: str
    version: int
    status: SkillStatus
    parent_skill_id: Optional[str] = None
    created_at: datetime
    changelog_summary: list[str] = Field(
        default_factory=list, description="当前版本的 changelog 摘要"
    )


# ============================================================
# v5: 聚类合并体系
# ============================================================

class ClusterGroup(BaseModel):
    """
    一组相似技能构成的簇

    由 SkillClusterer 发现，可由 SkillMerger 执行合并。
    """
    cluster_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    skill_ids: list[str] = Field(..., description="簇内所有技能的 skill_id")
    representative_skill_id: str = Field(..., description="代表技能（usage_count 最高）")
    skill_names: list[str] = Field(default_factory=list, description="簇内技能名称（可读）")
    avg_similarity: float = Field(..., description="簇内平均余弦相似度")
    suggested_merge: bool = Field(default=True, description="是否建议合并")


class ClusterAnalysisResult(BaseModel):
    """聚类分析结果（纯分析，不修改数据）"""
    total_active_skills: int
    clusters_found: int
    clusters: list[ClusterGroup]
    isolated_skills: int = Field(..., description="未归入任何簇的孤立技能数")
    similarity_threshold: float


class MergeRequest(BaseModel):
    """触发合并操作的请求"""
    skill_ids: list[str] = Field(..., min_length=2, description="要合并的技能 ID 列表（至少 2 个）")
    operator: str = Field(default="human", description="操作者标识")
    rationale: str = Field(default="", description="合并理由（写入审计日志）")


class MergeResult(BaseModel):
    """合并操作的返回结果"""
    canonical_skill: Skill = Field(..., description="合并后生成的规范技能")
    merged_skill_ids: list[str] = Field(..., description="被合并（置 MERGED）的旧技能 ID")
    patches: list[SkillPatch] = Field(default_factory=list, description="审计 SkillPatch 列表")
    rationale: str = Field(default="", description="合并理由（来自 LLM 或 operator）")