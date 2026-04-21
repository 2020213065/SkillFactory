"""API 路由层 v3 —— 新增 /ingest /episodes /events"""

from typing import Optional
from fastapi import APIRouter, HTTPException, Query

from src.models.skill import (
    Skill, SkillCreate, SkillSearchRequest, SkillSearchResult,
    SkillFeedback, SkillStatus, SkillType, AgentTrace, RetrieveMethod,
    ConversationPayload, IngestResult, EpisodeLog, EventLog,
    UsageRecord, UsageRecordCreate, SkillVersionInfo, RenderedSkill,
    SkillPatch, ClusterAnalysisResult, MergeRequest, MergeResult,
)
from src.services.skill_service import SkillService

router = APIRouter(prefix="/api/v1", tags=["skills"])
_service: Optional[SkillService] = None


def get_service() -> SkillService:
    if _service is None:
        raise HTTPException(status_code=503, detail="服务未初始化")
    return _service


def set_service(service: SkillService):
    global _service
    _service = service


# ==================== CRUD ====================

@router.post("/skills", response_model=Skill, status_code=201)
def create_skill(skill_input: SkillCreate):
    """手动创建 Skill"""
    service = get_service()
    return service.create_skill(skill_input)


@router.get("/skills", response_model=list[Skill])
def list_skills(
    status: Optional[SkillStatus] = None,
    tags: Optional[str] = Query(default=None, description="逗号分隔"),
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
):
    service = get_service()
    tag_list = tags.split(",") if tags else None
    return service.list_skills(status=status, tags=tag_list, skip=skip, limit=limit)


@router.get("/skills/{skill_id}", response_model=Skill)
def get_skill(skill_id: str):
    service = get_service()
    skill = service.get_skill(skill_id)
    if not skill:
        raise HTTPException(404, f"Skill {skill_id} 不存在")
    return skill


@router.delete("/skills/{skill_id}")
def delete_skill(skill_id: str):
    service = get_service()
    if not service.delete_skill(skill_id):
        raise HTTPException(404, f"Skill {skill_id} 不存在")
    return {"message": f"Skill {skill_id} 已删除"}


# ==================== 自动提取（P0 新增） ====================

@router.post("/ingest", response_model=IngestResult)
def ingest_conversation(payload: ConversationPayload):
    """
    v3 主入口：从对话历史中提取三层记忆（Episode / Skill / EventLog）

    对标 EverOS 的 POST /api/v1/memories（memorize pipeline）

    发送一个 ConversationPayload（OpenAI ChatCompletions 格式），系统会并行：
    1. 抽取 EpisodeLog（段落级叙事摘要）
    2. 抽取可复用 Skills（去重后入库）
    3. 抽取 EventLog（原子事实三元组，幂等 upsert）

    返回 IngestResult，包含三层产物及统计信息。
    """
    service = get_service()
    try:
        return service.ingest_conversation(payload)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, f"ingest 失败: {str(e)}")


@router.post("/extract", response_model=list[Skill])
def extract_skills(trace: AgentTrace):
    """
    【向后兼容】从 AgentTrace 中提取 Skills

    推荐使用新的 /ingest 接口（支持三层提取）。
    本接口内部会将 AgentTrace 转换为 ConversationPayload。
    """
    service = get_service()
    try:
        skills = service.extract_skills_from_trace(trace)
        return skills
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, f"提取失败: {str(e)}")


# ==================== 多策略检索（P0 新增） ====================

@router.post("/skills/search", response_model=list[SkillSearchResult])
def search_skills(request: SkillSearchRequest):
    """
    多策略搜索 Skills

    支持 4 种检索策略（通过 retrieve_method 选择）：
    - keyword: 纯关键词匹配（BM25）
    - vector: 纯语义向量检索（FAISS）
    - hybrid: 两者取并集
    - rrf: Reciprocal Rank Fusion（推荐，默认）
    """
    service = get_service()
    return service.search_skills(request)


# ==================== Episode / Event 查询（v3） ====================

@router.get("/episodes", response_model=list[EpisodeLog])
def list_episodes(
    conversation_id: Optional[str] = None,
    agent_id: Optional[str] = None,
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
):
    return get_service().list_episodes(
        conversation_id=conversation_id, agent_id=agent_id,
        skip=skip, limit=limit,
    )

@router.get("/episodes/{episode_id}", response_model=EpisodeLog)
def get_episode(episode_id: str):
    ep = get_service().get_episode(episode_id)
    if ep is None:
        raise HTTPException(404, f"Episode {episode_id} 不存在")
    return ep

@router.get("/events", response_model=list[EventLog])
def list_events(
    conversation_id: Optional[str] = None,
    agent_id: Optional[str] = None,
    subject: Optional[str] = None,
    predicate: Optional[str] = None,
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
):
    return get_service().list_events(
        conversation_id=conversation_id, agent_id=agent_id,
        subject=subject, predicate=predicate,
        skip=skip, limit=limit,
    )

@router.get("/events/{event_id}", response_model=EventLog)
def get_event(event_id: str):
    ev = get_service().get_event(event_id)
    if ev is None:
        raise HTTPException(404, f"Event {event_id} 不存在")
    return ev


# ==================== 反馈 ====================

@router.post("/skills/feedback")
def record_feedback(feedback: SkillFeedback):
    service = get_service()
    if not service.record_feedback(feedback):
        raise HTTPException(404, "反馈记录失败")
    return {"message": "反馈已记录"}


# ==================== Skill 进化（v4 / PR-1） ====================

from pydantic import BaseModel as _BM

class RollbackBody(_BM):
    to_version: int
    rationale: str = ""
    operator: str = "human"


class FreezeScriptBody(_BM):
    filename: str
    code: str
    language: str = "python"
    purpose: str = ""
    operator: str = "human"


class EvolveBody(_BM):
    operator: str = "human"
    force: bool = False


@router.post("/skills/usage", response_model=UsageRecord, status_code=201)
def record_skill_usage(req: UsageRecordCreate):
    """
    记录一次 Skill 使用（Agent 在复用 skill 后回调）。
    同时会更新 skill 的 usage_count / score。
    """
    service = get_service()
    try:
        return service.record_skill_usage(req)
    except ValueError as e:
        raise HTTPException(404, str(e))


@router.get("/skills/{skill_id}/usage", response_model=list[UsageRecord])
def list_skill_usage(
    skill_id: str,
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
):
    return get_service().list_skill_usage(skill_id=skill_id, skip=skip, limit=limit)


@router.get("/skills/{skill_id}/versions", response_model=list[SkillVersionInfo])
def list_skill_versions(skill_id: str):
    """列出 skill 所在版本链上的所有版本。"""
    versions = get_service().list_skill_versions(skill_id)
    if not versions:
        raise HTTPException(404, f"Skill {skill_id} 不存在或无版本链")
    return versions


@router.post("/skills/{skill_id}/rollback", response_model=Skill)
def rollback_skill(skill_id: str, body: RollbackBody):
    """把 skill 回滚到指定版本（会生成一个新的 ACTIVE 版本）。"""
    service = get_service()
    try:
        return service.rollback_skill(
            skill_id=skill_id,
            to_version=body.to_version,
            rationale=body.rationale,
            operator=body.operator,
        )
    except ValueError as e:
        raise HTTPException(404, str(e))
    except ConnectionError as e:
        raise HTTPException(503, str(e))


@router.get("/skills/{skill_id}/render", response_model=RenderedSkill)
def render_skill_markdown(skill_id: str):
    """
    把 skill 渲染为 SKILL.md + scripts 字典（供 OpenClaw 等消费方落盘）。
    """
    rendered = get_service().render_skill_as_markdown(skill_id)
    if rendered is None:
        raise HTTPException(404, f"Skill {skill_id} 不存在")
    return rendered


@router.post("/skills/{skill_id}/freeze-script", response_model=Skill)
def freeze_skill_script(skill_id: str, body: FreezeScriptBody):
    """
    人工固化某个脚本到 skill（会升版：旧 ACTIVE→DEPRECATED，新 ACTIVE 含此脚本）。
    连续相似脚本的"自动固化"无需调用本接口，由 record_skill_usage 自动触发。
    """
    service = get_service()
    try:
        return service.freeze_skill_script(
            skill_id=skill_id, filename=body.filename, code=body.code,
            language=body.language, purpose=body.purpose, operator=body.operator,
        )
    except ValueError as e:
        raise HTTPException(404, str(e))
    except ConnectionError as e:
        raise HTTPException(503, str(e))


@router.post("/skills/{skill_id}/evolve", response_model=list[SkillPatch])
def evolve_skill(skill_id: str, body: EvolveBody):
    """
    手动触发一次 LLM 深度进化。

    返回：此次应用（或 proposed）的 SkillPatch 列表。
    - 返回空数组：未达到触发条件 / LLM 未提出有效 patch。
    - force=true：忽略冷却窗口与最小 usage 数（仍需至少 1 条 usage）。
    """
    service = get_service()
    return service.evolve_skill(skill_id=skill_id, operator=body.operator, force=body.force)


@router.get("/skills/{skill_id}/patches", response_model=list[SkillPatch])
def list_skill_patches(
    skill_id: str,
    include_chain: bool = Query(False, description="true=返回该版本链上所有版本的 patches"),
    patch_type: Optional[str] = Query(None, description="筛选 patch_type，如 OPTIMIZE_STEPS"),
    limit: int = Query(50, ge=1, le=200),
):
    """
    查询 skill 的进化账本（SkillPatch）。
    """
    service = get_service()
    types = [patch_type] if patch_type else None
    if include_chain:
        return service.list_skill_patches(
            root_skill_id=skill_id, patch_types=types, limit=limit,
        )
    return service.list_skill_patches(
        skill_id=skill_id, patch_types=types, limit=limit,
    )


# ==================== 聚类合并（v5） ====================

@router.get("/skills/clusters", response_model=ClusterAnalysisResult)
def analyze_skill_clusters(
    similarity_threshold: float = Query(
        default=0.85, ge=0.5, le=1.0,
        description="余弦相似度阈值，超过此值视为相似（默认 0.85）",
    ),
    min_cluster_size: int = Query(
        default=2, ge=2, le=20,
        description="最小簇大小（默认 2）",
    ),
):
    """
    扫描所有活跃技能，发现相似技能簇。

    纯分析接口，不修改任何数据。返回 ClusterAnalysisResult，
    包含发现的簇列表及统计信息。可将结果中的 skill_ids 传给 /skills/merge 触发合并。

    面试要点：
    - similarity_threshold 越低，合并越激进；建议先用 0.9 保守扫描，再逐步降低
    - isolated_skills 是未归入任何簇的孤立技能数，反映知识库的多样性
    """
    service = get_service()
    return service.cluster_skills(
        similarity_threshold=similarity_threshold,
        min_cluster_size=min_cluster_size,
    )


@router.post("/skills/merge", response_model=MergeResult, status_code=201)
def merge_skills(req: MergeRequest):
    """
    将指定技能列表合并为一个规范技能（LLM 驱动合成）。

    流程：
    1. LLM 将 N 个技能的内容、步骤、Pitfalls、Verification 合成最优规范技能
    2. 新规范技能写入三库（MongoDB + FAISS + BM25）
    3. 旧技能标记为 status=MERGED，从检索索引移除
    4. 写入 SkillPatch 审计记录（patch_type=CLUSTER_MERGE）

    降级：LLM 不可用时自动降级到规则合并（取代表技能 + 标签/关键词取并集）。
    """
    service = get_service()
    try:
        return service.merge_skills(req)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, f"合并失败: {str(e)}")


# ==================== 系统信息 ====================

@router.get("/stats")
def get_stats():
    return get_service().get_stats()


@router.get("/health")
def health_check():
    service = get_service()
    return {
        "status": "healthy",
        "version": "0.2.0",
        "mongo_connected": service.mongo.is_connected,
        "vector_index_size": service.vector_store.size,
        "keyword_index_size": service.keyword_store.size,
    }
