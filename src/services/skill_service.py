"""
Skill Service v2 —— 核心业务逻辑层（升级版）

相比 v1 的重大升级：

1. 三库写入（对标 EverOS 的四库同步）：
   - MongoDB: 元数据
   - FAISS: 向量索引
   - BM25Store: 关键词索引（新增）

2. 混合检索 + RRF 融合（对标 EverOS 的 5 种检索模式）：
   - keyword: 纯 BM25
   - vector: 纯 FAISS
   - hybrid: 两者取并集
   - rrf: Reciprocal Rank Fusion

3. LLM 驱动的 Skill 自动提取（对标 EverOS 的 Memory Extraction）：
   - 接收 AgentTrace
   - 调用 SkillExtractor 提取
   - 去重后入库
"""

from typing import Optional
from collections import defaultdict
from loguru import logger

from src.models.skill import (
    Skill, SkillCreate, SkillSearchRequest, SkillSearchResult,
    SkillFeedback, SkillStatus, RetrieveMethod, AgentTrace,
    ConversationPayload, IngestResult, EpisodeLog, EventLog,
)
from src.storage.mongo_store import MongoStore
from src.storage.vector_store import VectorStore
from src.storage.keyword_store import BM25Store
from src.services.embedding_service import EmbeddingService
from src.services.skill_extractor import SkillExtractor


class SkillService:
    def __init__(self):
        self.mongo = MongoStore()
        self.vector_store = VectorStore()
        self.keyword_store = BM25Store()
        self.embedding_service = EmbeddingService()
        self.skill_extractor = SkillExtractor()
        self._pipeline = None  # 懒加载，避免循环引用

        # 内存 fallback
        self._memory_store: dict[str, Skill] = {}

    def initialize(self):
        self.mongo.connect()
        self.vector_store.load()
        self.keyword_store.load()
        logger.info("SkillService v2 初始化完成")

    @property
    def pipeline(self):
        """懒加载 MemoryPipeline"""
        if self._pipeline is None:
            from src.services.memory_pipeline import MemoryPipeline
            self._pipeline = MemoryPipeline(self)
        return self._pipeline

    # ==================== 创建 Skill（三库写入） ====================

    def create_skill(self, skill_input: SkillCreate) -> Skill:
        """
        创建 Skill —— 同时写入三个存储

        对标 EverOS 的 MemorySyncService：
        EverOS: MongoDB + Elasticsearch + Milvus + Redis
        我们:   MongoDB + BM25Store + FAISS
        """
        skill = Skill(
            name=skill_input.name,
            description=skill_input.description,
            skill_type=skill_input.skill_type,
            content=skill_input.content,
            tags=skill_input.tags,
            keywords=skill_input.keywords,
            creator_agent_id=skill_input.creator_agent_id,
        )

        # 如果没有 keywords，尝试自动提取
        if not skill.keywords:
            try:
                text = f"{skill.name} {skill.description} {skill.content}"
                skill.keywords = self.skill_extractor.extract_keywords(text)
            except Exception:
                # LLM 不可用时用规则提取
                skill.keywords = SkillExtractor._extract_keywords_rule_based(
                    f"{skill.name} {skill.description}"
                )

        # === 写入 1: MongoDB ===
        if self.mongo.is_connected:
            self.mongo.insert_skill(skill)
        else:
            self._memory_store[skill.skill_id] = skill

        # === 写入 2: FAISS 向量索引 ===
        embed_text = self._build_embed_text(skill)
        try:
            embedding = self.embedding_service.embed(embed_text)
            self.vector_store.add(skill.skill_id, embedding)
            skill.has_embedding = True
        except Exception as e:
            logger.warning(f"Embedding 生成失败: {e}")

        # === 写入 3: BM25 关键词索引 ===
        index_text = self._build_keyword_text(skill)
        self.keyword_store.add_document(skill.skill_id, index_text, skill.keywords)

        logger.info(f"Skill 创建成功 [三库写入]: [{skill.skill_type.value}] {skill.name}")
        return skill

    # ==================== 自动提取（核心 P0 功能） ====================

    def ingest_conversation(self, payload: ConversationPayload) -> IngestResult:
        """
        v3 主入口：从对话载荷中并行提取 Episode / Skill / EventLog

        这是 OpenClaw 对话结束后应该调用的接口。
        """
        return self.pipeline.process(payload)

    def extract_skills_from_trace(self, trace: AgentTrace) -> list[Skill]:
        """
        从 Agent 执行轨迹中自动提取 Skills

        完整流程（对标 EverOS 的 memorize pipeline）：
        1. 调用 SkillExtractor 提取候选 skills
        2. 对每个候选做去重检查（语义搜索已有 skills）
        3. 去重后的 skills 存入三库
        4. 返回创建的 skills 列表
        """
        # 1. LLM 提取
        extracted_skills = self.skill_extractor.extract_from_trace(trace)

        if not extracted_skills:
            logger.info(f"Trace {trace.trace_id[:8]}... 中未提取到可复用 skill")
            return []

        created_skills = []
        for extracted in extracted_skills:
            # 2. 去重检查：搜索是否已有类似 skill
            is_duplicate = self._check_duplicate(extracted.name, extracted.description)
            if is_duplicate:
                logger.info(f"跳过重复 skill: {extracted.name}")
                continue

            # 3. 转换并存入
            skill_input = self.skill_extractor.to_skill_create(extracted, trace.agent_id)
            skill = self.create_skill(skill_input)
            skill.source_trace_id = trace.trace_id

            # 更新 source_trace_id 到 MongoDB
            if self.mongo.is_connected:
                self.mongo.update_skill(skill.skill_id, {"source_trace_id": trace.trace_id})

            created_skills.append(skill)

        logger.info(
            f"从 Trace {trace.trace_id[:8]}... 提取了 "
            f"{len(created_skills)}/{len(extracted_skills)} 个 Skills（去重后）"
        )
        return created_skills

    def _check_duplicate(self, name: str, description: str, threshold: float = 0.85) -> bool:
        """
        检查是否与已有 skill 重复（基于语义相似度）

        threshold=0.85 表示相似度超过 85% 认为是重复
        """
        try:
            embed_text = f"{name} | {description}"
            embedding = self.embedding_service.embed(embed_text)
            results = self.vector_store.search(embedding, top_k=1)
            if results and results[0][1] > threshold:
                return True
        except Exception:
            pass
        return False

    # ==================== 混合检索（核心 P0 功能） ====================

    def search_skills(self, request: SkillSearchRequest) -> list[SkillSearchResult]:
        """
        多策略检索 Skills

        对标 EverOS 的 5 种 retrieve_method：
        - keyword:  纯 BM25
        - vector:   纯 FAISS
        - hybrid:   keyword + vector 取并集
        - rrf:      Reciprocal Rank Fusion（推荐）

        RRF 是 EverOS 中性价比最高的检索模式：
        不需要额外的 reranker 模型，效果接近 hybrid + rerank
        """
        method = request.retrieve_method
        top_k = request.top_k

        if method == RetrieveMethod.KEYWORD:
            ranked_ids = self._search_keyword(request.query, top_k * 3)
        elif method == RetrieveMethod.VECTOR:
            ranked_ids = self._search_vector(request.query, top_k * 3)
        elif method == RetrieveMethod.HYBRID:
            ranked_ids = self._search_hybrid(request.query, top_k * 3)
        elif method == RetrieveMethod.RRF:
            ranked_ids = self._search_rrf(request.query, top_k * 3, k=request.rrf_k)
        else:
            ranked_ids = self._search_vector(request.query, top_k * 3)

        # 从 MongoDB 查完整数据 + 过滤
        results = []
        for skill_id, score, source in ranked_ids:
            skill = self.get_skill(skill_id)
            if skill is None or skill.status != SkillStatus.ACTIVE:
                continue
            if request.skill_type and skill.skill_type != request.skill_type:
                continue
            if request.tags and not (set(request.tags) & set(skill.tags)):
                continue
            if skill.score < request.min_score:
                continue

            results.append(SkillSearchResult(
                skill=skill,
                similarity=score,
                match_source=source,
            ))
            if len(results) >= top_k:
                break

        return results

    def _search_keyword(self, query: str, top_k: int) -> list[tuple[str, float, str]]:
        """纯关键词检索"""
        results = self.keyword_store.search(query, top_k)
        if not results:
            return []
        # 归一化分数到 0-1
        max_score = max(r[1] for r in results) if results else 1.0
        return [(sid, score / max(max_score, 1e-6), "keyword") for sid, score in results]

    def _search_vector(self, query: str, top_k: int) -> list[tuple[str, float, str]]:
        """纯向量检索"""
        try:
            embedding = self.embedding_service.embed(query)
            results = self.vector_store.search(embedding, top_k)
            return [(sid, score, "vector") for sid, score in results]
        except Exception as e:
            logger.error(f"向量检索失败: {e}")
            return []

    def _search_hybrid(self, query: str, top_k: int) -> list[tuple[str, float, str]]:
        """混合检索：取并集，按平均分排序"""
        kw_results = {sid: score for sid, score, _ in self._search_keyword(query, top_k)}
        vec_results = {sid: score for sid, score, _ in self._search_vector(query, top_k)}

        all_ids = set(kw_results.keys()) | set(vec_results.keys())
        merged = []
        for sid in all_ids:
            kw_score = kw_results.get(sid, 0.0)
            vec_score = vec_results.get(sid, 0.0)
            combined = (kw_score + vec_score) / 2
            source = "both" if sid in kw_results and sid in vec_results else (
                "keyword" if sid in kw_results else "vector"
            )
            merged.append((sid, combined, source))

        merged.sort(key=lambda x: x[1], reverse=True)
        return merged[:top_k]

    def _search_rrf(
        self, query: str, top_k: int, k: int = 60
    ) -> list[tuple[str, float, str]]:
        """
        Reciprocal Rank Fusion (RRF)

        这是 EverOS 中不依赖 reranker 的融合算法。
        核心公式：RRF_score(d) = Σ 1 / (k + rank_i(d))

        其中：
        - k 是平滑参数（通常取 60），防止高排名文档权重过大
        - rank_i(d) 是文档 d 在第 i 个检索器中的排名（从 1 开始）
        - 对所有检索器的分数求和

        为什么 RRF 比简单的分数平均好？
        - 不同检索器的分数尺度不同（BM25 可能是 5-20，余弦相似度是 0-1）
        - RRF 只看排名，不看绝对分数，天然解决了尺度不一致的问题
        - 论文表明 RRF 效果接近甚至超过很多 learned fusion 方法
        """
        # 获取两个检索器的排名
        kw_results = self._search_keyword(query, top_k)
        vec_results = self._search_vector(query, top_k)

        # 构建 rank 映射（rank 从 1 开始）
        kw_ranks = {sid: rank + 1 for rank, (sid, _, _) in enumerate(kw_results)}
        vec_ranks = {sid: rank + 1 for rank, (sid, _, _) in enumerate(vec_results)}

        # 计算 RRF 分数
        all_ids = set(kw_ranks.keys()) | set(vec_ranks.keys())
        rrf_scores = []

        for sid in all_ids:
            score = 0.0
            source_parts = []

            if sid in kw_ranks:
                score += 1.0 / (k + kw_ranks[sid])
                source_parts.append("keyword")
            if sid in vec_ranks:
                score += 1.0 / (k + vec_ranks[sid])
                source_parts.append("vector")

            source = "both" if len(source_parts) == 2 else source_parts[0]
            rrf_scores.append((sid, score, source))

        rrf_scores.sort(key=lambda x: x[1], reverse=True)
        return rrf_scores[:top_k]

    # ==================== 基础 CRUD ====================

    def get_skill(self, skill_id: str) -> Optional[Skill]:
        if self.mongo.is_connected:
            return self.mongo.get_skill(skill_id)
        return self._memory_store.get(skill_id)

    def list_skills(self, status=None, tags=None, skip=0, limit=20) -> list[Skill]:
        if self.mongo.is_connected:
            return self.mongo.list_skills(status=status, tags=tags, skip=skip, limit=limit)
        skills = list(self._memory_store.values())
        if status:
            skills = [s for s in skills if s.status == status]
        if tags:
            skills = [s for s in skills if set(tags) & set(s.tags)]
        return skills[skip:skip + limit]

    def delete_skill(self, skill_id: str) -> bool:
        self.vector_store.remove(skill_id)
        self.keyword_store.remove_document(skill_id)
        if self.mongo.is_connected:
            return self.mongo.delete_skill(skill_id)
        return self._memory_store.pop(skill_id, None) is not None

    def record_feedback(self, feedback: SkillFeedback) -> bool:
        if self.mongo.is_connected:
            return self.mongo.increment_usage(feedback.skill_id, feedback.success)
        skill = self._memory_store.get(feedback.skill_id)
        if skill:
            skill.usage_count += 1
            if feedback.success:
                skill.success_count += 1
            skill.update_score()
            return True
        return False

    def get_stats(self) -> dict:
        if self.mongo.is_connected:
            all_skills = self.mongo.list_skills(limit=10000)
        else:
            all_skills = list(self._memory_store.values())
        active = [s for s in all_skills if s.status == SkillStatus.ACTIVE]
        return {
            "total_skills": len(all_skills),
            "active_skills": len(active),
            "vector_index_size": self.vector_store.size,
            "keyword_index_size": self.keyword_store.size,
            "avg_score": sum(s.score for s in active) / len(active) if active else 0,
            "total_usage": sum(s.usage_count for s in all_skills),
        }

    # ==================== Episode / Event 查询（v3） ====================

    def list_episodes(
        self,
        conversation_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        skip: int = 0,
        limit: int = 20,
    ) -> list[EpisodeLog]:
        if self.mongo.is_connected:
            return self.mongo.list_episodes(
                conversation_id=conversation_id, agent_id=agent_id,
                skip=skip, limit=limit,
            )
        return []

    def get_episode(self, episode_id: str) -> Optional[EpisodeLog]:
        return self.mongo.get_episode(episode_id) if self.mongo.is_connected else None

    def list_events(
        self,
        conversation_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        subject: Optional[str] = None,
        predicate: Optional[str] = None,
        skip: int = 0,
        limit: int = 50,
    ) -> list[EventLog]:
        if self.mongo.is_connected:
            return self.mongo.list_events(
                conversation_id=conversation_id, agent_id=agent_id,
                subject=subject, predicate=predicate,
                skip=skip, limit=limit,
            )
        return []

    def get_event(self, event_id: str) -> Optional[EventLog]:
        return self.mongo.get_event(event_id) if self.mongo.is_connected else None

    # ==================== Evolution（v4 / PR-1） ====================

    @property
    def evolver(self):
        """懒加载 SkillEvolver，避免循环引用"""
        if getattr(self, "_evolver", None) is None:
            from src.services.evolution import SkillEvolver
            self._evolver = SkillEvolver(self)
        return self._evolver

    def record_skill_usage(self, req):
        """对外：记录一次 Skill 使用"""
        return self.evolver.record_usage(req)

    def list_skill_usage(self, skill_id=None, agent_id=None, skip=0, limit=50):
        return self.evolver.list_usage(
            skill_id=skill_id, agent_id=agent_id, skip=skip, limit=limit,
        )

    def list_skill_versions(self, skill_id: str):
        return self.evolver.list_versions(skill_id)

    def rollback_skill(self, skill_id: str, to_version: int,
                       rationale: str = "", operator: str = "human"):
        return self.evolver.rollback_skill(
            skill_id=skill_id, to_version=to_version,
            rationale=rationale, operator=operator,
        )

    def render_skill_as_markdown(self, skill_id: str):
        return self.evolver.render(skill_id)

    def freeze_skill_script(
        self,
        skill_id: str,
        filename: str,
        code: str,
        language: str = "python",
        purpose: str = "",
        operator: str = "human",
    ):
        """手动固化某个脚本到 skill 的 manifest.scripts 中（会升版）。"""
        return self.evolver.freeze_script(
            skill_id=skill_id, filename=filename, code=code,
            language=language, purpose=purpose, operator=operator,
        )

    def evolve_skill(
        self,
        skill_id: str,
        operator: str = "human",
        force: bool = False,
    ):
        """手动触发一次 LLM 深度进化，返回产生的 SkillPatch 列表。"""
        return self.evolver.evolve(
            skill_id=skill_id, operator=operator, force=force,
        )

    def list_skill_patches(
        self,
        skill_id: Optional[str] = None,
        root_skill_id: Optional[str] = None,
        patch_types: Optional[list[str]] = None,
        limit: int = 50,
    ):
        """查询 SkillPatch 账本。"""
        if not self.mongo.is_connected:
            return []
        return self.mongo.list_patches(
            from_skill_id=skill_id,
            root_skill_id=root_skill_id,
            patch_types=patch_types,
            limit=limit,
        )

    def cluster_skills(self, similarity_threshold: float = 0.85, min_cluster_size: int = 2):
        """扫描所有活跃技能，发现相似技能簇（纯分析）。"""
        return self.evolver.analyze_clusters(
            similarity_threshold=similarity_threshold,
            min_cluster_size=min_cluster_size,
        )

    def merge_skills(self, req):
        """将指定技能列表合并为规范技能，LLM 驱动合成，降级 fallback 到规则合并。"""
        return self.evolver.merge_skills(req)

    # ==================== 内部方法 ====================

    @staticmethod
    def _build_embed_text(skill: Skill) -> str:
        parts = [skill.name, skill.description]
        if skill.tags:
            parts.append(f"标签: {', '.join(skill.tags)}")
        return " | ".join(parts)

    @staticmethod
    def _build_keyword_text(skill: Skill) -> str:
        """构建用于关键词索引的文本（比 embed_text 包含更多内容）"""
        parts = [skill.name, skill.description, skill.content]
        if skill.tags:
            parts.extend(skill.tags)
        return " ".join(parts)

    def shutdown(self):
        self.vector_store.save()
        self.keyword_store.save()
        self.mongo.close()
        logger.info("SkillService 已关闭")
