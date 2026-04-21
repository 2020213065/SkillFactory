"""
SkillClusterer —— 基于向量相似度的技能聚类器

算法设计（v5 新增）：
1. 获取所有 ACTIVE 技能的归一化向量（来自 FAISS）
2. numpy 矩阵乘法一次性计算 N×N pairwise cosine 相似度矩阵
   （向量已 L2 归一化，故 matrix @ matrix.T = cosine sim matrix）
3. 阈值过滤 → 邻接矩阵
4. Union-Find（路径压缩）求连通分量 → 簇
5. 过滤掉孤立节点（簇大小 < min_cluster_size）

时间复杂度: O(N² × dim) 矩阵乘 + O(N²) 联合-查找
空间复杂度: O(N²) 相似度矩阵（N 通常 < 2000，可接受）

面试要点：
- 为什么用 Union-Find 而不是 K-Means？
  → skills 没有"中心向量"，Union-Find 用传递闭包（如 A≈B≈C → 同簇），
    不预设 K，天然支持任意形状簇。
- 为什么用 cosine 而不是 L2 距离？
  → 向量长度对语义无意义，cosine 只看方向，更适合 NLP embeddings。
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

import numpy as np
from loguru import logger

from src.models.skill import SkillStatus, ClusterGroup, ClusterAnalysisResult

if TYPE_CHECKING:
    from src.services.skill_service import SkillService


class SkillClusterer:
    """技能相似度聚类分析器（纯分析，不修改任何数据）"""

    def __init__(self, skill_service: "SkillService"):
        self.skill_service = skill_service

    def analyze(
        self,
        similarity_threshold: float = 0.85,
        min_cluster_size: int = 2,
    ) -> ClusterAnalysisResult:
        """
        扫描所有 ACTIVE 技能，找出相似技能簇。

        Args:
            similarity_threshold: 余弦相似度阈值，超过此值认为两技能"相似"（默认 0.85）
            min_cluster_size: 最小簇大小，小于此值的连通分量视为孤立技能（默认 2）

        Returns:
            ClusterAnalysisResult，包含所有发现的簇及统计信息
        """
        # 1. 拉取所有 ACTIVE 技能
        active_skills = self.skill_service.list_skills(
            status=SkillStatus.ACTIVE, limit=2000
        )
        if len(active_skills) < 2:
            return ClusterAnalysisResult(
                total_active_skills=len(active_skills),
                clusters_found=0,
                clusters=[],
                isolated_skills=len(active_skills),
                similarity_threshold=similarity_threshold,
            )

        # 2. 获取向量（仅取有 embedding 的技能）
        all_vecs = self.skill_service.vector_store.get_all_vectors()
        vec_map: dict[str, np.ndarray] = {sid: vec for sid, vec in all_vecs}

        active_with_vec = [
            (s, vec_map[s.skill_id])
            for s in active_skills
            if s.skill_id in vec_map
        ]
        if len(active_with_vec) < 2:
            return ClusterAnalysisResult(
                total_active_skills=len(active_skills),
                clusters_found=0,
                clusters=[],
                isolated_skills=len(active_skills),
                similarity_threshold=similarity_threshold,
            )

        skills_list = [t[0] for t in active_with_vec]
        vectors = np.stack([t[1] for t in active_with_vec], dtype=np.float32)  # (N, dim)

        # 3. Pairwise cosine similarity：向量已 L2 归一化，dot product = cosine
        sim_matrix: np.ndarray = vectors @ vectors.T  # (N, N)

        # 4. Union-Find（带路径压缩）
        n = len(skills_list)
        parent = list(range(n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]   # 路径压缩（两步跳）
                x = parent[x]
            return x

        def union(x: int, y: int) -> None:
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[rx] = ry

        for i in range(n):
            for j in range(i + 1, n):
                if float(sim_matrix[i, j]) >= similarity_threshold:
                    union(i, j)

        # 5. 汇总连通分量
        component: dict[int, list[int]] = {}
        for i in range(n):
            root = find(i)
            component.setdefault(root, []).append(i)

        # 6. 构建 ClusterGroup（过滤孤立节点）
        clusters: list[ClusterGroup] = []
        for root_idx, member_idxs in component.items():
            if len(member_idxs) < min_cluster_size:
                continue

            member_skills = [skills_list[i] for i in member_idxs]
            representative = max(member_skills, key=lambda s: s.usage_count)

            # 组内平均相似度（排除自身）
            sims = [
                float(sim_matrix[i, j])
                for a, i in enumerate(member_idxs)
                for j in member_idxs[a + 1:]
            ]
            avg_sim = float(np.mean(sims)) if sims else float(similarity_threshold)

            clusters.append(ClusterGroup(
                cluster_id=str(uuid.uuid4()),
                skill_ids=[s.skill_id for s in member_skills],
                representative_skill_id=representative.skill_id,
                skill_names=[s.name for s in member_skills],
                avg_similarity=round(avg_sim, 4),
                suggested_merge=True,
            ))

        clustered_ids = {sid for g in clusters for sid in g.skill_ids}
        isolated = sum(1 for s in active_skills if s.skill_id not in clustered_ids)

        logger.info(
            f"[Clusterer] 分析完成: {len(active_skills)} 个活跃技能 | "
            f"阈值={similarity_threshold} | "
            f"发现 {len(clusters)} 个簇 | {isolated} 个孤立技能"
        )

        return ClusterAnalysisResult(
            total_active_skills=len(active_skills),
            clusters_found=len(clusters),
            clusters=clusters,
            isolated_skills=isolated,
            similarity_threshold=similarity_threshold,
        )
