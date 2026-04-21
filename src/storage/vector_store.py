"""FAISS 向量存储层"""

import os
import json
import numpy as np
from typing import Optional
from loguru import logger
from src.config import settings

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    logger.warning("faiss 未安装，使用 numpy fallback")


class VectorStore:
    def __init__(self, dimension: Optional[int] = None):
        self.dimension = dimension or settings.active_embedding_dim
        self.index = None
        self.id_to_position: dict[str, int] = {}
        self.position_to_id: dict[int, str] = {}
        self.next_position: int = 0
        self._np_vectors: list[np.ndarray] = []
        self._init_index()

    def _init_index(self):
        if FAISS_AVAILABLE:
            self.index = faiss.IndexFlatIP(self.dimension)
        logger.info(f"向量索引已创建，维度={self.dimension}, FAISS={FAISS_AVAILABLE}")

    def add(self, skill_id: str, embedding: list[float]) -> bool:
        if skill_id in self.id_to_position:
            self.remove(skill_id)

        vector = np.array([embedding], dtype=np.float32)
        if FAISS_AVAILABLE:
            faiss.normalize_L2(vector)
        else:
            norm = np.linalg.norm(vector, axis=1, keepdims=True)
            vector = vector / np.where(norm == 0, 1, norm)

        if FAISS_AVAILABLE and self.index is not None:
            self.index.add(vector)
        else:
            self._np_vectors.append(vector[0])

        pos = self.next_position
        self.id_to_position[skill_id] = pos
        self.position_to_id[pos] = skill_id
        self.next_position += 1
        return True

    def search(self, query_embedding: list[float], top_k: int = 5) -> list[tuple[str, float]]:
        if self.next_position == 0:
            return []

        query = np.array([query_embedding], dtype=np.float32)
        if FAISS_AVAILABLE:
            faiss.normalize_L2(query)
        else:
            norm = np.linalg.norm(query, axis=1, keepdims=True)
            query = query / np.where(norm == 0, 1, norm)

        actual_k = min(top_k, self.next_position)

        if FAISS_AVAILABLE and self.index is not None:
            distances, indices = self.index.search(query, actual_k)
            results = []
            for dist, idx in zip(distances[0], indices[0]):
                if idx == -1:
                    continue
                sid = self.position_to_id.get(int(idx))
                if sid:
                    results.append((sid, float(dist)))
            return results
        else:
            return self._numpy_search(query[0], actual_k)

    def remove(self, skill_id: str) -> bool:
        if skill_id not in self.id_to_position:
            return False
        pos = self.id_to_position.pop(skill_id)
        self.position_to_id.pop(pos, None)
        return True

    def get_all_vectors(self) -> list[tuple[str, np.ndarray]]:
        """
        返回所有已索引的 (skill_id, normalized_vector) 对。
        用于聚类等批量分析操作。向量已 L2 归一化，直接 dot product = cosine similarity。
        """
        result = []
        if FAISS_AVAILABLE and self.index is not None:
            for pos, sid in self.position_to_id.items():
                try:
                    vec = self.index.reconstruct(int(pos))
                    result.append((sid, vec))
                except Exception:
                    pass
        else:
            for pos, sid in self.position_to_id.items():
                if int(pos) < len(self._np_vectors):
                    result.append((sid, self._np_vectors[int(pos)]))
        return result

    @property
    def size(self) -> int:
        return len(self.id_to_position)

    def save(self, path: Optional[str] = None):
        save_path = path or settings.FAISS_INDEX_PATH
        os.makedirs(save_path, exist_ok=True)
        if FAISS_AVAILABLE and self.index is not None:
            faiss.write_index(self.index, os.path.join(save_path, "index.faiss"))
        mapping = {
            "id_to_position": self.id_to_position,
            "position_to_id": {str(k): v for k, v in self.position_to_id.items()},
            "next_position": self.next_position,
        }
        with open(os.path.join(save_path, "mapping.json"), "w") as f:
            json.dump(mapping, f, indent=2)

    def load(self, path: Optional[str] = None) -> bool:
        load_path = path or settings.FAISS_INDEX_PATH
        mapping_file = os.path.join(load_path, "mapping.json")
        if not os.path.exists(mapping_file):
            return False
        try:
            index_file = os.path.join(load_path, "index.faiss")
            if FAISS_AVAILABLE and os.path.exists(index_file):
                self.index = faiss.read_index(index_file)
            with open(mapping_file, "r") as f:
                m = json.load(f)
                self.id_to_position = m["id_to_position"]
                self.position_to_id = {int(k): v for k, v in m["position_to_id"].items()}
                self.next_position = m["next_position"]
            return True
        except Exception as e:
            logger.error(f"加载向量索引失败: {e}")
            return False

    def _numpy_search(self, query: np.ndarray, top_k: int) -> list[tuple[str, float]]:
        if not self._np_vectors:
            return []
        matrix = np.stack(self._np_vectors)
        sims = matrix @ query
        valid = [(p, float(sims[p])) for p in range(len(sims)) if p in self.position_to_id]
        valid.sort(key=lambda x: x[1], reverse=True)
        return [(self.position_to_id[p], s) for p, s in valid[:top_k]]
