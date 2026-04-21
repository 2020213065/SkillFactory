"""
关键词检索引擎 —— 基于 BM25 算法的轻量实现

学习要点：

1. 为什么需要关键词检索？
   - 向量检索擅长语义匹配（"数据可视化" ≈ "画图表"）
   - 但对精确术语匹配很弱（搜 "YOLO" 可能匹配到 "目标检测" 但不如精确匹配好）
   - EverOS 用 Elasticsearch 做关键词检索，我们自己实现 BM25

2. 什么是 BM25？
   - 信息检索领域最经典的排序算法（比 TF-IDF 更好）
   - 核心思想：一个词在文档中出现越多（TF）、在整个语料库中越少见（IDF），
     这个文档就越相关
   - 公式：score = Σ IDF(qi) · (tf · (k1+1)) / (tf + k1 · (1 - b + b · dl/avgdl))
   - k1 控制词频饱和度（默认 1.5），b 控制文档长度归一化（默认 0.75）

3. 为什么不直接用 Elasticsearch？
   - 原型阶段，减少外部依赖
   - 自己实现更深入理解检索原理
   - 面试时说"我实现了 BM25"比"我调了 ES"更有说服力
   - 后期可以无缝替换为 ES（接口一致）

4. EverOS 的做法：
   - 用 Elasticsearch + jieba 中文分词
   - 我们用 jieba 分词 + 自己的 BM25 实现，效果类似
"""

import math
import json
import os
import re
from collections import Counter, defaultdict
from typing import Optional
from loguru import logger

from src.config import settings

# jieba 分词（中英文都支持）
try:
    import jieba
    jieba.setLogLevel(20)  # 关掉 jieba 的 debug 日志
    JIEBA_AVAILABLE = True
except ImportError:
    JIEBA_AVAILABLE = False
    logger.warning("jieba 未安装，将使用简单空格分词。建议: pip install jieba")


class BM25Store:
    """
    基于 BM25 的关键词检索引擎

    内部数据结构：
    - doc_store: {skill_id: [token1, token2, ...]}  每个文档的分词结果
    - inverted_index: {token: {skill_id: tf, ...}}   倒排索引
    - doc_lengths: {skill_id: int}                    每个文档的长度
    - avg_doc_length: float                           平均文档长度
    - N: int                                          总文档数
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        """
        参数：
            k1: 词频饱和度参数（1.2~2.0，默认1.5）
                - 越大，高频词的权重越高
            b: 文档长度归一化参数（0~1，默认0.75）
                - 越大，长文档被惩罚越多
                - 0 = 完全不考虑文档长度
                - 1 = 完全按文档长度归一化
        """
        self.k1 = k1
        self.b = b

        self.doc_store: dict[str, list[str]] = {}       # skill_id -> tokens
        self.inverted_index: defaultdict[str, dict[str, int]] = defaultdict(dict)
        self.doc_lengths: dict[str, int] = {}
        self.avg_doc_length: float = 0.0
        self.N: int = 0  # 总文档数

    # ==================== 索引操作 ====================

    def add_document(self, skill_id: str, text: str, keywords: list[str] = None):
        """
        添加文档到索引

        参数：
            skill_id: 文档唯一标识
            text: 要索引的文本（name + description + content 拼接）
            keywords: 额外的关键词（会被加权处理）
        """
        # 如果已存在，先删除旧的
        if skill_id in self.doc_store:
            self.remove_document(skill_id)

        # 分词
        tokens = self._tokenize(text)

        # 关键词加权：keywords 中的词重复出现3次，提升其在 BM25 中的权重
        if keywords:
            keyword_tokens = []
            for kw in keywords:
                keyword_tokens.extend(self._tokenize(kw) * 3)
            tokens.extend(keyword_tokens)

        # 存储
        self.doc_store[skill_id] = tokens
        self.doc_lengths[skill_id] = len(tokens)

        # 构建倒排索引
        tf_counter = Counter(tokens)
        for token, tf in tf_counter.items():
            self.inverted_index[token][skill_id] = tf

        # 更新全局统计
        self.N = len(self.doc_store)
        self._update_avg_length()

    def remove_document(self, skill_id: str) -> bool:
        """从索引中删除文档"""
        if skill_id not in self.doc_store:
            return False

        tokens = self.doc_store.pop(skill_id)
        self.doc_lengths.pop(skill_id, None)

        # 从倒排索引中清理
        for token in set(tokens):
            if token in self.inverted_index:
                self.inverted_index[token].pop(skill_id, None)
                if not self.inverted_index[token]:
                    del self.inverted_index[token]

        self.N = len(self.doc_store)
        self._update_avg_length()
        return True

    # ==================== BM25 检索 ====================

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        """
        BM25 检索

        返回: [(skill_id, bm25_score), ...] 按分数降序

        BM25 公式拆解：
        对于 query 中的每个词 qi：
            IDF(qi) = log((N - n(qi) + 0.5) / (n(qi) + 0.5) + 1)
            其中 n(qi) = 包含 qi 的文档数

            TF_component = (tf(qi, D) * (k1 + 1)) / (tf(qi, D) + k1 * (1 - b + b * |D| / avgdl))
            其中 tf(qi, D) = qi 在文档 D 中的出现次数

            score(D) = Σ IDF(qi) * TF_component
        """
        if self.N == 0:
            return []

        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []

        scores: dict[str, float] = defaultdict(float)

        for token in query_tokens:
            if token not in self.inverted_index:
                continue

            # 包含该词的文档数
            n_qi = len(self.inverted_index[token])

            # IDF 计算（使用 BM25 的 IDF 变体，避免负值）
            idf = math.log((self.N - n_qi + 0.5) / (n_qi + 0.5) + 1.0)

            # 遍历包含该词的所有文档
            for skill_id, tf in self.inverted_index[token].items():
                dl = self.doc_lengths[skill_id]
                # TF 归一化
                tf_norm = (tf * (self.k1 + 1)) / (
                    tf + self.k1 * (1 - self.b + self.b * dl / max(self.avg_doc_length, 1))
                )
                scores[skill_id] += idf * tf_norm

        # 排序返回 top_k
        sorted_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_results[:top_k]

    # ==================== 分词 ====================

    def _tokenize(self, text: str) -> list[str]:
        """
        中英文混合分词

        策略：
        1. 转小写
        2. 用 jieba 做中文分词（如果可用）
        3. 过滤停用词和单字符
        4. 保留英文单词（不被 jieba 拆开）
        """
        text = text.lower().strip()

        if JIEBA_AVAILABLE:
            # jieba.cut 支持中英文混合分词
            tokens = list(jieba.cut(text))
        else:
            # Fallback: 按空格和标点切分
            tokens = re.split(r'[\s\-_,;:!?。，；：！？、\|\(\)\[\]{}]+', text)

        # 过滤：去空串、去单字符（中文单字意义不大）、去停用词
        stopwords = {
            'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been',
            'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
            'would', 'could', 'should', 'may', 'might', 'can', 'shall',
            'to', 'of', 'in', 'for', 'on', 'with', 'at', 'by', 'from',
            'it', 'this', 'that', 'and', 'or', 'but', 'not', 'no',
            '的', '了', '在', '是', '我', '有', '和', '就', '不', '人',
            '都', '一', '一个', '上', '也', '很', '到', '说', '要', '去',
            '你', '会', '着', '没有', '看', '好', '自己', '这', '他', '她',
            '使用', '进行', '可以', '通过', '实现', '以及', '并且', '或者',
        }

        filtered = []
        for t in tokens:
            t = t.strip()
            if not t:
                continue
            if t in stopwords:
                continue
            if len(t) == 1 and not t.isascii():
                continue  # 过滤中文单字
            filtered.append(t)

        return filtered

    # ==================== 内部方法 ====================

    def _update_avg_length(self):
        """更新平均文档长度"""
        if self.doc_lengths:
            self.avg_doc_length = sum(self.doc_lengths.values()) / len(self.doc_lengths)
        else:
            self.avg_doc_length = 0.0

    # ==================== 持久化 ====================

    def save(self, path: Optional[str] = None):
        """保存索引到磁盘"""
        save_path = path or settings.KEYWORD_INDEX_PATH
        os.makedirs(save_path, exist_ok=True)

        data = {
            "doc_store": self.doc_store,
            "doc_lengths": self.doc_lengths,
            "inverted_index": dict(self.inverted_index),
            "k1": self.k1,
            "b": self.b,
        }
        with open(os.path.join(save_path, "bm25_index.json"), "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info(f"BM25 索引已保存，共 {self.N} 篇文档")

    def load(self, path: Optional[str] = None) -> bool:
        """从磁盘加载索引"""
        load_path = path or settings.KEYWORD_INDEX_PATH
        index_file = os.path.join(load_path, "bm25_index.json")

        if not os.path.exists(index_file):
            return False

        try:
            with open(index_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            self.doc_store = data["doc_store"]
            self.doc_lengths = data["doc_lengths"]
            self.inverted_index = defaultdict(dict, data["inverted_index"])
            self.k1 = data.get("k1", 1.5)
            self.b = data.get("b", 0.75)
            self.N = len(self.doc_store)
            self._update_avg_length()

            logger.info(f"BM25 索引已加载，共 {self.N} 篇文档")
            return True
        except Exception as e:
            logger.error(f"加载 BM25 索引失败: {e}")
            return False

    @property
    def size(self) -> int:
        return self.N
