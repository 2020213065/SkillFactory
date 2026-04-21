"""MongoDB 存储层"""

from typing import Optional
from loguru import logger
from src.config import settings
from src.models.skill import (
    Skill, SkillStatus, EpisodeLog, EventLog,
    UsageRecord, SkillPatch,
)


class MongoStore:
    def __init__(self):
        self.client = None
        self.collection = None           # skills 集合（向后兼容属性名）
        self.episodes_collection = None  # v3 新增
        self.events_collection = None    # v3 新增
        self.usage_collection = None     # v4 新增：usage_records
        self.patches_collection = None   # v4 新增：skill_patches

    def connect(self):
        try:
            from pymongo import MongoClient
            self.client = MongoClient(settings.MONGO_URI, serverSelectionTimeoutMS=5000)
            self.client.admin.command("ping")
            db = self.client[settings.MONGO_DB_NAME]

            # === skills 集合 ===
            self.collection = db[settings.MONGO_COLLECTION]
            self.collection.create_index("skill_id", unique=True)
            self.collection.create_index("tags")
            self.collection.create_index("keywords")
            self.collection.create_index([("status", 1), ("score", -1)])
            self.collection.create_index("source_conversation_id")

            # === episodes 集合 ===
            self.episodes_collection = db[settings.MONGO_EPISODES_COLLECTION]
            self.episodes_collection.create_index("episode_id", unique=True)
            self.episodes_collection.create_index("conversation_id")
            self.episodes_collection.create_index("agent_id")
            self.episodes_collection.create_index([("timestamp", -1)])

            # === events 集合（三元组） ===
            self.events_collection = db[settings.MONGO_EVENTS_COLLECTION]
            self.events_collection.create_index("event_id", unique=True)
            self.events_collection.create_index("triple_key", unique=True)  # 幂等核心
            self.events_collection.create_index("conversation_id")
            self.events_collection.create_index("agent_id")
            self.events_collection.create_index([("subject", 1), ("predicate", 1)])

            # === v4: usage_records 集合 ===
            self.usage_collection = db[settings.MONGO_USAGE_COLLECTION]
            self.usage_collection.create_index("usage_id", unique=True)
            self.usage_collection.create_index("skill_id")
            self.usage_collection.create_index("agent_id")
            self.usage_collection.create_index([("skill_id", 1), ("timestamp", -1)])

            # === v4: skill_patches 集合 ===
            self.patches_collection = db[settings.MONGO_PATCHES_COLLECTION]
            self.patches_collection.create_index("patch_id", unique=True)
            self.patches_collection.create_index("from_skill_id")
            self.patches_collection.create_index("to_skill_id")
            self.patches_collection.create_index([("from_skill_id", 1), ("timestamp", -1)])

            logger.info(f"MongoDB 连接成功: {settings.MONGO_URI}")
        except Exception as e:
            logger.warning(f"MongoDB 连接失败: {e}，使用内存 fallback")
            self.client = None
            self.collection = None
            self.episodes_collection = None
            self.events_collection = None
            self.usage_collection = None
            self.patches_collection = None

    @property
    def is_connected(self) -> bool:
        return self.client is not None and self.collection is not None

    # ==================== Skill CRUD（原有） ====================

    def insert_skill(self, skill: Skill) -> str:
        if not self.is_connected:
            raise ConnectionError("MongoDB 未连接")
        self.collection.insert_one(skill.to_mongo_dict())
        return skill.skill_id

    def get_skill(self, skill_id: str) -> Optional[Skill]:
        if not self.is_connected:
            return None
        doc = self.collection.find_one({"skill_id": skill_id})
        return Skill.from_mongo_dict(doc) if doc else None

    def update_skill(self, skill_id: str, updates: dict) -> bool:
        if not self.is_connected:
            return False
        from datetime import datetime
        updates["updated_at"] = datetime.utcnow().isoformat()
        result = self.collection.update_one({"skill_id": skill_id}, {"$set": updates})
        return result.modified_count > 0

    def delete_skill(self, skill_id: str) -> bool:
        if not self.is_connected:
            return False
        return self.collection.delete_one({"skill_id": skill_id}).deleted_count > 0

    def list_skills(self, status=None, tags=None, skip=0, limit=20) -> list[Skill]:
        if not self.is_connected:
            return []
        query = {}
        if status:
            query["status"] = status.value
        if tags:
            query["tags"] = {"$in": tags}
        cursor = self.collection.find(query).sort("score", -1).skip(skip).limit(limit)
        return [Skill.from_mongo_dict(doc) for doc in cursor]

    def increment_usage(self, skill_id: str, success: bool) -> bool:
        if not self.is_connected:
            return False
        inc = {"usage_count": 1}
        if success:
            inc["success_count"] = 1
        self.collection.update_one({"skill_id": skill_id}, {"$inc": inc})
        skill = self.get_skill(skill_id)
        if skill:
            skill.update_score()
            self.update_skill(skill_id, {"score": skill.score})
        return True

    # ==================== EpisodeLog CRUD（v3 新增） ====================

    def insert_episode(self, episode: EpisodeLog) -> str:
        if not self.is_connected:
            raise ConnectionError("MongoDB 未连接")
        self.episodes_collection.insert_one(episode.to_mongo_dict())
        return episode.episode_id

    def get_episode(self, episode_id: str) -> Optional[EpisodeLog]:
        if not self.is_connected:
            return None
        doc = self.episodes_collection.find_one({"episode_id": episode_id})
        return EpisodeLog.from_mongo_dict(doc) if doc else None

    def list_episodes(
        self,
        conversation_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        skip: int = 0,
        limit: int = 20,
    ) -> list[EpisodeLog]:
        if not self.is_connected:
            return []
        query = {}
        if conversation_id:
            query["conversation_id"] = conversation_id
        if agent_id:
            query["agent_id"] = agent_id
        cursor = (self.episodes_collection.find(query)
                  .sort("timestamp", -1).skip(skip).limit(limit))
        return [EpisodeLog.from_mongo_dict(doc) for doc in cursor]

    def delete_episode(self, episode_id: str) -> bool:
        if not self.is_connected:
            return False
        return self.episodes_collection.delete_one({"episode_id": episode_id}).deleted_count > 0

    # ==================== EventLog CRUD（v3 新增，幂等） ====================

    def upsert_event(self, event: EventLog) -> tuple[str, bool]:
        """
        幂等插入事实三元组。

        返回 (event_id, is_new)：
        - is_new=True 表示新增
        - is_new=False 表示已存在（根据 triple_key 匹配），仅更新 confidence/source_quote
        """
        if not self.is_connected:
            raise ConnectionError("MongoDB 未连接")

        doc = event.to_mongo_dict()
        existing = self.events_collection.find_one({"triple_key": doc["triple_key"]})
        if existing:
            # 已存在：取 max(confidence)，补充原文引用
            new_conf = max(existing.get("confidence", 0.0), doc["confidence"])
            update_fields = {
                "confidence": new_conf,
                "timestamp": doc["timestamp"],
            }
            if doc.get("source_quote") and not existing.get("source_quote"):
                update_fields["source_quote"] = doc["source_quote"]
            self.events_collection.update_one(
                {"triple_key": doc["triple_key"]},
                {"$set": update_fields},
            )
            return existing["event_id"], False

        self.events_collection.insert_one(doc)
        return event.event_id, True

    def get_event(self, event_id: str) -> Optional[EventLog]:
        if not self.is_connected:
            return None
        doc = self.events_collection.find_one({"event_id": event_id})
        return EventLog.from_mongo_dict(doc) if doc else None

    def list_events(
        self,
        conversation_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        subject: Optional[str] = None,
        predicate: Optional[str] = None,
        skip: int = 0,
        limit: int = 50,
    ) -> list[EventLog]:
        if not self.is_connected:
            return []
        query = {}
        if conversation_id:
            query["conversation_id"] = conversation_id
        if agent_id:
            query["agent_id"] = agent_id
        if subject:
            query["subject"] = subject
        if predicate:
            query["predicate"] = predicate
        cursor = (self.events_collection.find(query)
                  .sort("timestamp", -1).skip(skip).limit(limit))
        return [EventLog.from_mongo_dict(doc) for doc in cursor]

    def delete_event(self, event_id: str) -> bool:
        if not self.is_connected:
            return False
        return self.events_collection.delete_one({"event_id": event_id}).deleted_count > 0

    # ==================== UsageRecord CRUD（v4 新增） ====================

    def insert_usage(self, usage: UsageRecord) -> str:
        if not self.is_connected:
            raise ConnectionError("MongoDB 未连接")
        self.usage_collection.insert_one(usage.to_mongo_dict())
        return usage.usage_id

    def get_usage(self, usage_id: str) -> Optional[UsageRecord]:
        if not self.is_connected:
            return None
        doc = self.usage_collection.find_one({"usage_id": usage_id})
        return UsageRecord.from_mongo_dict(doc) if doc else None

    def list_usage(
        self,
        skill_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        skip: int = 0,
        limit: int = 50,
    ) -> list[UsageRecord]:
        if not self.is_connected:
            return []
        query = {}
        if skill_id:
            query["skill_id"] = skill_id
        if agent_id:
            query["agent_id"] = agent_id
        cursor = (self.usage_collection.find(query)
                  .sort("timestamp", -1).skip(skip).limit(limit))
        return [UsageRecord.from_mongo_dict(doc) for doc in cursor]

    def count_usage(self, skill_id: str) -> int:
        if not self.is_connected:
            return 0
        return self.usage_collection.count_documents({"skill_id": skill_id})

    # ==================== SkillPatch CRUD（v4 新增） ====================

    def insert_patch(self, patch: SkillPatch) -> str:
        if not self.is_connected:
            raise ConnectionError("MongoDB 未连接")
        self.patches_collection.insert_one(patch.to_mongo_dict())
        return patch.patch_id

    def get_patch(self, patch_id: str) -> Optional[SkillPatch]:
        if not self.is_connected:
            return None
        doc = self.patches_collection.find_one({"patch_id": patch_id})
        return SkillPatch.from_mongo_dict(doc) if doc else None

    def list_patches(
        self,
        from_skill_id: Optional[str] = None,
        to_skill_id: Optional[str] = None,
        root_skill_id: Optional[str] = None,
        patch_types: Optional[list[str]] = None,
        skip: int = 0,
        limit: int = 50,
    ) -> list[SkillPatch]:
        if not self.is_connected:
            return []
        query: dict = {}
        if from_skill_id:
            query["from_skill_id"] = from_skill_id
        if to_skill_id:
            query["to_skill_id"] = to_skill_id
        if root_skill_id:
            # 找该版本链所有版本，再匹配 from_skill_id
            versions = self.list_versions_by_root(root_skill_id)
            ids = [v.skill_id for v in versions]
            if not ids:
                return []
            query["from_skill_id"] = {"$in": ids}
        if patch_types:
            query["patch_type"] = {"$in": patch_types}
        cursor = (self.patches_collection.find(query)
                  .sort("timestamp", -1).skip(skip).limit(limit))
        return [SkillPatch.from_mongo_dict(doc) for doc in cursor]

    # ==================== 版本链辅助查询（v4） ====================

    def find_root_skill(self, skill_id: str) -> Optional[Skill]:
        """向上追溯找到版本链的根节点（parent_skill_id 为 None 的那一代）。"""
        if not self.is_connected:
            return None
        current = self.get_skill(skill_id)
        visited = set()
        while current and current.parent_skill_id:
            if current.skill_id in visited:
                break
            visited.add(current.skill_id)
            parent = self.get_skill(current.parent_skill_id)
            if parent is None:
                break
            current = parent
        return current

    def list_versions_by_root(self, root_skill_id: str) -> list[Skill]:
        """
        获取某条版本链上的所有 Skill，按 version 升序。
        基于 parent_skill_id 的链式关系 + 同根聚合实现。
        """
        if not self.is_connected:
            return []
        # 简化实现：从根出发，BFS 向下查所有把它作为祖先的 Skill
        all_versions: list[Skill] = []
        root = self.get_skill(root_skill_id)
        if root is None:
            return []
        all_versions.append(root)

        # 广度优先找所有子代（parent_skill_id 在 frontier 中的）
        frontier = {root.skill_id}
        while frontier:
            cursor = self.collection.find({"parent_skill_id": {"$in": list(frontier)}})
            next_frontier = set()
            for doc in cursor:
                s = Skill.from_mongo_dict(doc)
                all_versions.append(s)
                next_frontier.add(s.skill_id)
            frontier = next_frontier

        all_versions.sort(key=lambda s: s.version)
        return all_versions

    def close(self):
        if self.client:
            self.client.close()
