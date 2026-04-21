"""全局配置"""

from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    APP_NAME: str = "SkillMemOS"
    APP_HOST: str = "0.0.0.0"
    APP_PORT: int = 8000
    DEBUG: bool = True

    # MongoDB
    MONGO_URI: str = "mongodb://localhost:27017"
    MONGO_DB_NAME: str = "skill_memory"
    MONGO_COLLECTION: str = "skills"
    MONGO_EPISODES_COLLECTION: str = "episodes"   # v3
    MONGO_EVENTS_COLLECTION: str = "events"       # v3
    MONGO_USAGE_COLLECTION: str = "usage_records" # v4
    MONGO_PATCHES_COLLECTION: str = "skill_patches"  # v4

    # Embedding
    OPENAI_API_KEY: Optional[str] = None
    OPENAI_BASE_URL: Optional[str] = None
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    EMBEDDING_DIM: int = 1536
    LOCAL_EMBEDDING_MODEL: str = "BAAI/bge-small-zh-v1.5"
    LOCAL_EMBEDDING_DIM: int = 512

    # LLM (for skill extraction)
    LLM_MODEL: str = "gpt-4o-mini"
    LLM_TEMPERATURE: float = 0.3  # 低温度保证提取一致性，参考 EverOS

    # Evolution (PR-3)
    EVOLVE_MIN_USAGES: int = 3            # 触发 LLM 进化所需的最少 usage 数
    EVOLVE_USAGE_WINDOW: int = 10         # 取最近 N 条 usage 作为证据
    EVOLVE_EVENT_WINDOW: int = 20         # 关联 EventLog 窗口
    EVOLVE_COOLDOWN_USAGES: int = 3       # 冷却：两次进化之间至少间隔 N 次 usage
    EVOLVE_MAX_PATCHES_PER_RUN: int = 3   # 单次进化最多应用几个 Patch
    EVOLVE_AUTO_APPLY: bool = True        # False=只提议不自动应用，需要人工 apply

    # FAISS
    FAISS_INDEX_PATH: str = "./data/faiss_index"

    # Keyword index
    KEYWORD_INDEX_PATH: str = "./data/keyword_index"

    @property
    def use_local_embedding(self) -> bool:
        return self.OPENAI_API_KEY is None

    @property
    def active_embedding_dim(self) -> int:
        return self.LOCAL_EMBEDDING_DIM if self.use_local_embedding else self.EMBEDDING_DIM

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
