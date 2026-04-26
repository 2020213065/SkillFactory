"""Centralised configuration loader.

Layering:
    1. YAML files in `config/` provide declarative defaults.
    2. Environment variables (prefix `SF_`) override YAML for secrets & runtime.
    3. `.env` file (optional) is loaded automatically for local dev.

All other modules MUST obtain configuration via `get_settings()` — never read
environment variables or YAML files directly. This keeps the service testable
and avoids scattered config knobs.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
# __file__ = <repo>/src/skillsfactory/config.py
#   parents[0] = <repo>/src/skillsfactory
#   parents[1] = <repo>/src
#   parents[2] = <repo>                  <-- we want this
ROOT_DIR: Path = Path(__file__).resolve().parents[2]
CONFIG_DIR: Path = ROOT_DIR / "config"
SKILLS_DIR: Path = ROOT_DIR / "skills"
DATA_DIR: Path = ROOT_DIR / "var"  # runtime data (faiss index, sqlite cache, ...)


# -----------------------------------------------------------------------------
# YAML-backed sub-configs (parsed lazily, validated via pydantic)
# -----------------------------------------------------------------------------
class MongoConfig(BaseModel):
    uri: str = "mongodb://localhost:27017"
    db_name: str = "skillsfactory"


class EmbeddingConfig(BaseModel):
    primary: str = "kimi"
    fallback: str | None = None
    model: str = "moonshot-v1-embedding"
    dim: int = 1024
    api_base: str = "https://api.moonshot.cn/v1"
    cache_path: str = "var/embedding_cache.sqlite"
    timeout_seconds: float = 15.0
    max_retries: int = 3


class FaissConfig(BaseModel):
    persist_dir: str = "var/faiss"
    index_type: str = "IndexFlatIP"
    persist_interval_seconds: int = 21600  # 6h


class ServerConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8080
    log_level: str = "INFO"
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])


# -----------------------------------------------------------------------------
# Root Settings (env-driven)
# -----------------------------------------------------------------------------
class Settings(BaseSettings):
    """Runtime settings, merged from `.env` / environment / YAML.

    Secrets (API keys, DB passwords) are ONLY read from environment.
    Structural config (thresholds, weights, categories) lives in YAML.
    """

    model_config = SettingsConfigDict(
        env_prefix="SF_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Secrets ---
    kimi_api_key: str = ""
    mongo_uri: str | None = None  # overrides yaml if set

    # --- Structural (filled in from YAML during post-init) ---
    tenant_id: str = "default"
    server: ServerConfig = Field(default_factory=ServerConfig)
    mongo: MongoConfig = Field(default_factory=MongoConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    faiss: FaissConfig = Field(default_factory=FaissConfig)

    # --- Raw YAML dicts (exposed for modules that consume them directly) ---
    value_judge: dict[str, Any] = Field(default_factory=dict)
    trigger: dict[str, Any] = Field(default_factory=dict)
    lifecycle: dict[str, Any] = Field(default_factory=dict)
    categories: list[dict[str, Any]] = Field(default_factory=list)


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML at {path} must be a mapping, got {type(data).__name__}")
    return data


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Build and cache the global Settings object.

    Call sites should use this instead of instantiating `Settings()` directly.
    """
    load_dotenv(dotenv_path=ROOT_DIR / ".env", override=False)

    # 1. Read YAML files
    main_yaml = _load_yaml(CONFIG_DIR / "settings.yaml")
    value_judge_yaml = _load_yaml(CONFIG_DIR / "value_judge.yaml")
    trigger_yaml = _load_yaml(CONFIG_DIR / "trigger.yaml")
    lifecycle_yaml = _load_yaml(CONFIG_DIR / "lifecycle.yaml")
    categories_yaml = _load_yaml(CONFIG_DIR / "categories.yaml")

    # 2. Build Settings (env overrides yaml for known fields)
    settings = Settings(
        tenant_id=main_yaml.get("tenant_id", "default"),
        server=ServerConfig(**main_yaml.get("server", {})),
        mongo=MongoConfig(**main_yaml.get("mongo", {})),
        embedding=EmbeddingConfig(**main_yaml.get("embedding", {})),
        faiss=FaissConfig(**main_yaml.get("faiss", {})),
        value_judge=value_judge_yaml.get("value_judge", {}),
        trigger=trigger_yaml.get("trigger", {}),
        lifecycle=lifecycle_yaml.get("lifecycle", {}),
        categories=categories_yaml.get("categories", []),
    )

    # 3. Env overrides for a couple of frequently tweaked knobs
    if os.getenv("SF_MONGO_URI"):
        settings.mongo.uri = os.environ["SF_MONGO_URI"]

    return settings
