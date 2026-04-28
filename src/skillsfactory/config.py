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
# Provider presets
# -----------------------------------------------------------------------------
# Preset table for OpenAI-compatible providers. Users only need to set
# `provider: <name>` + `model: <model>`; api_base / default api_key env
# are filled in from here.
#
# Any provider not in this table is treated as a generic OpenAI-compatible
# endpoint and MUST supply its own `api_base` + `api_key_env`.
PROVIDER_PRESETS: dict[str, dict[str, str]] = {
    "kimi": {
        "api_base": "https://api.moonshot.cn/v1",
        "api_key_env": "SF_KIMI_API_KEY",
    },
    "openai": {
        "api_base": "https://api.openai.com/v1",
        "api_key_env": "SF_OPENAI_API_KEY",
    },
    "dashscope": {
        # Aliyun Bailian — OpenAI-compatible shim.
        "api_base": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "api_key_env": "SF_DASHSCOPE_API_KEY",
    },
    "zhipu": {
        "api_base": "https://open.bigmodel.cn/api/paas/v4",
        "api_key_env": "SF_ZHIPU_API_KEY",
    },
    # `local` = run sentence-transformers in-process; no network/key needed.
    "local": {
        "api_base": "",
        "api_key_env": "",
    },
    # `custom` = user supplies everything explicitly in YAML.
    "custom": {
        "api_base": "",
        "api_key_env": "",
    },
}


def resolve_api_base(provider: str, override: str | None) -> str:
    """Pick api_base: explicit override > preset > empty."""
    if override:
        return override
    return PROVIDER_PRESETS.get(provider, {}).get("api_base", "")


def resolve_api_key(provider: str, override_env: str | None) -> str:
    """Read the api_key from the env variable for this provider.

    Priority:
      1. If the config explicitly names an env var (`api_key_env`), use it.
      2. Else use the preset for this provider.
      3. Else return empty string (caller decides what to do).
    """
    env_name = override_env or PROVIDER_PRESETS.get(provider, {}).get("api_key_env", "")
    if not env_name:
        return ""
    return os.getenv(env_name, "") or ""


# -----------------------------------------------------------------------------
# YAML-backed sub-configs (parsed lazily, validated via pydantic)
# -----------------------------------------------------------------------------
class MongoConfig(BaseModel):
    uri: str = "mongodb://localhost:27017"
    db_name: str = "skillsfactory"


class EmbeddingConfig(BaseModel):
    """Embedding provider configuration — pluggable.

    `provider` picks the backend. Supported out-of-the-box:
      * ``kimi``, ``openai``, ``dashscope``, ``zhipu`` → OpenAI-compatible HTTP
      * ``local`` → sentence-transformers (no API key, no network)
      * ``custom`` → generic OpenAI-compatible; supply your own ``api_base``

    `api_base` and `api_key_env` default to the preset for `provider`; setting
    them in YAML overrides the preset (useful for private gateways).
    """

    provider: str = "kimi"
    model: str = "moonshot-v1-embedding"
    dim: int = 1024

    # For HTTP providers. Ignored when provider=local.
    api_base: str | None = None            # None → lookup preset by provider
    api_key_env: str | None = None         # None → lookup preset by provider

    # Shared.
    cache_path: str = "var/embedding_cache.sqlite"
    timeout_seconds: float = 15.0
    max_retries: int = 3

    # Local provider fields (only used when provider=local).
    local_model_path: str = "sentence-transformers/all-MiniLM-L6-v2"
    local_device: str = "cpu"              # "cpu" / "cuda" / "mps"
    local_normalize: bool = True           # L2-normalise so IndexFlatIP works

    # Optional fallback chain — same shape as this config, one level deep.
    fallback: "EmbeddingConfig | None" = None

    # ---- Legacy alias (kept for back-compat with old settings.yaml files) ---
    # Old field name was `primary`; treat it as an alias of `provider`.
    def __init__(self, **data: Any) -> None:
        if "primary" in data and "provider" not in data:
            data["provider"] = data.pop("primary")
        else:
            data.pop("primary", None)
        super().__init__(**data)


EmbeddingConfig.model_rebuild()


class LLMConfig(BaseModel):
    """LLM (chat / completion) provider configuration — pluggable.

    Used by Creator / Split / Merge / Evaluator agents. Orthogonal to
    :class:`EmbeddingConfig`: you can run embeddings locally and LLM on Kimi,
    or both on OpenAI, or whatever mix you want.
    """

    provider: str = "kimi"
    model: str = "moonshot-v1-8k"
    api_base: str | None = None            # None → lookup preset
    api_key_env: str | None = None         # None → lookup preset
    timeout_seconds: float = 30.0
    max_retries: int = 1


def resolve_llm_credentials(
    cfg: "LLMConfig",
    *,
    legacy_key: str = "",
) -> tuple[str, str]:
    """Resolve ``(api_base, api_key)`` for an LLM call.

    Order of precedence for the key:
      1. Explicit ``cfg.api_key_env`` → env var.
      2. Provider preset env (e.g. SF_KIMI_API_KEY for provider=kimi).
      3. ``legacy_key`` (the old ``settings.kimi_api_key`` field) — only used
         when the provider is ``kimi`` to preserve back-compat.
    """
    api_base = resolve_api_base(cfg.provider, cfg.api_base)
    api_key = resolve_api_key(cfg.provider, cfg.api_key_env)
    if not api_key and cfg.provider == "kimi" and legacy_key:
        api_key = legacy_key
    return api_base, api_key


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

    # --- Secrets: explicit env vars we always expose for convenience --------
    # These are LEGACY / WELL-KNOWN slots. Individual provider keys are read
    # lazily via resolve_api_key(provider, env_name) so users can just set
    # SF_OPENAI_API_KEY / SF_DASHSCOPE_API_KEY / ... without touching code.
    kimi_api_key: str = ""                  # legacy, still exposed
    mongo_uri: str | None = None            # overrides yaml if set

    # --- Structural (filled in from YAML during post-init) ---
    tenant_id: str = "default"
    server: ServerConfig = Field(default_factory=ServerConfig)
    mongo: MongoConfig = Field(default_factory=MongoConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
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


def _build_embedding_config(data: dict[str, Any]) -> EmbeddingConfig:
    """Build :class:`EmbeddingConfig`, recursively resolving ``fallback``."""
    data = dict(data)  # don't mutate caller's dict
    fb = data.pop("fallback", None)
    cfg = EmbeddingConfig(**data)
    if isinstance(fb, dict) and fb:
        cfg.fallback = _build_embedding_config(fb)
    return cfg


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
        embedding=_build_embedding_config(main_yaml.get("embedding", {})),
        llm=LLMConfig(**main_yaml.get("llm", {})),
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
