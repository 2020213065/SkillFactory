"""Embedding providers.

We standardise on the OpenAI-compatible ``POST /embeddings`` shape so that
swapping Kimi for Dashscope / Zhipu / OpenAI becomes a one-line config change.

Cache layer
-----------
* Local SQLite keyed by ``sha256(text)`` — durable across restarts.
* All providers share the same cache — embeddings from different models are
  NOT mixed because the cache key includes the ``model`` name.
"""
from __future__ import annotations

import abc
import hashlib
import json
import sqlite3
import threading
from pathlib import Path

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from skillsfactory.config import EmbeddingConfig, ROOT_DIR
from skillsfactory.logging_setup import get_logger

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Provider interface
# ---------------------------------------------------------------------------
class EmbeddingProvider(abc.ABC):
    """Abstract provider — implementations must return one vector per input."""

    name: str = "abstract"
    model: str = ""
    dim: int = 0

    @abc.abstractmethod
    async def embed_raw(self, texts: list[str]) -> list[list[float]]:
        """Compute embeddings without touching the cache."""


# ---------------------------------------------------------------------------
# OpenAI-compatible provider (Kimi, Dashscope, Zhipu, OpenAI, ...)
# ---------------------------------------------------------------------------
class OpenAICompatibleProvider(EmbeddingProvider):
    def __init__(
        self,
        name: str,
        api_base: str,
        api_key: str,
        model: str,
        dim: int,
        timeout: float = 15.0,
        max_retries: int = 3,
    ) -> None:
        if not api_key:
            raise ValueError(f"{name}: api_key is required")
        self.name = name
        self.model = model
        self.dim = dim
        self._base = api_base.rstrip("/")
        self._headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        self._timeout = timeout
        self._max_retries = max_retries

    async def embed_raw(self, texts: list[str]) -> list[list[float]]:
        # Defensive: API services dislike empty inputs and huge batches.
        if not texts:
            return []

        @retry(
            reraise=True,
            stop=stop_after_attempt(self._max_retries),
            wait=wait_exponential(multiplier=0.5, min=0.5, max=8),
            retry=retry_if_exception_type(
                (httpx.TransportError, httpx.HTTPStatusError)
            ),
        )
        async def _call() -> list[list[float]]:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                r = await client.post(
                    f"{self._base}/embeddings",
                    headers=self._headers,
                    json={"model": self.model, "input": texts},
                )
                # Raise on 5xx / 429 so tenacity retries; surface 4xx immediately.
                if r.status_code >= 500 or r.status_code == 429:
                    r.raise_for_status()
                if r.status_code >= 400:
                    raise EmbeddingError(
                        f"{self.name} embed failed: {r.status_code} {r.text[:200]}"
                    )
                data = r.json()
                # OpenAI-compatible shape: {"data": [{"embedding": [...]}]}
                return [item["embedding"] for item in data["data"]]

        vecs = await _call()
        if vecs and len(vecs[0]) != self.dim:
            log.warning(
                "embedding.dim_mismatch",
                expected=self.dim,
                got=len(vecs[0]),
                provider=self.name,
            )
        return vecs


class EmbeddingError(RuntimeError):
    """Non-retryable embedding failure."""


# ---------------------------------------------------------------------------
# SQLite cache
# ---------------------------------------------------------------------------
class SqliteEmbeddingCache:
    """Durable cache keyed by (model, sha256(text))."""

    _SCHEMA = """
    CREATE TABLE IF NOT EXISTS embeddings (
        model   TEXT NOT NULL,
        key     TEXT NOT NULL,
        dim     INTEGER NOT NULL,
        vec     BLOB NOT NULL,
        PRIMARY KEY (model, key)
    )
    """

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        if not self._path.is_absolute():
            self._path = ROOT_DIR / self._path
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(
            str(self._path),
            check_same_thread=False,
            isolation_level=None,   # autocommit
        )
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(self._SCHEMA)

    @staticmethod
    def key_for(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def get_many(self, model: str, keys: list[str]) -> dict[str, list[float]]:
        if not keys:
            return {}
        with self._lock:
            placeholders = ",".join("?" * len(keys))
            rows = self._conn.execute(
                f"SELECT key, vec FROM embeddings WHERE model = ? AND key IN ({placeholders})",
                [model, *keys],
            ).fetchall()
        return {k: json.loads(v) for k, v in rows}

    def put_many(self, model: str, items: dict[str, list[float]]) -> None:
        if not items:
            return
        with self._lock:
            self._conn.executemany(
                "INSERT OR REPLACE INTO embeddings(model, key, dim, vec) VALUES (?, ?, ?, ?)",
                [
                    (model, k, len(v), json.dumps(v))
                    for k, v in items.items()
                ],
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()


# ---------------------------------------------------------------------------
# Public service (what the rest of the code uses)
# ---------------------------------------------------------------------------
class EmbeddingService:
    """Facade used by retriever / creator / dedup.

    - Reads cache first, only sends misses to the provider.
    - On provider failure, propagates the error (caller decides fallback).
    """

    def __init__(
        self,
        provider: EmbeddingProvider,
        cache: SqliteEmbeddingCache,
        fallback: EmbeddingProvider | None = None,
    ) -> None:
        self.provider = provider
        self.cache = cache
        self.fallback = fallback

    @property
    def dim(self) -> int:
        return self.provider.dim

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        keys = [self.cache.key_for(t) for t in texts]
        cached = self.cache.get_many(self.provider.model, keys)

        miss_idx = [i for i, k in enumerate(keys) if k not in cached]
        if miss_idx:
            miss_texts = [texts[i] for i in miss_idx]
            try:
                fresh = await self.provider.embed_raw(miss_texts)
            except Exception as e:  # noqa: BLE001
                if self.fallback is None:
                    raise
                log.warning(
                    "embedding.primary_failed_fallback",
                    provider=self.provider.name,
                    fallback=self.fallback.name,
                    error=str(e),
                )
                fresh = await self.fallback.embed_raw(miss_texts)
                # Fallback may have different dim — do NOT cache under primary model.
                # (Cache is keyed by primary model; fallback results are one-shot.)
                fallback_vecs = dict(zip([keys[i] for i in miss_idx], fresh))
                out: list[list[float]] = []
                for i, k in enumerate(keys):
                    out.append(cached[k] if k in cached else fallback_vecs[k])
                return out

            # Cache the fresh results under primary model.
            self.cache.put_many(
                self.provider.model,
                dict(zip([keys[i] for i in miss_idx], fresh)),
            )
            cached.update(dict(zip([keys[i] for i in miss_idx], fresh)))

        return [cached[k] for k in keys]

    def close(self) -> None:
        self.cache.close()


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
def build_embedding_service(cfg: EmbeddingConfig, api_key: str) -> EmbeddingService:
    """Build an EmbeddingService from configuration.

    `cfg.primary` is a provider name; today we only implement
    OpenAI-compatible providers, which covers Kimi / Dashscope / Zhipu /
    OpenAI with just the api_base + model change.
    """
    primary = OpenAICompatibleProvider(
        name=cfg.primary,
        api_base=cfg.api_base,
        api_key=api_key,
        model=cfg.model,
        dim=cfg.dim,
        timeout=cfg.timeout_seconds,
        max_retries=cfg.max_retries,
    )
    cache = SqliteEmbeddingCache(cfg.cache_path)
    return EmbeddingService(primary, cache)
