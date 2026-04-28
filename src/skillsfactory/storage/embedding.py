"""Embedding providers — fully pluggable.

Two provider families are supported out of the box:

* :class:`OpenAICompatibleProvider` — any service that exposes the OpenAI
  ``POST /embeddings`` shape (Kimi / OpenAI / Dashscope / Zhipu / private
  gateways). Swapping between them is a one-line YAML change.
* :class:`LocalEmbeddingProvider` — runs a sentence-transformers model
  in-process. No API key, no network, no per-call cost.

The :class:`EmbeddingService` facade is what the rest of the codebase depends
on; it handles the SQLite cache and optional fallback chain.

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

from skillsfactory.config import (
    ROOT_DIR,
    EmbeddingConfig,
    resolve_api_base,
    resolve_api_key,
)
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


class EmbeddingError(RuntimeError):
    """Non-retryable embedding failure."""


# ---------------------------------------------------------------------------
# OpenAI-compatible provider (Kimi, OpenAI, Dashscope, Zhipu, ...)
# ---------------------------------------------------------------------------
class OpenAICompatibleProvider(EmbeddingProvider):
    """HTTP provider speaking the OpenAI ``/embeddings`` shape."""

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
        if not api_base:
            raise ValueError(f"{name}: api_base is required")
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


# ---------------------------------------------------------------------------
# Local provider (sentence-transformers)
# ---------------------------------------------------------------------------
class LocalEmbeddingProvider(EmbeddingProvider):
    """Run a sentence-transformers model in-process.

    Zero API cost, zero network. The model is loaded lazily on the first
    :meth:`embed_raw` call so the optional dependency is only required when
    the user actually selects ``provider: local``.

    The declared ``dim`` from config is treated as a hint. If the loaded
    model reports a different dimension, we overwrite ``self.dim`` and log a
    warning — the :class:`FaissStore` is constructed off this value so tests
    should pass a matching ``dim`` up front.
    """

    def __init__(
        self,
        *,
        model_path: str,
        dim: int,
        device: str = "cpu",
        normalize: bool = True,
    ) -> None:
        self.name = "local"
        self.model = model_path
        self.dim = dim
        self._device = device
        self._normalize = normalize
        self._impl = None  # lazy-loaded SentenceTransformer

    def _load(self) -> None:
        if self._impl is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:  # noqa: BLE001
            raise EmbeddingError(
                "provider=local requires the optional 'local-embedding' extra. "
                "Install with: uv sync --extra local-embedding"
            ) from e
        self._impl = SentenceTransformer(self.model, device=self._device)
        try:
            real_dim = int(self._impl.get_sentence_embedding_dimension())  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            real_dim = self.dim
        if real_dim and real_dim != self.dim:
            log.warning(
                "embedding.local.dim_override",
                declared=self.dim,
                actual=real_dim,
                model=self.model,
            )
            self.dim = real_dim

    async def embed_raw(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        self._load()
        assert self._impl is not None
        # sentence-transformers is sync and CPU-bound. Offload to a thread so
        # we don't block the event loop.
        import asyncio

        def _encode() -> list[list[float]]:
            vecs = self._impl.encode(  # type: ignore[union-attr]
                texts,
                normalize_embeddings=self._normalize,
                convert_to_numpy=True,
            )
            return [v.tolist() for v in vecs]

        return await asyncio.to_thread(_encode)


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
    - On provider failure, falls back through the optional fallback chain.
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
                for _, k in enumerate(keys):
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
# Provider factory
# ---------------------------------------------------------------------------
def build_provider(cfg: EmbeddingConfig) -> EmbeddingProvider:
    """Construct a provider from :class:`EmbeddingConfig`.

    Raises :class:`EmbeddingError` when a required credential is missing or
    when ``provider`` names an unsupported backend.
    """
    provider = (cfg.provider or "").strip().lower()

    if provider == "local":
        return LocalEmbeddingProvider(
            model_path=cfg.local_model_path,
            dim=cfg.dim,
            device=cfg.local_device,
            normalize=cfg.local_normalize,
        )

    # Everything else is OpenAI-compatible HTTP.
    api_base = resolve_api_base(provider, cfg.api_base)
    api_key = resolve_api_key(provider, cfg.api_key_env)
    if not api_base:
        raise EmbeddingError(
            f"embedding.provider={provider!r} has no api_base. "
            "Set `api_base` in config/settings.yaml (or pick a known preset)."
        )
    if not api_key:
        raise EmbeddingError(
            f"embedding.provider={provider!r}: api key missing. "
            f"Set the environment variable "
            f"{cfg.api_key_env or _default_env_name(provider)!r}."
        )
    return OpenAICompatibleProvider(
        name=provider,
        api_base=api_base,
        api_key=api_key,
        model=cfg.model,
        dim=cfg.dim,
        timeout=cfg.timeout_seconds,
        max_retries=cfg.max_retries,
    )


def _default_env_name(provider: str) -> str:
    from skillsfactory.config import PROVIDER_PRESETS

    return PROVIDER_PRESETS.get(provider, {}).get("api_key_env", "SF_*_API_KEY")


def build_embedding_service(cfg: EmbeddingConfig) -> EmbeddingService:
    """Build an :class:`EmbeddingService` from configuration.

    Resolves api_base / api_key / fallback chain internally. Callers should
    NOT pass api_key directly — set it in the appropriate env var and declare
    the env var name in config (or rely on the provider preset).
    """
    primary = build_provider(cfg)
    fallback = None
    if cfg.fallback is not None:
        try:
            fallback = build_provider(cfg.fallback)
        except EmbeddingError as e:
            # Missing fallback shouldn't kill the service; just log & skip.
            log.warning("embedding.fallback.unavailable", error=str(e))
            fallback = None
    cache = SqliteEmbeddingCache(cfg.cache_path)
    return EmbeddingService(primary, cache, fallback=fallback)
