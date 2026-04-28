"""Service container — a single place to wire up long-lived resources.

Usage:
    container = get_container()    # get the global singleton
    await container.startup()      # called from FastAPI lifespan
    ...
    await container.shutdown()

All handlers / agents should pull their dependencies from this container
instead of constructing storage clients themselves.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from skillsfactory.config import Settings, get_settings
from skillsfactory.logging_setup import get_logger
from skillsfactory.storage.embedding import EmbeddingService, build_embedding_service
from skillsfactory.storage.mongo import MongoStore, make_mongo_store
from skillsfactory.storage.vector import FaissStore

if TYPE_CHECKING:
    from skillsfactory.core.lifecycle.manager import LifecycleManager

log = get_logger(__name__)


@dataclass
class Container:
    settings: Settings
    mongo: MongoStore = field(init=False)
    faiss: FaissStore = field(init=False)
    embeddings: EmbeddingService | None = field(init=False, default=None)
    lifecycle_manager: "LifecycleManager | None" = field(init=False, default=None)

    _started: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        self.mongo = make_mongo_store(self.settings.mongo)
        self.faiss = FaissStore(self.settings.faiss, dim=self.settings.embedding.dim)

    async def startup(self) -> None:
        if self._started:
            return
        await self.mongo.connect()
        # Best-effort index creation. Do not crash on transient Mongo failures
        # — /readyz will report NOT READY until Mongo recovers.
        try:
            await self.mongo.ensure_indexes()
        except Exception as e:  # noqa: BLE001
            log.warning("mongo.ensure_indexes_failed", error=str(e))

        await self.faiss.load_or_init()
        await self.faiss.start_background_persist()

        # Embedding service. For remote providers we need an API key to even
        # attempt a call — if it's missing we log & skip (retriever will 503
        # cleanly). `local` provider needs no key, so always try to start.
        try:
            self.embeddings = build_embedding_service(self.settings.embedding)
            log.info(
                "embedding.ready",
                provider=self.settings.embedding.provider,
                model=self.settings.embedding.model,
                dim=self.embeddings.dim,
            )
        except Exception as e:  # noqa: BLE001
            log.warning(
                "embedding.disabled",
                provider=self.settings.embedding.provider,
                error=str(e),
            )
            self.embeddings = None

        # Lifecycle daemons last — they depend on everything above.
        # Imported locally to avoid a circular import (lifecycle modules
        # import Container for type hinting).
        from skillsfactory.core.lifecycle.manager import LifecycleManager

        self.lifecycle_manager = LifecycleManager(self)
        try:
            await self.lifecycle_manager.start()
        except Exception as e:  # noqa: BLE001
            log.warning("lifecycle.start_failed", error=str(e))

        self._started = True

    async def shutdown(self) -> None:
        if not self._started:
            return
        if self.lifecycle_manager is not None:
            try:
                await self.lifecycle_manager.stop()
            except Exception as e:  # noqa: BLE001
                log.warning("lifecycle.stop_failed", error=str(e))
            self.lifecycle_manager = None
        await self.faiss.stop()
        if self.embeddings is not None:
            self.embeddings.close()
        await self.mongo.close()
        self._started = False

    # -- health --------------------------------------------------------------
    async def readiness(self) -> dict[str, bool]:
        return {
            "mongo": await self.mongo.ping(),
            "faiss": True,                      # in-process; always ready once loaded
            "embedding": self.embeddings is not None,
        }


# ---------------------------------------------------------------------------
# Global singleton (initialised lazily)
# ---------------------------------------------------------------------------
_container: Container | None = None


def get_container() -> Container:
    global _container
    if _container is None:
        _container = Container(settings=get_settings())
    return _container


def reset_container_for_test() -> None:
    """Test helper — drops the global singleton so the next call re-creates it."""
    global _container
    _container = None
