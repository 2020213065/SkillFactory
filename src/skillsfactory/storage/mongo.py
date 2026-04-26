"""Async MongoDB client wrapper.

Single source of truth for Skill documents. All collections live in a single
database (`skillsfactory` by default).

Design notes
------------
* We expose a tiny facade (`MongoStore`) instead of leaking `motor`/`pymongo`
  objects everywhere. This makes it easy to swap drivers or add tracing later.
* `ensure_indexes` is idempotent and safe to call on every startup.
* `ping()` is used by `/readyz` to report real readiness.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase

from skillsfactory.config import MongoConfig
from skillsfactory.logging_setup import get_logger

if TYPE_CHECKING:
    from motor.motor_asyncio import AsyncIOMotorCollection

log = get_logger(__name__)


class MongoStore:
    """Thin async facade over Motor."""

    # Collection names (kept here so other modules don't hardcode them)
    C_SKILLS = "skills"
    C_SKILL_VERSIONS = "skill_versions"
    C_SKILL_REDIRECTS = "skill_redirects"
    C_EVENTS = "events"
    C_CANDIDATES = "candidate_pool"
    C_CONSTRAINTS_DIGEST = "constraints_digest"

    def __init__(self, cfg: MongoConfig) -> None:
        self._cfg = cfg
        self._client: AsyncIOMotorClient | None = None
        self._db: AsyncIOMotorDatabase | None = None

    # -- lifecycle -----------------------------------------------------------
    async def connect(self) -> None:
        if self._client is not None:
            return
        self._client = AsyncIOMotorClient(
            self._cfg.uri,
            serverSelectionTimeoutMS=3000,
            uuidRepresentation="standard",
        )
        self._db = self._client[self._cfg.db_name]
        log.info("mongo.connect", uri=self._redact(self._cfg.uri), db=self._cfg.db_name)

    async def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
            self._db = None
            log.info("mongo.close")

    async def ping(self) -> bool:
        """Return True iff the server responds within the timeout."""
        if self._client is None:
            return False
        try:
            await self._client.admin.command("ping")
            return True
        except Exception as e:  # noqa: BLE001 — ping failures are expected on outage
            log.warning("mongo.ping_failed", error=str(e))
            return False

    # -- accessors -----------------------------------------------------------
    @property
    def db(self) -> AsyncIOMotorDatabase:
        if self._db is None:
            raise RuntimeError("MongoStore.connect() not called")
        return self._db

    def collection(self, name: str) -> AsyncIOMotorCollection:
        return self.db[name]

    # -- bootstrap -----------------------------------------------------------
    async def ensure_indexes(self) -> None:
        """Create indexes required by SkillsFactory. Idempotent."""
        skills = self.collection(self.C_SKILLS)
        await skills.create_index("skill_id")
        await skills.create_index([("skill_id", 1), ("version", 1)], unique=True)
        await skills.create_index([("skill_id", 1), ("is_latest", 1)])
        await skills.create_index("category")
        await skills.create_index("tags")
        await skills.create_index("status")
        await skills.create_index("usage.last_used_at")

        versions = self.collection(self.C_SKILL_VERSIONS)
        await versions.create_index([("skill_id", 1), ("version", 1)], unique=True)

        redirects = self.collection(self.C_SKILL_REDIRECTS)
        await redirects.create_index("from_skill_id", unique=True)

        events = self.collection(self.C_EVENTS)
        # Dedup triggers within a short window: TTL must be on a single field,
        # so we split the concerns — TTL drives expiry, the compound index
        # powers lookup.
        await events.create_index("created_at", expireAfterSeconds=3600)
        await events.create_index(
            [("session_id", 1), ("trigger_type", 1), ("created_at", -1)]
        )

        candidates = self.collection(self.C_CANDIDATES)
        await candidates.create_index("cluster_id")
        await candidates.create_index(
            "created_at", expireAfterSeconds=72 * 3600
        )  # TTL matches value_judge candidate_pool.ttl_hours

        log.info("mongo.indexes_ready")

    # -- helpers -------------------------------------------------------------
    @staticmethod
    def _redact(uri: str) -> str:
        """Hide credentials in logs."""
        if "@" not in uri:
            return uri
        scheme, rest = uri.split("://", 1)
        _, host = rest.split("@", 1)
        return f"{scheme}://***@{host}"


def make_mongo_store(cfg: MongoConfig) -> MongoStore:
    return MongoStore(cfg)


# Helper exposed for tests and CLI bootstrap
async def bootstrap_indexes(cfg: MongoConfig) -> None:
    store = make_mongo_store(cfg)
    await store.connect()
    try:
        await store.ensure_indexes()
    finally:
        await store.close()


# Typing convenience: re-export the collection type so other modules can
# `from skillsfactory.storage.mongo import AsyncIOMotorCollection`.
from motor.motor_asyncio import AsyncIOMotorCollection  # noqa: E402, F401
