"""Skill lifecycle service — Mongo-backed CRUD for Skill documents.

This module is the first place where SkillsFactory actually *writes* to
disk. All mutations flow through here:

* :meth:`SkillService.create` — allocate skill_id, insert v1, embed & upsert
  into Faiss.
* :meth:`SkillService.update` — full replacement that bumps version with
  an optimistic-lock exchange on ``is_latest``.
* :meth:`SkillService.patch` — same as ``update`` but computes the new
  ``skill_md`` via :pyfunc:`skillsfactory.utils.fuzzy_patch.apply_patches`.
* :meth:`SkillService.get_latest` / :meth:`get_by_version` — resolving
  reads, transparently following ``skill_redirects``.

Concurrency model
-----------------
We do NOT rely on Mongo sessions / transactions (the立项书 explicitly says
"single replica is fine"). Instead we use two small tricks:

1. **Compound unique index** on ``(skill_id, version)`` means two concurrent
   inserts with the same version will fail the second one — that's our
   happens-before.
2. **Guarded swap**: the "is_latest" flag is flipped with a conditional
   update keyed on ``version == expected``. If another writer slipped in,
   our update matches zero docs and we raise :class:`OptimisticLockError`.

Both failures bubble up as HTTP 409 in the router layer.
"""
from __future__ import annotations

import re
import uuid
from typing import Any

from skillsfactory.container import Container
from skillsfactory.logging_setup import get_logger
from skillsfactory.models import (
    Skill,
    SkillCreateRequest,
    SkillPatchRequest,
    SkillStatus,
    utc_now,
)
from skillsfactory.storage.mongo import MongoStore
from skillsfactory.utils.fuzzy_patch import PatchFailure, apply_patches

log = get_logger(__name__)


# ---------------------------------------------------------------------- errors


class SkillNotFoundError(LookupError):
    """Raised when no skill matches the given id (after following redirects)."""


class OptimisticLockError(RuntimeError):
    """Raised when ``expected_version`` no longer matches the DB state."""


class SkillFuzzyPatchError(ValueError):
    """Raised when a patch could not be applied. Wraps :class:`PatchFailure`."""

    def __init__(self, cause: PatchFailure) -> None:
        super().__init__(str(cause))
        self.patch_index = cause.patch_index
        self.old_text = cause.old_text


# --------------------------------------------------------------- id allocation


_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _slugify(name: str) -> str:
    """``Fix Docker Perm`` → ``fix-docker-perm`` (safe for skill_id pattern)."""
    slug = _SLUG_RE.sub("-", name.lower()).strip("-")
    return slug or "skill"


# ------------------------------------------------------------------- service


class SkillService:
    """Application-layer service. Router calls these; nothing below imports it."""

    def __init__(self, container: Container) -> None:
        self._c = container

    # -- read path ----------------------------------------------------------

    async def get_latest(self, skill_id: str) -> Skill:
        """Resolve ``skill_id`` to its current latest version, following one
        redirect hop if present."""
        mongo = self._c.mongo
        resolved_id = await self._follow_redirect(mongo, skill_id)

        doc = await mongo.collection(mongo.C_SKILLS).find_one(
            {"skill_id": resolved_id, "is_latest": True}
        )
        if not doc:
            raise SkillNotFoundError(resolved_id)
        return Skill.from_mongo(doc)

    async def get_by_version(self, skill_id: str, version: int) -> Skill:
        mongo = self._c.mongo
        doc = await mongo.collection(mongo.C_SKILLS).find_one(
            {"skill_id": skill_id, "version": version}
        )
        if not doc:
            raise SkillNotFoundError(f"{skill_id}:v{version}")
        return Skill.from_mongo(doc)

    async def list_by_ids(self, skill_ids: list[str]) -> dict[str, Skill]:
        """Batch fetch latest Skills for a list of ids — used by the Retriever."""
        if not skill_ids:
            return {}
        mongo = self._c.mongo
        cur = mongo.collection(mongo.C_SKILLS).find(
            {"skill_id": {"$in": skill_ids}, "is_latest": True}
        )
        out: dict[str, Skill] = {}
        async for doc in cur:
            s = Skill.from_mongo(doc)
            out[s.skill_id] = s
        return out

    # -- write path ---------------------------------------------------------

    async def create(
        self, req: SkillCreateRequest, *, created_by: str = "manual"
    ) -> Skill:
        """Insert a brand-new skill at version 1."""
        mongo = self._c.mongo
        skill_id = await self._allocate_skill_id(mongo, req.name)

        skill = Skill(
            skill_id=skill_id,
            version=1,
            is_latest=True,
            name=req.name,
            description=req.description,
            category=req.category,
            skill_type=req.skill_type,
            tags=req.tags,
            skill_md=req.skill_md,
            references=req.references,
            status=SkillStatus.active,
            created_by=created_by,
        )

        try:
            await mongo.collection(mongo.C_SKILLS).insert_one(skill.to_mongo())
        except Exception as e:  # pragma: no cover — DuplicateKeyError from race
            log.warning("skill.create.insert_failed", skill_id=skill_id, error=str(e))
            raise
        await self._mirror_version(mongo, skill)
        await self._upsert_vector(skill)

        log.info("skill.created", skill_id=skill_id, name=req.name)
        await self._emit_updated(skill_id)
        return skill

    async def update(
        self,
        skill_id: str,
        req: SkillCreateRequest,
        *,
        expected_version: int | None = None,
        created_by: str = "manual",
    ) -> Skill:
        """Publish a new version of ``skill_id``.

        If ``expected_version`` is given, we require it to still be latest —
        matches the semantics of ``PUT /v1/skills/{id}`` conditional update.
        """
        current = await self.get_latest(skill_id)
        if expected_version is not None and current.version != expected_version:
            raise OptimisticLockError(
                f"{skill_id}: expected v{expected_version}, db has v{current.version}"
            )

        new_version = current.version + 1
        fresh = Skill(
            skill_id=skill_id,
            version=new_version,
            is_latest=True,
            name=req.name,
            description=req.description,
            category=req.category,
            skill_type=req.skill_type,
            tags=req.tags,
            skill_md=req.skill_md,
            references=req.references,
            # ``constraints`` and ``usage`` intentionally reset — they are
            # tied to the (content × environment) pair. Historical counters
            # live in the ``skill_versions`` mirror.
            status=current.status,
            created_by=created_by,
            supersedes=None,
            created_at=current.created_at,
            updated_at=utc_now(),
        )
        await self._commit_new_version(current, fresh)
        await self._upsert_vector(fresh)
        log.info("skill.updated", skill_id=skill_id, new_version=new_version)
        await self._emit_updated(skill_id)
        return fresh

    async def patch(
        self,
        skill_id: str,
        req: SkillPatchRequest,
        *,
        created_by: str = "updater_agent",
    ) -> Skill:
        """Apply fuzzy patches to the latest version and bump version."""
        current = await self.get_latest(skill_id)
        if current.version != req.expected_version:
            raise OptimisticLockError(
                f"{skill_id}: expected v{req.expected_version}, db has v{current.version}"
            )

        try:
            result = apply_patches(current.skill_md, req.patches)
        except PatchFailure as e:
            raise SkillFuzzyPatchError(e) from e

        new_version = current.version + 1
        fresh = current.model_copy(
            update={
                "version": new_version,
                "is_latest": True,
                "skill_md": result.new_text,
                "updated_at": utc_now(),
                "created_by": created_by,
            }
        )
        await self._commit_new_version(current, fresh)
        await self._upsert_vector(fresh)
        log.info(
            "skill.patched",
            skill_id=skill_id,
            new_version=new_version,
            strategies=result.applied,
        )
        await self._emit_updated(skill_id)
        return fresh

    # -- updater-agent write helpers ---------------------------------------

    async def deprecate(
        self,
        skill_id: str,
        *,
        reason: str,
        expected_version: int | None = None,
        superseded_by: list[str] | None = None,
    ) -> Skill:
        """Mark a skill as ``deprecated`` on its latest version.

        Used by the Updater Agent after a split / merge: the source skill
        is no longer the right thing to surface, but its document is kept
        around for history. Unlike :meth:`update` / :meth:`patch` we do
        **not** bump the version — deprecation is a status change, not a
        content edit. Side-effects deliberately kept minimal:

        * No new row in ``skill_versions`` (nothing to archive; the
          latest version is already mirrored).
        * No re-embedding — deprecated skills stay searchable until the
          Archiver flips them to ``archived`` and the retriever filter
          drops them.
        * We do **not** emit ``skill_updated`` — that event fans out to
          SizeMonitor & GitArchiver, both of which would churn on what is
          really just a pointer flip.

        Idempotent: re-calling on an already-deprecated skill is a no-op
        and returns the current document.
        """
        current = await self.get_latest(skill_id)
        if expected_version is not None and current.version != expected_version:
            raise OptimisticLockError(
                f"{skill_id}: expected v{expected_version}, db has v{current.version}"
            )

        if current.status == SkillStatus.deprecated.value:
            # Already deprecated → treat as success. Don't touch supersedes
            # so repeated calls don't overwrite the first winner.
            return current

        mongo = self._c.mongo
        now = utc_now()
        set_doc: dict[str, Any] = {
            "status": SkillStatus.deprecated.value,
            "updated_at": now,
        }
        # ``Skill.supersedes`` is a single str slot. If caller passed a
        # list we stash the first winner (merge case always has one) and
        # let ``source_event_ids`` carry additional links in the split
        # case via a tagged entry. The history collection keeps the whole
        # picture regardless.
        if superseded_by:
            set_doc["supersedes"] = superseded_by[0]

        res = await mongo.collection(mongo.C_SKILLS).update_one(
            {
                "skill_id": skill_id,
                "version": current.version,
                "is_latest": True,
            },
            {"$set": set_doc},
        )
        if res.matched_count == 0:
            raise OptimisticLockError(
                f"{skill_id}: concurrent update, could not deprecate v{current.version}"
            )

        log.info(
            "skill.deprecated",
            skill_id=skill_id,
            version=current.version,
            reason=reason,
            superseded_by=superseded_by,
        )

        fresh_doc = await mongo.collection(mongo.C_SKILLS).find_one(
            {"skill_id": skill_id, "version": current.version}
        )
        assert fresh_doc is not None  # we just wrote it
        return Skill.from_mongo(fresh_doc)

    async def add_redirect(
        self,
        from_skill_id: str,
        to_skill_id: str,
        *,
        reason: str = "merged",
    ) -> bool:
        """Register a permanent ``from → to`` redirect.

        Returns ``True`` if a new redirect was inserted, ``False`` if an
        equivalent entry already exists (same ``to_skill_id``). A conflict
        with a *different* target raises :class:`OptimisticLockError` —
        keeps the caller from silently overwriting history.
        """
        mongo = self._c.mongo
        coll = mongo.collection(mongo.C_SKILL_REDIRECTS)

        existing = await coll.find_one({"from_skill_id": from_skill_id})
        if existing is not None:
            if existing.get("to_skill_id") == to_skill_id:
                return False
            raise OptimisticLockError(
                f"redirect {from_skill_id} already points to "
                f"{existing.get('to_skill_id')!r}, refusing to override with "
                f"{to_skill_id!r}"
            )

        await coll.insert_one(
            {
                "_id": from_skill_id,
                "from_skill_id": from_skill_id,
                "to_skill_id": to_skill_id,
                "reason": reason,
                "created_at": utc_now(),
            }
        )
        log.info(
            "skill.redirect_added",
            from_skill_id=from_skill_id,
            to_skill_id=to_skill_id,
            reason=reason,
        )
        return True

    # -- usage feedback -----------------------------------------------------

    async def record_usage(
        self,
        skill_id: str,
        *,
        success: bool,
        external_constraint: str | None = None,
        session_id: str | None = None,
    ) -> float | None:
        """Apply a single usage data point; return the new success_rate.

        Fast-path: a single `find_one_and_update` that
        ``$inc`` counters AND ``$push`` any new constraint in one round-trip.
        """
        mongo = self._c.mongo
        resolved_id = await self._follow_redirect(mongo, skill_id)

        now = utc_now()
        update: dict[str, Any] = {
            "$inc": {
                "usage.call_count": 1,
                "usage.success_count": 1 if success else 0,
            },
            "$set": {"usage.last_used_at": now, "updated_at": now},
        }
        if external_constraint:
            update["$push"] = {
                "constraints": {
                    "text": external_constraint,
                    "source_session_id": session_id,
                    "created_at": now,
                    "digested": False,
                }
            }

        doc = await mongo.collection(mongo.C_SKILLS).find_one_and_update(
            {"skill_id": resolved_id, "is_latest": True},
            update,
            return_document=True,  # bool True == AFTER on motor
        )
        if not doc:
            raise SkillNotFoundError(resolved_id)

        usage = doc.get("usage", {}) or {}
        calls = int(usage.get("call_count", 0) or 0)
        if calls == 0:
            return None
        succ = int(usage.get("success_count", 0) or 0)
        return round(succ / calls, 4)

    # ---------------------------------------------------------------- internals

    async def _allocate_skill_id(self, mongo: MongoStore, name: str) -> str:
        """Slug first; on collision append a short uuid suffix.

        We try the bare slug once (nicer id for the first skill) and then
        fall back to ``slug-xxxxxx``. Five retries is vastly more than
        needed — a second collision would mean something else is wrong.
        """
        base = _slugify(name)
        coll = mongo.collection(mongo.C_SKILLS)

        existing = await coll.find_one({"skill_id": base}, {"_id": 1})
        if existing is None:
            return base

        for _ in range(5):
            candidate = f"{base}-{uuid.uuid4().hex[:6]}"
            existing = await coll.find_one({"skill_id": candidate}, {"_id": 1})
            if existing is None:
                return candidate
        raise RuntimeError("failed to allocate a unique skill_id")

    async def _mirror_version(self, mongo: MongoStore, skill: Skill) -> None:
        """Keep an immutable copy in ``skill_versions`` so history survives
        future compaction of the main collection."""
        await mongo.collection(mongo.C_SKILL_VERSIONS).insert_one(skill.to_mongo())

    async def _commit_new_version(self, current: Skill, fresh: Skill) -> None:
        """Atomically flip ``is_latest`` and insert the new version.

        Order matters:
          1. Insert the new version with ``is_latest=True``.
          2. Conditionally set the old version's ``is_latest=False`` *only
             if* the doc is still flagged as latest (optimistic lock).
          3. Mirror to history collection.

        If step 2 modifies zero docs, someone raced us — roll back step 1.
        """
        mongo = self._c.mongo
        coll = mongo.collection(mongo.C_SKILLS)

        await coll.insert_one(fresh.to_mongo())

        res = await coll.update_one(
            {
                "skill_id": current.skill_id,
                "version": current.version,
                "is_latest": True,
            },
            {"$set": {"is_latest": False, "updated_at": utc_now()}},
        )
        if res.matched_count == 0:
            # Roll back the new version — someone else bumped ahead of us.
            await coll.delete_one(
                {"skill_id": fresh.skill_id, "version": fresh.version}
            )
            raise OptimisticLockError(
                f"{current.skill_id}: concurrent update, retry with fresh version"
            )

        await self._mirror_version(mongo, fresh)

    async def _upsert_vector(self, skill: Skill) -> None:
        """Embed name + description and push to Faiss.

        If embeddings are disabled (no api_key configured) we silently skip —
        the retriever will report degraded mode via /readyz. This keeps dev
        without an LLM usable.
        """
        svc = self._c.embeddings
        if svc is None:
            log.info("skill.vector.skipped_no_embedding", skill_id=skill.skill_id)
            return
        text = f"{skill.name}. {skill.description}"
        try:
            vecs = await svc.embed([text])
        except Exception as e:  # noqa: BLE001
            log.warning("skill.vector.embed_failed", skill_id=skill.skill_id, error=str(e))
            return
        if not vecs:
            return
        import numpy as np

        await self._c.faiss.upsert(skill.skill_id, np.asarray(vecs[0], dtype="float32"))

    async def _follow_redirect(self, mongo: MongoStore, skill_id: str) -> str:
        """Resolve one redirect hop, if any. Cycles are prevented by the
        unique index on ``from_skill_id``."""
        doc = await mongo.collection(mongo.C_SKILL_REDIRECTS).find_one(
            {"from_skill_id": skill_id}
        )
        return doc["to_skill_id"] if doc else skill_id

    async def _emit_updated(self, skill_id: str) -> None:
        """Notify the lifecycle manager that a skill was written.

        We pull the manager off the container lazily — it might be ``None``
        in tests that don't boot the full stack — and swallow any
        downstream failures because a daemon's crash must never surface
        as a failed write to the caller.
        """
        manager = getattr(self._c, "lifecycle_manager", None)
        if manager is None:
            return
        try:
            await manager.emit_skill_updated(skill_id)
        except Exception as e:  # noqa: BLE001
            log.warning("skill.emit_updated_failed", skill_id=skill_id, error=str(e))
