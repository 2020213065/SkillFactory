"""Step 5: SkillService lifecycle tests using an in-memory fake Mongo.

Why a hand-rolled fake?
-----------------------
We deliberately do NOT pull ``mongomock``/``mongomock-motor`` into the
project — the API surface SkillService touches is a small subset of
motor (``insert_one``, ``find_one``, ``find_one_and_update``, ``find``,
``update_one``, ``delete_one``), and a focused fake makes the tests
faithful to what the service actually does. It also keeps CI slim.

Covered behaviours:

* create → version 1, is_latest=True, mirrored into skill_versions
* update → bumps version, flips old is_latest to False atomically
* patch → applies a fuzzy edit and bumps version
* patch with bad expected_version → OptimisticLockError
* patch with unreachable edit → SkillFuzzyPatchError
* record_usage → increments counters and appends external_constraint
* id collision → falls back to slug-xxxxxx
"""
from __future__ import annotations

from typing import Any

import pytest

from skillsfactory.core.lifecycle.service import (
    OptimisticLockError,
    SkillFuzzyPatchError,
    SkillNotFoundError,
    SkillService,
)
from skillsfactory.models import SkillCreateRequest, SkillPatchRequest


# ----------------------------------------------------------- fake infrastructure


class _FakeCursor:
    """Minimal async iterator matching motor's find() return shape."""

    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self._docs = docs
        self._i = 0

    def __aiter__(self) -> "_FakeCursor":
        return self

    async def __anext__(self) -> dict[str, Any]:
        if self._i >= len(self._docs):
            raise StopAsyncIteration
        doc = self._docs[self._i]
        self._i += 1
        return doc


def _match(doc: dict[str, Any], query: dict[str, Any]) -> bool:
    """Crude subset matcher that supports plain equality and $in."""
    for k, v in query.items():
        if isinstance(v, dict) and "$in" in v:
            if doc.get(k) not in v["$in"]:
                return False
        elif doc.get(k) != v:
            return False
    return True


class _FakeCollection:
    def __init__(self) -> None:
        self.docs: list[dict[str, Any]] = []

    async def insert_one(self, doc: dict[str, Any]) -> None:
        # Real Mongo would raise DuplicateKeyError on _id collision; we mimic it.
        _id = doc.get("_id")
        if _id is not None and any(d.get("_id") == _id for d in self.docs):
            raise RuntimeError(f"duplicate _id: {_id}")
        self.docs.append(dict(doc))

    async def find_one(
        self, query: dict[str, Any], projection: dict[str, Any] | None = None
    ) -> dict[str, Any] | None:
        for d in self.docs:
            if _match(d, query):
                return dict(d)
        return None

    def find(self, query: dict[str, Any]) -> _FakeCursor:
        return _FakeCursor([dict(d) for d in self.docs if _match(d, query)])

    async def find_one_and_update(
        self,
        query: dict[str, Any],
        update: dict[str, Any],
        return_document: bool = False,
    ) -> dict[str, Any] | None:
        for d in self.docs:
            if _match(d, query):
                _apply_update(d, update)
                return dict(d) if return_document else None
        return None

    async def update_one(
        self, query: dict[str, Any], update: dict[str, Any]
    ) -> "_UpdateResult":
        for d in self.docs:
            if _match(d, query):
                _apply_update(d, update)
                return _UpdateResult(matched_count=1)
        return _UpdateResult(matched_count=0)

    async def delete_one(self, query: dict[str, Any]) -> None:
        for i, d in enumerate(self.docs):
            if _match(d, query):
                self.docs.pop(i)
                return


class _UpdateResult:
    def __init__(self, matched_count: int) -> None:
        self.matched_count = matched_count


def _apply_update(doc: dict[str, Any], update: dict[str, Any]) -> None:
    for op, payload in update.items():
        if op == "$set":
            for k, v in payload.items():
                _set_nested(doc, k, v)
        elif op == "$inc":
            for k, v in payload.items():
                cur = _get_nested(doc, k) or 0
                _set_nested(doc, k, cur + v)
        elif op == "$push":
            for k, v in payload.items():
                lst = _get_nested(doc, k)
                if lst is None:
                    lst = []
                    _set_nested(doc, k, lst)
                lst.append(v)
        else:  # pragma: no cover — we don't use other ops
            raise NotImplementedError(op)


def _set_nested(doc: dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    cur = doc
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = value


def _get_nested(doc: dict[str, Any], dotted: str) -> Any:
    cur: Any = doc
    for p in dotted.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(p)
    return cur


class _FakeMongo:
    # Mirror the real MongoStore constants so SkillService uses them verbatim.
    C_SKILLS = "skills"
    C_SKILL_VERSIONS = "skill_versions"
    C_SKILL_REDIRECTS = "skill_redirects"
    C_EVENTS = "events"
    C_CANDIDATES = "candidate_pool"
    C_CONSTRAINTS_DIGEST = "constraints_digest"

    def __init__(self) -> None:
        self._colls: dict[str, _FakeCollection] = {}

    def collection(self, name: str) -> _FakeCollection:
        return self._colls.setdefault(name, _FakeCollection())


class _FakeContainer:
    """Mimics just enough of Container for SkillService.

    ``embeddings`` is None → ``_upsert_vector`` returns early, so we don't
    need a fake Faiss either. Covering the embed path separately keeps
    these tests focused on Mongo semantics.
    """

    def __init__(self) -> None:
        self.mongo = _FakeMongo()
        self.embeddings = None
        self.faiss = None


def _req(name: str = "fix-docker-permission", md: str = "# Heading\n\nbody body body") -> SkillCreateRequest:
    return SkillCreateRequest(
        name=name,
        description="Fix docker volume permission issues on shared hosts.",
        category="devops",
        tags=["docker", "permission"],
        skill_md=md,
    )


# ------------------------------------------------------------------- tests


@pytest.mark.asyncio
async def test_create_inserts_version_one_and_mirrors_history() -> None:
    svc = SkillService(_FakeContainer())  # type: ignore[arg-type]
    skill = await svc.create(_req())
    assert skill.version == 1
    assert skill.is_latest is True
    assert skill.skill_id == "fix-docker-permission"

    mongo = svc._c.mongo  # type: ignore[attr-defined]
    assert len(mongo.collection("skills").docs) == 1
    assert len(mongo.collection("skill_versions").docs) == 1


@pytest.mark.asyncio
async def test_update_bumps_version_and_flips_is_latest_flag() -> None:
    svc = SkillService(_FakeContainer())  # type: ignore[arg-type]
    skill = await svc.create(_req())

    new_req = _req(md="# Heading\n\nbrand new body with many words")
    updated = await svc.update(skill.skill_id, new_req, expected_version=1)
    assert updated.version == 2
    assert updated.is_latest is True

    docs = svc._c.mongo.collection("skills").docs  # type: ignore[attr-defined]
    by_version = {d["version"]: d for d in docs}
    assert by_version[1]["is_latest"] is False
    assert by_version[2]["is_latest"] is True


@pytest.mark.asyncio
async def test_update_rejects_stale_expected_version() -> None:
    svc = SkillService(_FakeContainer())  # type: ignore[arg-type]
    skill = await svc.create(_req())
    with pytest.raises(OptimisticLockError):
        await svc.update(skill.skill_id, _req(md="# H\n\nnew body body body"), expected_version=99)


@pytest.mark.asyncio
async def test_patch_applies_fuzzy_edit_and_bumps_version() -> None:
    svc = SkillService(_FakeContainer())  # type: ignore[arg-type]
    md = "# Fix docker permission\n\nStep 1: chown the volume.\nStep 2: restart.\n"
    skill = await svc.create(_req(md=md))

    patch_req = SkillPatchRequest(
        expected_version=1,
        patches=[{"old_text": "Step 1: chown the volume.", "new_text": "Step 1: chown the volume to uid 1000."}],
        change_summary="clarify uid",
    )
    patched = await svc.patch(skill.skill_id, patch_req)
    assert patched.version == 2
    assert "uid 1000" in patched.skill_md


@pytest.mark.asyncio
async def test_patch_unreachable_edit_raises_fuzzy_error() -> None:
    svc = SkillService(_FakeContainer())  # type: ignore[arg-type]
    skill = await svc.create(_req(md="# H\n\nshort body with a few words"))

    patch_req = SkillPatchRequest(
        expected_version=1,
        patches=[{"old_text": "this snippet never existed anywhere at all", "new_text": "x"}],
        change_summary="should fail",
    )
    with pytest.raises(SkillFuzzyPatchError) as exc:
        await svc.patch(skill.skill_id, patch_req)
    assert exc.value.patch_index == 0


@pytest.mark.asyncio
async def test_record_usage_increments_counters_and_appends_constraint() -> None:
    svc = SkillService(_FakeContainer())  # type: ignore[arg-type]
    skill = await svc.create(_req())

    rate1 = await svc.record_usage(
        skill.skill_id, success=True, external_constraint="需要 sudo", session_id="s1"
    )
    assert rate1 == 1.0

    rate2 = await svc.record_usage(skill.skill_id, success=False)
    assert rate2 == 0.5

    docs = svc._c.mongo.collection("skills").docs  # type: ignore[attr-defined]
    latest = next(d for d in docs if d["is_latest"])
    assert latest["usage"]["call_count"] == 2
    assert latest["usage"]["success_count"] == 1
    # The external constraint we passed should have landed.
    texts = [c["text"] for c in latest.get("constraints", [])]
    assert "需要 sudo" in texts


@pytest.mark.asyncio
async def test_record_usage_unknown_skill_raises_not_found() -> None:
    svc = SkillService(_FakeContainer())  # type: ignore[arg-type]
    with pytest.raises(SkillNotFoundError):
        await svc.record_usage("does-not-exist", success=True)


@pytest.mark.asyncio
async def test_id_collision_falls_back_to_suffix() -> None:
    svc = SkillService(_FakeContainer())  # type: ignore[arg-type]
    first = await svc.create(_req())
    second = await svc.create(_req())  # same name → must get a suffix
    assert first.skill_id == "fix-docker-permission"
    assert second.skill_id != first.skill_id
    assert second.skill_id.startswith("fix-docker-permission-")
