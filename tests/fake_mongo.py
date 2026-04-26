"""Shared in-memory fake Mongo used by Step 5 / Step 8 tests.

We keep this out of ``conftest.py`` because only a handful of tests need
it — an explicit import is clearer than fixture-magic. The surface
matches the slice of motor that ``SkillService`` and the lifecycle
daemons actually exercise: ``insert_one``, ``find_one``, ``find``,
``find_one_and_update``, ``update_one``, ``delete_one``.
"""
from __future__ import annotations

from typing import Any


class _FakeCursor:
    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self._docs = docs
        self._i = 0

    def __aiter__(self) -> "_FakeCursor":
        return self

    async def __anext__(self) -> dict[str, Any]:
        if self._i >= len(self._docs):
            raise StopAsyncIteration
        d = self._docs[self._i]
        self._i += 1
        return d


def _match(doc: dict[str, Any], query: dict[str, Any]) -> bool:
    """Subset matcher: equality, ``$in``, and nested ``a.b`` path lookup."""
    for k, v in query.items():
        actual = _get_nested(doc, k) if "." in k else doc.get(k)
        if isinstance(v, dict):
            if "$in" in v:
                if actual not in v["$in"]:
                    return False
                continue
            if "$lt" in v and not (actual is not None and actual < v["$lt"]):
                return False
            if "$gte" in v and not (actual is not None and actual >= v["$gte"]):
                return False
            # Support matching array-element property via "key.subkey"
            continue
        if k.endswith(".digested"):
            # Array predicate: match if any element satisfies.
            parent_key = k[: -len(".digested")]
            arr = _get_nested(doc, parent_key) or []
            if not any(item.get("digested") == v for item in arr):
                return False
            continue
        if actual != v:
            return False
    return True


class FakeCollection:
    def __init__(self) -> None:
        self.docs: list[dict[str, Any]] = []

    async def insert_one(self, doc: dict[str, Any]) -> None:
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

    def find(
        self, query: dict[str, Any], projection: dict[str, Any] | None = None
    ) -> _FakeCursor:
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
    ) -> "FakeUpdateResult":
        for d in self.docs:
            if _match(d, query):
                _apply_update(d, update)
                return FakeUpdateResult(matched_count=1)
        return FakeUpdateResult(matched_count=0)

    async def delete_one(self, query: dict[str, Any]) -> None:
        for i, d in enumerate(self.docs):
            if _match(d, query):
                self.docs.pop(i)
                return

    async def count_documents(self, query: dict[str, Any]) -> int:
        return sum(1 for d in self.docs if _match(d, query))

    async def estimated_document_count(self) -> int:
        return len(self.docs)


class FakeUpdateResult:
    def __init__(self, matched_count: int) -> None:
        self.matched_count = matched_count


def _apply_update(doc: dict[str, Any], update: dict[str, Any]) -> None:
    for op, payload in update.items():
        if op == "$set":
            for k, v in payload.items():
                if k.endswith(".$[].digested"):
                    parent_key = k[: -len(".$[].digested")]
                    arr = _get_nested(doc, parent_key) or []
                    for item in arr:
                        item["digested"] = v
                    continue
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
        else:  # pragma: no cover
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


class FakeMongo:
    C_SKILLS = "skills"
    C_SKILL_VERSIONS = "skill_versions"
    C_SKILL_REDIRECTS = "skill_redirects"
    C_EVENTS = "events"
    C_CANDIDATES = "candidate_pool"
    C_CONSTRAINTS_DIGEST = "constraints_digest"

    def __init__(self) -> None:
        self._colls: dict[str, FakeCollection] = {}

    def collection(self, name: str) -> FakeCollection:
        return self._colls.setdefault(name, FakeCollection())


class FakeContainer:
    """Minimal container stand-in for lifecycle tests.

    Callers can tweak ``settings.lifecycle`` / ``faiss`` / ``embeddings``
    right after construction for per-test scenarios.
    """

    def __init__(self, lifecycle_cfg: dict[str, Any] | None = None) -> None:
        self.mongo = FakeMongo()
        self.faiss = None
        self.embeddings = None
        self.lifecycle_manager = None
        self.settings = _FakeSettings(lifecycle_cfg or {})


class _FakeSettings:
    def __init__(self, lifecycle_cfg: dict[str, Any]) -> None:
        self.lifecycle = lifecycle_cfg
