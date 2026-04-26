"""In-process Faiss vector store with periodic on-disk persistence.

Why not Milvus / Qdrant?
------------------------
Single-tenant, single-instance MVP. ``IndexFlatIP`` is O(N·d) but easily
handles tens of thousands of skills with sub-10ms latency. We switch to
``IVF_PQ`` or a real vector DB in v2 (see立项书 §5).

Persistence model
-----------------
* Write-through is expensive — we snapshot on a timer (default 6h) AND on
  graceful shutdown. Crash-recovery gap is bounded by the snapshot interval,
  and the fallback is ``scripts/rebuild_faiss.py`` which rebuilds from Mongo.
* We persist two files:
    - ``<persist_dir>/skills.faiss``     — binary faiss index
    - ``<persist_dir>/skills.idmap.json``— list[skill_id] aligned with faiss ids
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import faiss
import numpy as np

from skillsfactory.config import FaissConfig, ROOT_DIR
from skillsfactory.logging_setup import get_logger

log = get_logger(__name__)


class FaissStore:
    def __init__(self, cfg: FaissConfig, dim: int) -> None:
        self._dim = dim
        self._cfg = cfg
        self._persist_dir = (
            Path(cfg.persist_dir)
            if Path(cfg.persist_dir).is_absolute()
            else ROOT_DIR / cfg.persist_dir
        )
        self._persist_dir.mkdir(parents=True, exist_ok=True)

        self._index_path = self._persist_dir / "skills.faiss"
        self._idmap_path = self._persist_dir / "skills.idmap.json"

        self._index: faiss.Index = self._new_index()
        self._id_map: list[str] = []          # faiss internal id -> skill_id
        self._reverse: dict[str, int] = {}    # skill_id -> faiss internal id

        self._lock = asyncio.Lock()
        self._persist_task: asyncio.Task | None = None

    # -- index shape ---------------------------------------------------------
    def _new_index(self) -> faiss.Index:
        if self._cfg.index_type != "IndexFlatIP":
            raise NotImplementedError(
                f"index_type={self._cfg.index_type!r} will arrive in v2"
            )
        return faiss.IndexFlatIP(self._dim)

    @property
    def size(self) -> int:
        return self._index.ntotal

    # -- lifecycle -----------------------------------------------------------
    async def load_or_init(self) -> None:
        """Load snapshot from disk if present."""
        if self._index_path.exists() and self._idmap_path.exists():
            try:
                self._index = faiss.read_index(str(self._index_path))
                with self._idmap_path.open("r", encoding="utf-8") as f:
                    self._id_map = json.load(f)
                self._reverse = {sid: i for i, sid in enumerate(self._id_map)}
                log.info("faiss.loaded", size=self.size, path=str(self._index_path))
                return
            except Exception as e:  # noqa: BLE001
                log.warning("faiss.load_failed_reinit", error=str(e))

        self._index = self._new_index()
        self._id_map = []
        self._reverse = {}
        log.info("faiss.initialized", dim=self._dim)

    async def start_background_persist(self) -> None:
        """Spawn a background task that periodically snapshots the index."""
        if self._persist_task is not None:
            return
        interval = self._cfg.persist_interval_seconds
        self._persist_task = asyncio.create_task(self._persist_loop(interval))
        log.info("faiss.persist_loop_started", interval_sec=interval)

    async def _persist_loop(self, interval: int) -> None:
        try:
            while True:
                await asyncio.sleep(interval)
                await self.persist()
        except asyncio.CancelledError:
            await self.persist()
            raise

    async def stop(self) -> None:
        if self._persist_task is not None:
            self._persist_task.cancel()
            try:
                await self._persist_task
            except asyncio.CancelledError:
                pass
            self._persist_task = None

    async def persist(self) -> None:
        async with self._lock:
            faiss.write_index(self._index, str(self._index_path))
            with self._idmap_path.open("w", encoding="utf-8") as f:
                json.dump(self._id_map, f, ensure_ascii=False)
        log.info("faiss.persisted", size=self.size)

    # -- mutation ------------------------------------------------------------
    async def upsert(self, skill_id: str, vec: np.ndarray) -> None:
        """Insert or replace a skill's embedding.

        ``IndexFlatIP`` doesn't support in-place replacement, so we rebuild
        on-the-fly when updating an existing id. Rebuild cost is O(N) but
        acceptable at MVP scale (~1k skills).
        """
        vec = self._prepare(vec)
        async with self._lock:
            if skill_id in self._reverse:
                # Rebuild since IndexFlatIP has no direct remove-by-id.
                idx = self._reverse[skill_id]
                vectors = faiss.rev_swig_ptr(
                    self._index.get_xb(), self.size * self._dim
                ).reshape(self.size, self._dim).copy()
                vectors[idx] = vec[0]
                self._index = self._new_index()
                self._index.add(vectors.astype("float32"))
                # id_map order preserved
            else:
                self._index.add(vec)
                self._id_map.append(skill_id)
                self._reverse[skill_id] = len(self._id_map) - 1

    async def remove(self, skill_id: str) -> None:
        """Remove a skill (used when it gets archived/merged).

        Implementation: rebuild without the target row. Acceptable at MVP scale.
        """
        async with self._lock:
            if skill_id not in self._reverse:
                return
            target = self._reverse[skill_id]
            if self.size == 0:
                return

            vectors = faiss.rev_swig_ptr(
                self._index.get_xb(), self.size * self._dim
            ).reshape(self.size, self._dim).copy()

            keep_mask = np.ones(self.size, dtype=bool)
            keep_mask[target] = False
            kept_vectors = vectors[keep_mask]
            kept_ids = [sid for i, sid in enumerate(self._id_map) if i != target]

            self._index = self._new_index()
            if len(kept_vectors) > 0:
                self._index.add(kept_vectors.astype("float32"))
            self._id_map = kept_ids
            self._reverse = {sid: i for i, sid in enumerate(self._id_map)}

    # -- query ---------------------------------------------------------------
    async def search(
        self,
        qvec: np.ndarray,
        k: int,
        allowed_ids: set[str] | None = None,
    ) -> list[tuple[str, float]]:
        """Return up to k (skill_id, score) pairs, optionally filtered.

        ``allowed_ids`` acts as a pre-filter mask — we over-fetch (k × 4) and
        trim post-hoc. This is the "big-tag filter" from立项书 §3.5.
        """
        if self.size == 0:
            return []
        qvec = self._prepare(qvec)
        over = min(self.size, max(k * 4, k))
        async with self._lock:
            scores, ids = self._index.search(qvec, over)
        out: list[tuple[str, float]] = []
        for i, score in zip(ids[0].tolist(), scores[0].tolist()):
            if i < 0 or i >= len(self._id_map):
                continue
            sid = self._id_map[i]
            if allowed_ids is not None and sid not in allowed_ids:
                continue
            out.append((sid, float(score)))
            if len(out) >= k:
                break
        return out

    # -- utils ---------------------------------------------------------------
    def _prepare(self, vec: np.ndarray) -> np.ndarray:
        """Reshape + L2-normalise for IP = cosine."""
        v = np.asarray(vec, dtype="float32").reshape(1, -1)
        if v.shape[1] != self._dim:
            raise ValueError(f"vec dim {v.shape[1]} != index dim {self._dim}")
        # Normalise in-place for cosine semantics on IP index.
        faiss.normalize_L2(v)
        return v
