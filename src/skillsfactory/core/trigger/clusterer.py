"""Candidate clustering — groups ``candidate_pool`` rows into Skill-sized buckets.

Step 7 uses a deliberately simple, fully deterministic clusterer:

1. Group by ``cluster_id`` (usually the ``category_guess`` from value_judge).
2. Inside each group, drop near-duplicates by a token-set Jaccard similarity
   over the payload text (≥ ``dedup_threshold``). This prevents the same
   session replaying into 5 fake neighbours.
3. A cluster is "ready" when it has ``>= min_size`` unique members.

This is **not** Faiss-level semantic clustering on purpose — the Kimi
embeddings endpoint is still 403, and we don't want Step 7 to be blocked
on that. When embeddings are available we can swap :meth:`_similarity`
for a cosine lookup without touching the engine.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable

# ---------------------------------------------------------------- data types


@dataclass
class Cluster:
    """A bucket of candidate_pool rows deemed similar enough to fuse."""

    cluster_id: str                         # mirrors category_guess
    candidates: list[dict[str, Any]] = field(default_factory=list)

    @property
    def size(self) -> int:
        return len(self.candidates)

    @property
    def candidate_ids(self) -> list[str]:
        return [c["_id"] for c in self.candidates if "_id" in c]

    @property
    def source_event_ids(self) -> list[str]:
        # Same as candidate_ids — each candidate_pool row is keyed by event_id.
        return self.candidate_ids


# ---------------------------------------------------------------- clusterer


_WORD_RE = re.compile(r"[\w\u4e00-\u9fff]+", re.UNICODE)


class Clusterer:
    """Group candidate_pool docs into :class:`Cluster` buckets.

    Parameters
    ----------
    min_size:
        Minimum unique candidates a cluster must contain to be considered
        "ready" (wired to ``value_judge.candidate_pool.aggregate_trigger``).
    dedup_threshold:
        Jaccard similarity above which two candidates are treated as
        near-duplicates and collapsed. 0.0 disables dedup (keep every row);
        1.0 only collapses exact-same token sets.
    """

    def __init__(self, *, min_size: int = 3, dedup_threshold: float = 0.85) -> None:
        if min_size < 1:
            raise ValueError("min_size must be >= 1")
        if not 0.0 <= dedup_threshold <= 1.0:
            raise ValueError("dedup_threshold must be in [0, 1]")
        self._min_size = min_size
        self._dedup = dedup_threshold

    # ------------------------------------------------------------------ API

    def cluster(self, candidates: Iterable[dict[str, Any]]) -> list[Cluster]:
        """Return clusters that are ready for the Creator Agent.

        Candidates whose cluster ends up below ``min_size`` after dedup are
        silently dropped from the output — they stay in ``candidate_pool``
        until more neighbours arrive or the 72h TTL expires.
        """
        buckets: dict[str, list[dict[str, Any]]] = {}
        for c in candidates:
            cid = str(c.get("cluster_id") or "uncategorised")
            buckets.setdefault(cid, []).append(c)

        ready: list[Cluster] = []
        for cid, rows in buckets.items():
            # dedup_threshold <= 0 disables dedup (keep everything).
            unique = self._dedup_rows(rows) if self._dedup > 0.0 else rows
            if len(unique) >= self._min_size:
                ready.append(Cluster(cluster_id=cid, candidates=unique))
        # Stable ordering: larger clusters first, then by cluster_id.
        ready.sort(key=lambda c: (-c.size, c.cluster_id))
        return ready

    # ---------------------------------------------------------------- dedup

    def _dedup_rows(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Collapse near-duplicate rows by pairwise Jaccard similarity.

        Runs in O(N²) on tokens; perfectly fine for candidate pools of a
        few dozen rows. We keep the first occurrence and drop later ones
        whose similarity exceeds ``dedup_threshold``.
        """
        kept: list[tuple[set[str], dict[str, Any]]] = []
        for row in rows:
            tokens = self._tokens(row)
            is_dup = False
            for prev_tokens, _ in kept:
                if self._jaccard(tokens, prev_tokens) >= self._dedup:
                    is_dup = True
                    break
            if not is_dup:
                kept.append((tokens, row))
        return [r for _, r in kept]

    @staticmethod
    def _tokens(row: dict[str, Any]) -> set[str]:
        """Extract a token set from the candidate payload — used for dedup."""
        payload = row.get("payload", {}) or {}
        parts: list[str] = []
        # Main freeform text.
        text = payload.get("text")
        if isinstance(text, str):
            parts.append(text)
        # Tool names (order-independent token contribution).
        tool_calls = payload.get("tool_calls") or []
        if isinstance(tool_calls, list):
            for tc in tool_calls:
                if isinstance(tc, dict):
                    name = tc.get("name")
                    if isinstance(name, str):
                        parts.append(name)
        # Merge and tokenise — lower-case, letters/digits/CJK only.
        blob = " ".join(parts).lower()
        return set(_WORD_RE.findall(blob))

    @staticmethod
    def _jaccard(a: set[str], b: set[str]) -> float:
        if not a and not b:
            return 1.0
        if not a or not b:
            return 0.0
        inter = len(a & b)
        union = len(a | b)
        return inter / union if union else 0.0
