"""Signal executors for value_judge.

Each function consumes ``(signal_cfg: dict, snapshot: dict)`` and returns a
:class:`SignalHit`. Signal executors are deliberately kept pure: they do no IO
and never raise on "no match" — an unmet signal is a ``matched=False`` with
``score=0.0``.

Supported signal types (keyed by ``signal_cfg["type"]``):

* ``count``           — count an array field, threshold-mapped to weight.
* ``regex_any``       — OR of regex patterns against concatenated text.
* ``regex_none``      — *penalty* signal: matching **deducts** from its score.
* ``keyword_any``     — substring OR check (case-insensitive).
* ``unique_count``    — distinct values along a jmespath-like list field.
* ``category_match``  — guesses a :class:`SkillCategory` from keyword hits.
"""
from __future__ import annotations

import re
from typing import Any, Callable

from skillsfactory.models.common import SkillCategory
from skillsfactory.models.eval import SignalHit

# ---------------------------------------------------------------------------
# Snapshot helpers
# ---------------------------------------------------------------------------


def _get_path(obj: Any, path: str) -> Any:
    """Very small dotted-path resolver.

    Supports ``a.b.c`` and a single ``[]`` step at the end meaning
    *"flatten one level"* (e.g. ``snapshot.tool_calls[].name`` →
    ``[call.name for call in snapshot.tool_calls]``).

    Returns ``None`` if any intermediate key is missing — callers must
    tolerate ``None``.
    """
    if path is None:
        return None

    flatten_tail = False
    head, sep, tail = path.partition("[]")
    if sep:
        flatten_tail = True
        path = head
        tail_field = tail.lstrip(".")  # e.g. "name"
    else:
        tail_field = ""

    cur: Any = obj
    for part in path.split("."):
        if part == "" or part == "snapshot":
            # allow both "snapshot.xxx" and "xxx" — snapshot is the root arg.
            continue
        if isinstance(cur, dict):
            cur = cur.get(part)
        else:
            return None
        if cur is None:
            return None

    if flatten_tail and isinstance(cur, list):
        if tail_field:
            out: list[Any] = []
            for item in cur:
                if isinstance(item, dict) and tail_field in item:
                    out.append(item[tail_field])
            return out
        return list(cur)

    return cur


def _flatten_text(snapshot: dict[str, Any]) -> str:
    """Gather user-visible text fields so regex/keyword signals have something
    meaningful to match. We intentionally DON'T just ``json.dumps(snapshot)``
    — that would trigger false positives on key names and punctuation."""
    parts: list[str] = []

    def _walk(v: Any) -> None:
        if isinstance(v, str):
            parts.append(v)
        elif isinstance(v, dict):
            for vv in v.values():
                _walk(vv)
        elif isinstance(v, list):
            for vv in v:
                _walk(vv)

    _walk(snapshot)
    return "\n".join(parts)


def _threshold_score(
    value: int, thresholds: list[int], weight: float
) -> float:
    """Map an integer ``value`` to a score in ``[0, weight]`` using
    ``thresholds = [t1, t2, t3]`` → ``[weight/3, 2*weight/3, weight]``.

    Below ``t1`` scores 0; at/above ``t3`` scores the full weight.
    """
    if not thresholds:
        return 0.0
    steps = len(thresholds)
    step = weight / steps
    earned = 0.0
    for t in thresholds:
        if value >= t:
            earned += step
        else:
            break
    return round(earned, 4)


# ---------------------------------------------------------------------------
# Signal executors — signature: (signal_cfg, snapshot, *, weight) -> SignalHit
# ---------------------------------------------------------------------------


def _s_count(cfg: dict, snap: dict, *, weight: float) -> SignalHit:
    field = cfg.get("field", "")
    arr = _get_path(snap, field) or []
    if not isinstance(arr, list):
        arr = []
    n = len(arr)
    thresholds = cfg.get("thresholds", [])
    score = _threshold_score(n, thresholds, weight)
    return SignalHit(
        name=cfg["name"],
        score=score,
        matched=score > 0,
        detail=f"{field}: {n} items (thresholds={thresholds})",
    )


def _s_regex_any(cfg: dict, snap: dict, *, weight: float) -> SignalHit:
    text = _flatten_text(snap)
    patterns: list[str] = cfg.get("patterns", [])
    sig_score = float(cfg.get("score", weight))
    for p in patterns:
        if re.search(p, text):
            return SignalHit(
                name=cfg["name"],
                score=min(sig_score, weight),
                matched=True,
                detail=f"pattern hit: {p!r}",
            )
    return SignalHit(
        name=cfg["name"],
        score=0.0,
        matched=False,
        detail="no pattern matched",
    )


def _s_regex_none(cfg: dict, snap: dict, *, weight: float) -> SignalHit:
    """Penalty signal — matching ANY pattern means we score 0."""
    text = _flatten_text(snap)
    patterns: list[str] = cfg.get("patterns", [])
    sig_score = float(cfg.get("score", weight))
    for p in patterns:
        m = re.search(p, text)
        if m:
            return SignalHit(
                name=cfg["name"],
                score=0.0,
                matched=False,
                detail=f"penalised: matched forbidden pattern {p!r} → {m.group(0)!r}",
            )
    return SignalHit(
        name=cfg["name"],
        score=min(sig_score, weight),
        matched=True,
        detail="no forbidden pattern matched",
    )


def _s_keyword_any(cfg: dict, snap: dict, *, weight: float) -> SignalHit:
    text = _flatten_text(snap).lower()
    keywords: list[str] = [k.lower() for k in cfg.get("keywords", [])]
    sig_score = float(cfg.get("score", weight))
    for kw in keywords:
        if kw and kw in text:
            return SignalHit(
                name=cfg["name"],
                score=min(sig_score, weight),
                matched=True,
                detail=f"keyword hit: {kw!r}",
            )
    return SignalHit(
        name=cfg["name"],
        score=0.0,
        matched=False,
        detail="no keyword matched",
    )


def _s_unique_count(cfg: dict, snap: dict, *, weight: float) -> SignalHit:
    field = cfg.get("field", "")
    vals = _get_path(snap, field) or []
    if not isinstance(vals, list):
        vals = []
    distinct = len({v for v in vals if v is not None})
    thresholds = cfg.get("thresholds", [])
    score = _threshold_score(distinct, thresholds, weight)
    return SignalHit(
        name=cfg["name"],
        score=score,
        matched=score > 0,
        detail=f"{field}: {distinct} distinct (thresholds={thresholds})",
    )


def _s_category_match(
    cfg: dict,
    snap: dict,
    *,
    weight: float,
    categories: list[dict[str, Any]] | None = None,
) -> SignalHit:
    """Try to guess a :class:`SkillCategory` via keyword hits.

    Also returns a category guess via the ``detail`` field with the prefix
    ``"category="``. :class:`RuleEngine` parses this to fill
    ``EvalReport.category_guess``.
    """
    text = _flatten_text(snap).lower()
    cats = categories or []
    best: tuple[int, str | None] = (0, None)
    for c in cats:
        cid = c.get("id")
        kws: list[str] = [k.lower() for k in c.get("keywords", [])]
        hits = sum(1 for kw in kws if kw and kw in text)
        if hits > best[0]:
            best = (hits, cid)

    hits, cid = best
    required = bool(cfg.get("required", True))
    sig_score = float(cfg.get("score", weight))
    if cid is None or hits == 0:
        return SignalHit(
            name=cfg["name"],
            score=0.0,
            matched=not required,
            detail="no category keyword matched",
        )
    return SignalHit(
        name=cfg["name"],
        score=min(sig_score, weight),
        matched=True,
        detail=f"category={cid} (hits={hits})",
    )


# ---------------------------------------------------------------------------
# Dispatch table
# ---------------------------------------------------------------------------


SignalFn = Callable[..., SignalHit]

SIGNAL_REGISTRY: dict[str, SignalFn] = {
    "count": _s_count,
    "regex_any": _s_regex_any,
    "regex_none": _s_regex_none,
    "keyword_any": _s_keyword_any,
    "unique_count": _s_unique_count,
    "category_match": _s_category_match,
}


def run_signal(
    cfg: dict[str, Any],
    snapshot: dict[str, Any],
    *,
    weight: float,
    categories: list[dict[str, Any]] | None = None,
) -> SignalHit:
    stype = cfg.get("type")
    fn = SIGNAL_REGISTRY.get(stype or "")
    if fn is None:
        return SignalHit(
            name=cfg.get("name", "<unknown>"),
            score=0.0,
            matched=False,
            detail=f"unsupported signal type: {stype!r}",
        )
    if stype == "category_match":
        return fn(cfg, snapshot, weight=weight, categories=categories)
    return fn(cfg, snapshot, weight=weight)


# Expose the category guess parser for the engine.
_CATEGORY_PREFIX = "category="


def extract_category_guess(hit: SignalHit) -> SkillCategory | None:
    if not hit.matched or not hit.detail:
        return None
    for token in hit.detail.split():
        if token.startswith(_CATEGORY_PREFIX):
            raw = token[len(_CATEGORY_PREFIX) :].rstrip(",)")
            try:
                return SkillCategory(raw)
            except ValueError:
                return None
    return None
