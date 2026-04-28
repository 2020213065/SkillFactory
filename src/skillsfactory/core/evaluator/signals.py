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
* ``type_match``      — (v2) guesses a :class:`SkillType` from keyword hits.
* ``tag_overlap``     — (v2) Jaccard-ish overlap of snapshot tags vs. a ref set.
"""
from __future__ import annotations

import re
from typing import Any, Callable

from skillsfactory.models.common import (
    SkillCategory,
    SkillType,
    canonical_category,
)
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
# v2 signal executors — skill_type + tag overlap
# ---------------------------------------------------------------------------


# Keyword bank used by ``type_match``. Kept in code (not YAML) so operators
# don't need to touch the rule-engine config when we add a new SkillType.
# All keywords lower-case; match is case-insensitive substring.
_TYPE_KEYWORDS: dict[SkillType, tuple[str, ...]] = {
    SkillType.troubleshooting: (
        "排查", "报错", "修复", "定位", "故障", "异常",
        "debug", "troubleshoot", "root cause", "error",
    ),
    SkillType.best_practice: (
        "最佳实践", "规范", "约定", "建议", "经验",
        "best practice", "convention", "guideline",
    ),
    SkillType.reference: (
        "参考", "手册", "文档", "速查", "清单",
        "reference", "cheatsheet", "manual", "spec",
    ),
    # how_to is the default — we match it only when there's an explicit
    # step/tutorial cue; otherwise the engine leaves skill_type as default.
    SkillType.how_to: (
        "步骤", "流程", "操作", "教程", "如何",
        "how to", "tutorial", "walkthrough", "guide",
    ),
}


def _s_type_match(
    cfg: dict, snap: dict, *, weight: float
) -> SignalHit:
    """Guess a :class:`SkillType` from text cues.

    The hit's ``detail`` carries ``skill_type=<value>`` so the engine can
    hydrate :pyattr:`EvalReport.skill_type_guess`. Unlike ``category_match``
    we fall back to ``how_to`` with a zero score (not a full score) when
    nothing matches — this tells downstream planners "no strong signal,
    use the default" without inflating the dimension score.
    """
    text = _flatten_text(snap).lower()
    sig_score = float(cfg.get("score", weight))

    best: tuple[int, SkillType | None] = (0, None)
    for st, kws in _TYPE_KEYWORDS.items():
        hits = sum(1 for kw in kws if kw and kw in text)
        # Winner must strictly beat the running best to avoid lexicographic
        # noise between ties.
        if hits > best[0]:
            best = (hits, st)

    hits, guessed = best
    if guessed is None or hits == 0:
        return SignalHit(
            name=cfg["name"],
            score=0.0,
            matched=False,
            detail="no skill_type keyword matched",
        )
    return SignalHit(
        name=cfg["name"],
        score=min(sig_score, weight),
        matched=True,
        detail=f"skill_type={guessed.value} (hits={hits})",
    )


def _s_tag_overlap(
    cfg: dict, snap: dict, *, weight: float
) -> SignalHit:
    """Score the overlap between snapshot tags and an optional reference list.

    ``cfg`` keys:
      * ``field`` — dotted path to the snapshot tag list
        (default ``"snapshot.tags"``). Value may be ``list[str]`` or ``None``.
      * ``ref_field`` — dotted path to the reference tag list, e.g.
        ``"snapshot.query_tags"`` or ``"snapshot.skill.tags"``. If missing
        or empty, the signal returns ``matched=False`` / score 0 so absent
        telemetry doesn't artificially boost scores.
      * ``score`` — optional explicit full-score; defaults to ``weight``.

    Overlap = ``|snap_tags ∩ ref_tags| / max(1, |ref_tags|)`` clamped to
    ``[0, 1]`` and multiplied by ``score``. Chosen over Jaccard because the
    reference (query) is the natural denominator in our retrieval rerank.
    """
    sig_score = float(cfg.get("score", weight))
    snap_field = cfg.get("field", "snapshot.tags")
    ref_field = cfg.get("ref_field", "snapshot.query_tags")

    snap_tags = _get_path(snap, snap_field) or []
    ref_tags = _get_path(snap, ref_field) or []
    if not isinstance(snap_tags, list):
        snap_tags = []
    if not isinstance(ref_tags, list):
        ref_tags = []

    snap_set = {str(t).strip().lower() for t in snap_tags if t}
    ref_set = {str(t).strip().lower() for t in ref_tags if t}

    if not ref_set:
        return SignalHit(
            name=cfg["name"],
            score=0.0,
            matched=False,
            detail="no reference tags to compare against",
        )
    if not snap_set:
        return SignalHit(
            name=cfg["name"],
            score=0.0,
            matched=False,
            detail="no snapshot tags",
        )

    ratio = len(snap_set & ref_set) / len(ref_set)
    score = round(min(weight, sig_score * max(0.0, min(1.0, ratio))), 4)
    return SignalHit(
        name=cfg["name"],
        score=score,
        matched=score > 0,
        detail=(
            f"overlap={ratio:.2f} "
            f"(snap={sorted(snap_set)}, ref={sorted(ref_set)})"
        ),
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
    "type_match": _s_type_match,
    "tag_overlap": _s_tag_overlap,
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
_SKILL_TYPE_PREFIX = "skill_type="


def extract_category_guess(hit: SignalHit) -> SkillCategory | None:
    if not hit.matched or not hit.detail:
        return None
    for token in hit.detail.split():
        if token.startswith(_CATEGORY_PREFIX):
            raw = token[len(_CATEGORY_PREFIX) :].rstrip(",)")
            # Normalise deprecated values (e.g. "business_flow") to the
            # canonical v2 category — keeps EvalReport.category_guess
            # speaking the same language as freshly-written skills.
            canonical = canonical_category(raw)
            if canonical is not None:
                return canonical
            try:
                return SkillCategory(raw)
            except ValueError:
                return None
    return None


def extract_skill_type_guess(hit: SignalHit) -> SkillType | None:
    """Mirror of :func:`extract_category_guess` for the v2 ``type_match`` signal."""
    if not hit.matched or not hit.detail:
        return None
    for token in hit.detail.split():
        if token.startswith(_SKILL_TYPE_PREFIX):
            raw = token[len(_SKILL_TYPE_PREFIX) :].rstrip(",)")
            try:
                return SkillType(raw)
            except ValueError:
                return None
    return None
