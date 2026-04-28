"""Pure rule engine for value_judge.

Given a parsed ``value_judge`` YAML block and a snapshot dict, produce an
:class:`EvalReport`. No IO — all callers (Evaluator service, CLI, tests)
drive the engine via an in-memory config.

Verdict logic
-------------
1. Sum signal scores per dimension, clamped to ``dimension.weight``.
2. ``total = sum(dimension.score)``.
3. Apply thresholds (all values are total-score cutoffs):

   * ``total >= immediate``              → ``immediate``
   * ``candidate <= total <  immediate`` → ``candidate``
   * ``total <  discard``                → ``discard``
   * otherwise                           → ``candidate`` (fallback).

4. If the score falls in ``llm_fallback.gray_zone`` the engine *also* marks
   ``verdict = needs_llm`` so the caller can route to LLM fallback before
   persisting. The original rule verdict is kept in
   :pyattr:`EvalReport.llm_fallback_verdict` slot as a hint.
"""
from __future__ import annotations

from typing import Any

from skillsfactory.core.evaluator.signals import (
    extract_category_guess,
    extract_skill_type_guess,
    run_signal,
)
from skillsfactory.models.common import EvalVerdict, SkillCategory, SkillType
from skillsfactory.models.eval import (
    DimensionScore,
    EvalReport,
    SignalHit,
)

DEFAULT_GRAY_ZONE = (3.5, 4.5)


class RuleEngine:
    def __init__(
        self,
        value_judge_cfg: dict[str, Any],
        *,
        categories: list[dict[str, Any]] | None = None,
    ) -> None:
        self._cfg = value_judge_cfg or {}
        self._categories = categories or []
        self._enabled: bool = bool(self._cfg.get("enabled", True))
        self._thresholds: dict[str, float] = self._cfg.get("thresholds", {}) or {}
        self._gray_zone: tuple[float, float] = tuple(
            (self._cfg.get("llm_fallback", {}) or {}).get(
                "gray_zone", list(DEFAULT_GRAY_ZONE)
            )
        )  # type: ignore[assignment]

    # ------------------------------------------------------------------ public

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def max_score(self) -> float:
        """Sum of configured dimension weights."""
        dims = self._cfg.get("dimensions", {}) or {}
        return float(sum(float(d.get("weight", 0)) for d in dims.values()))

    def score(self, snapshot: dict[str, Any], *, snapshot_id: str) -> EvalReport:
        dim_cfgs: dict[str, dict] = self._cfg.get("dimensions", {}) or {}
        dim_scores: list[DimensionScore] = []
        category_guess: SkillCategory | None = None
        skill_type_guess: SkillType | None = None

        for dim_name, dim_cfg in dim_cfgs.items():
            weight = float(dim_cfg.get("weight", 0))
            signals_cfg: list[dict] = dim_cfg.get("signals", []) or []
            hits: list[SignalHit] = []
            dim_total = 0.0
            for sig_cfg in signals_cfg:
                hit = run_signal(
                    sig_cfg,
                    snapshot,
                    weight=weight,
                    categories=self._categories,
                )
                hits.append(hit)
                dim_total += hit.score
                if category_guess is None and sig_cfg.get("type") == "category_match":
                    category_guess = extract_category_guess(hit)
                if skill_type_guess is None and sig_cfg.get("type") == "type_match":
                    skill_type_guess = extract_skill_type_guess(hit)
            dim_total = max(0.0, min(weight, round(dim_total, 4)))
            dim_scores.append(
                DimensionScore(
                    name=dim_name,
                    weight=weight,
                    score=dim_total,
                    signals=hits,
                )
            )

        total = round(sum(d.score for d in dim_scores), 4)
        verdict = self._verdict_for(total)
        needs_llm = self._in_gray_zone(total)
        report = EvalReport(
            snapshot_id=snapshot_id,
            total_score=total,
            max_score=self.max_score,
            verdict=EvalVerdict.needs_llm if needs_llm else verdict,
            category_guess=category_guess,
            skill_type_guess=skill_type_guess,
            dimensions=dim_scores,
            llm_fallback_used=False,
            llm_fallback_verdict=verdict if needs_llm else None,
        )
        return report

    # ----------------------------------------------------------------- helpers

    def _verdict_for(self, total: float) -> EvalVerdict:
        discard = float(self._thresholds.get("discard", 4.0))
        immediate = float(self._thresholds.get("immediate", 7.0))
        candidate = float(self._thresholds.get("candidate", discard))
        if total >= immediate:
            return EvalVerdict.immediate
        if total < discard:
            return EvalVerdict.discard
        if total >= candidate:
            return EvalVerdict.candidate
        return EvalVerdict.candidate

    def _in_gray_zone(self, total: float) -> bool:
        low, high = self._gray_zone
        return float(low) <= total < float(high)
