"""Evaluator (value_judge) — rule-first snapshot scoring with LLM fallback.

Entry points:
    * :class:`Evaluator`   — high-level facade (fire from ingestion / worker).
    * :class:`RuleEngine`  — pure-function rule evaluation (no IO).
    * :class:`EvalReport`  — result schema (re-exported from models.eval).

Rule semantics are declared in ``config/value_judge.yaml``. The YAML is the
single source of truth for *weights, thresholds, and signals*; this module is
the single source of truth for *how each signal type is computed*.
"""
from __future__ import annotations

from skillsfactory.core.evaluator.engine import RuleEngine
from skillsfactory.core.evaluator.service import Evaluator
from skillsfactory.models.eval import (
    CandidatePoolEntry,
    DimensionScore,
    EvalReport,
    SignalHit,
)

__all__ = [
    "Evaluator",
    "RuleEngine",
    "EvalReport",
    "DimensionScore",
    "SignalHit",
    "CandidatePoolEntry",
]
