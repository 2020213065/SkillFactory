"""End-to-end tests for the Evaluator (engine + service).

We exercise three realistic snapshot scenarios against the real
``config/value_judge.yaml``:

1. **immediate**: k8s/docker troubleshooting with 10 tool calls, clear I/O,
   abstract keywords → full score on multiple dimensions.
2. **discard**: short, PII-laden payload → penalty from ``no_hardcoded_user_info``
   and no category match → sub-threshold.
3. **gray_zone → needs_llm → LLM fallback**: score lands in [3.5, 4.5]; we
   inject a fake LLM client that returns ``candidate`` and verify the report
   reflects it.

Candidate-pool writes are exercised via a minimal fake Mongo store.
"""
from __future__ import annotations

from typing import Any

import pytest

from skillsfactory.config import get_settings
from skillsfactory.core.evaluator import Evaluator, RuleEngine
from skillsfactory.core.evaluator.service import LLMFallback
from skillsfactory.models.common import EvalVerdict


# ---------------------------------------------------------------------------
# Helpers: realistic snapshots
# ---------------------------------------------------------------------------


def _snap_high_value() -> dict[str, Any]:
    """~8.5 points: plenty of tool diversity + clear I/O + devops keywords."""
    return {
        "text": (
            "解决 docker 容器在 k8s 上 CrashLoopBackOff：\n"
            "输入：kubectl logs pod-xxx\n"
            "输出：OOMKilled, exit 137\n"
            "部署方案，批量修复\n"
        ),
        "tool_calls": [
            {"name": "kubectl"},
            {"name": "docker"},
            {"name": "shell"},
            {"name": "grep"},
            {"name": "curl"},
            {"name": "git"},
            {"name": "vim"},
            {"name": "tail"},
            {"name": "awk"},
            {"name": "netstat"},
        ],
    }


def _snap_discard() -> dict[str, Any]:
    """Should fall well under discard threshold (no category, phone PII)."""
    return {
        "text": "随便聊几句，联系 13812345678",
        "tool_calls": [],
    }


def _snap_gray_zone() -> dict[str, Any]:
    """Tuned so the total lands inside ``llm_fallback.gray_zone`` (~[3.5,4.5]).

    Got there by trial: 3 tool calls (+1.0 reprod) + no I/O regex (+0) +
    no PII (+1.5 generality) + no abstract (+0) + unique_count 2 steps
    earned on 3 distinct (+1.333 tool_completeness) + no category (0).
    Total ≈ 3.83 → inside [3.5, 4.5].
    """
    return {
        "text": "尝试了几次，没啥现成方案",
        "tool_calls": [
            {"name": "shell"},
            {"name": "curl"},
            {"name": "grep"},
        ],
    }


# ---------------------------------------------------------------------------
# Fake collaborators
# ---------------------------------------------------------------------------


class _FakeColl:
    def __init__(self) -> None:
        self.docs: dict[str, dict] = {}

    async def update_one(self, flt: dict, update: dict, upsert: bool = False) -> None:
        _id = flt["_id"]
        if _id in self.docs:
            self.docs[_id].update(update.get("$set", {}))
        elif upsert:
            d = dict(update.get("$set", {}))
            d["_id"] = _id
            self.docs[_id] = d


class _FakeMongo:
    C_CANDIDATES = "candidate_pool"

    def __init__(self) -> None:
        self._cols: dict[str, _FakeColl] = {}

    def collection(self, name: str) -> _FakeColl:
        return self._cols.setdefault(name, _FakeColl())


class _StubLLM(LLMFallback):
    """Forces a deterministic verdict without touching the network."""

    def __init__(self, verdict: EvalVerdict | None) -> None:  # noqa: D401 - simple stub
        self._verdict = verdict
        self.calls: list[dict] = []

    async def judge(self, snapshot: dict) -> EvalVerdict | None:  # type: ignore[override]
        self.calls.append(snapshot)
        return self._verdict


# ---------------------------------------------------------------------------
# Rule-engine level
# ---------------------------------------------------------------------------


def _engine() -> RuleEngine:
    s = get_settings()
    return RuleEngine(s.value_judge, categories=s.categories)


def test_high_value_snapshot_verdict_immediate() -> None:
    eng = _engine()
    r = eng.score(_snap_high_value(), snapshot_id="s1")
    assert r.total_score >= 7.0
    assert r.verdict == EvalVerdict.immediate.value
    assert r.category_guess == "devops"


def test_discard_snapshot_penalised_below_threshold() -> None:
    eng = _engine()
    r = eng.score(_snap_discard(), snapshot_id="s2")
    assert r.total_score < 4.0
    # Penalty signal must have fired (matched=False on no_hardcoded_user_info)
    generality = next(d for d in r.dimensions if d.name == "generality")
    pii_hit = next(s for s in generality.signals if s.name == "no_hardcoded_user_info")
    assert not pii_hit.matched
    assert r.verdict == EvalVerdict.discard.value


def test_gray_zone_triggers_needs_llm() -> None:
    eng = _engine()
    r = eng.score(_snap_gray_zone(), snapshot_id="s3")
    assert 3.5 <= r.total_score < 4.5
    assert r.verdict == EvalVerdict.needs_llm.value
    # Rule verdict is stashed for the service layer to see.
    assert r.llm_fallback_verdict is not None


# ---------------------------------------------------------------------------
# Service level (async) — uses BackgroundTasks path in tests/test_step6_api.py
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_service_no_llm_still_returns_rule_verdict() -> None:
    """If LLM is unavailable, we must still produce a sane verdict."""
    evaluator = Evaluator(mongo=None, llm=_StubLLM(verdict=None))
    report = await evaluator.evaluate(
        _snap_gray_zone(), snapshot_id="g1", persist_candidate=False
    )
    # LLM returned None → rule fallback verdict kicks in.
    assert not report.llm_fallback_used
    # The rule verdict in the gray zone is `discard` or `candidate`; must NOT
    # stay stuck on `needs_llm`.
    assert report.verdict != EvalVerdict.needs_llm.value


@pytest.mark.asyncio
async def test_service_llm_overrides_to_candidate() -> None:
    stub = _StubLLM(verdict=EvalVerdict.candidate)
    evaluator = Evaluator(mongo=None, llm=stub)
    report = await evaluator.evaluate(
        _snap_gray_zone(), snapshot_id="g2", persist_candidate=False
    )
    assert report.llm_fallback_used is True
    assert report.verdict == EvalVerdict.candidate.value
    assert len(stub.calls) == 1


@pytest.mark.asyncio
async def test_service_writes_candidate_to_pool() -> None:
    mongo = _FakeMongo()
    stub = _StubLLM(verdict=EvalVerdict.candidate)
    evaluator = Evaluator(mongo=mongo, llm=stub)
    report = await evaluator.evaluate(_snap_gray_zone(), snapshot_id="g3")
    assert report.verdict == EvalVerdict.candidate.value
    pool = mongo.collection(mongo.C_CANDIDATES).docs
    assert "g3" in pool
    doc = pool["g3"]
    # Ensure the report and payload made it into the stored entry.
    assert "eval_report" in doc
    assert doc["cluster_id"]  # either a category or "uncategorised"


@pytest.mark.asyncio
async def test_service_immediate_does_not_write_candidate_pool() -> None:
    mongo = _FakeMongo()
    evaluator = Evaluator(mongo=mongo, llm=_StubLLM(verdict=None))
    report = await evaluator.evaluate(
        _snap_high_value(), snapshot_id="g4", persist_candidate=True
    )
    assert report.verdict == EvalVerdict.immediate.value
    assert mongo.collection(mongo.C_CANDIDATES).docs == {}


@pytest.mark.asyncio
async def test_service_discard_does_not_write_candidate_pool() -> None:
    mongo = _FakeMongo()
    evaluator = Evaluator(mongo=mongo, llm=_StubLLM(verdict=None))
    report = await evaluator.evaluate(
        _snap_discard(), snapshot_id="g5", persist_candidate=True
    )
    assert report.verdict == EvalVerdict.discard.value
    assert mongo.collection(mongo.C_CANDIDATES).docs == {}
