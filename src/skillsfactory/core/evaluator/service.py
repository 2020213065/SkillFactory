"""Evaluator service — orchestrates rule scoring, LLM fallback, and persistence.

This sits between the raw event/snapshot input and downstream Creator/Updater
decisions. The public API is one method: :meth:`Evaluator.evaluate`.

Design notes
------------
* **Rule-first, LLM-last.** The RuleEngine covers the happy path; the LLM is
  only invoked when the rule score falls in the gray zone — which is where
  regex/keyword rules are genuinely ambiguous.
* **No hard dependency on LLM availability.** If the LLM client is missing or
  429/5xx, we fall back to the rule verdict and log — the pipeline keeps
  moving.
* **Candidate pool writes are best-effort.** Mongo outages should NOT block
  event ingestion.
"""
from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass
from typing import Any

import httpx

from skillsfactory.config import Settings, get_settings, resolve_llm_credentials
from skillsfactory.core.evaluator.engine import RuleEngine
from skillsfactory.logging_setup import get_logger
from skillsfactory.models.common import EvalVerdict
from skillsfactory.models.eval import CandidatePoolEntry, EvalReport
from skillsfactory.storage.mongo import MongoStore

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# LLM fallback client (Kimi chat/completions, OpenAI-compatible)
# ---------------------------------------------------------------------------


@dataclass
class LLMFallbackConfig:
    api_base: str
    api_key: str
    model: str = "moonshot-v1-8k"
    max_tokens: int = 200
    timeout: float = 10.0


class LLMFallback:
    """Minimal chat client used solely for gray-zone verdicts.

    Returns one of ``EvalVerdict.{discard, candidate, immediate}``. On any
    failure — network, parse, rate limit — returns ``None`` so the caller can
    keep the rule-based verdict."""

    SYSTEM_PROMPT = (
        "你是 SkillsFactory 的经验价值评审员。"
        "输入是一次 Agent 任务的对话快照（JSON）。"
        "只输出一个词作为裁决，三选一："
        "immediate（值得立刻沉淀成技能）、"
        "candidate（放入候选池等待更多同类样本）、"
        "discard（无沉淀价值，丢弃）。"
        "不要输出解释，不要输出额外字符。"
    )

    def __init__(self, cfg: LLMFallbackConfig) -> None:
        self._cfg = cfg

    async def judge(self, snapshot: dict[str, Any]) -> EvalVerdict | None:
        if not self._cfg.api_key:
            return None
        body = {
            "model": self._cfg.model,
            "max_tokens": self._cfg.max_tokens,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": json.dumps(snapshot, ensure_ascii=False)[:4000],
                },
            ],
        }
        headers = {
            "Authorization": f"Bearer {self._cfg.api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self._cfg.api_base.rstrip('/')}/chat/completions"
        try:
            async with httpx.AsyncClient(timeout=self._cfg.timeout) as cli:
                r = await cli.post(url, headers=headers, json=body)
            if r.status_code >= 400:
                log.warning(
                    "evaluator.llm_fallback.http_error",
                    status=r.status_code,
                    body=r.text[:200],
                )
                return None
            data = r.json()
            raw = (
                data.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
                .strip()
                .lower()
            )
            # Tolerate minor variations: "immediate.", "discard\n", etc.
            for v in (EvalVerdict.immediate, EvalVerdict.candidate, EvalVerdict.discard):
                if raw.startswith(v.value):
                    return v
            log.warning("evaluator.llm_fallback.unknown_verdict", raw=raw[:100])
            return None
        except Exception as e:  # noqa: BLE001
            log.warning("evaluator.llm_fallback.exception", error=str(e))
            return None


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------


def _snapshot_id_for(payload: dict[str, Any], *, hint: str | None = None) -> str:
    """Stable id for a snapshot — used as ``_id`` in candidate_pool."""
    if hint:
        return hint
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]


class Evaluator:
    def __init__(
        self,
        settings: Settings | None = None,
        mongo: MongoStore | None = None,
        llm: LLMFallback | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._mongo = mongo
        self._engine = RuleEngine(
            self._settings.value_judge,
            categories=self._settings.categories,
        )
        self._llm = llm or self._build_llm_from_settings()

    # ------------------------------------------------------------------ public

    @property
    def engine(self) -> RuleEngine:
        return self._engine

    async def evaluate(
        self,
        snapshot: dict[str, Any],
        *,
        snapshot_id: str | None = None,
        persist_candidate: bool = True,
    ) -> EvalReport:
        """Score ``snapshot`` and (optionally) park it in candidate_pool.

        Returns the final :class:`EvalReport` — ``verdict`` reflects the
        decision **after** LLM fallback (if any).
        """
        sid = _snapshot_id_for(snapshot, hint=snapshot_id)
        report = self._engine.score(snapshot, snapshot_id=sid)

        if report.verdict == EvalVerdict.needs_llm.value and self._llm is not None:
            llm_verdict = await self._llm.judge(snapshot)
            if llm_verdict is not None:
                report.llm_fallback_used = True
                report.llm_fallback_verdict = llm_verdict.value
                report.verdict = llm_verdict.value
            else:
                # LLM failed — fall back to the rule verdict we stashed earlier.
                rule_verdict = report.llm_fallback_verdict or EvalVerdict.candidate.value
                report.verdict = rule_verdict
                log.info("evaluator.llm_fallback.skipped", snapshot_id=sid)

        # Persist candidate if asked and Mongo is reachable.
        if (
            persist_candidate
            and self._mongo is not None
            and report.verdict == EvalVerdict.candidate.value
        ):
            try:
                await self._park_candidate(sid, snapshot, report)
            except Exception as e:  # noqa: BLE001
                log.warning(
                    "evaluator.candidate_pool.write_failed",
                    snapshot_id=sid,
                    error=str(e),
                )

        log.info(
            "evaluator.evaluated",
            snapshot_id=sid,
            score=report.total_score,
            verdict=report.verdict,
            llm_used=report.llm_fallback_used,
            category=report.category_guess,
        )
        return report

    # --------------------------------------------------------------- internals

    def _build_llm_from_settings(self) -> LLMFallback | None:
        cfg = (self._settings.value_judge or {}).get("llm_fallback", {}) or {}
        model = cfg.get("model") or self._settings.llm.model or "moonshot-v1-8k"
        max_tokens = int(cfg.get("max_tokens", 200))
        api_base, api_key = resolve_llm_credentials(
            self._settings.llm, legacy_key=self._settings.kimi_api_key or ""
        )
        if not api_key or not api_base:
            return None
        return LLMFallback(
            LLMFallbackConfig(
                api_base=api_base,
                api_key=api_key,
                model=model,
                max_tokens=max_tokens,
            )
        )

    async def _park_candidate(
        self, sid: str, snapshot: dict[str, Any], report: EvalReport
    ) -> None:
        assert self._mongo is not None
        cluster_id = report.category_guess or "uncategorised"
        entry = CandidatePoolEntry(
            candidate_id=sid,
            cluster_id=str(cluster_id),
            embedding_id=f"pending:{sid}",  # filled by a later embed pass
            eval_report=report,
            payload=snapshot,
        )
        doc = entry.to_mongo()
        # Upsert — if the same snapshot is re-evaluated, refresh in place.
        await self._mongo.collection(self._mongo.C_CANDIDATES).update_one(
            {"_id": doc["_id"]},
            {"$set": doc},
            upsert=True,
        )
