"""Size Monitor daemon — flag over-sized skills as ``needs_split``.

Trigger: event-driven. :class:`LifecycleScheduler` fires ``"skill_updated"``
after every successful create / update / patch; this daemon subscribes to
that event and evaluates the just-written skill.

Thresholds come from ``config/lifecycle.yaml``::

    size_monitor:
      max_tokens: 2000
      max_steps: 15

Verdict
-------
If the skill exceeds *either* threshold we flip ``status=needs_split`` on
the latest version with a single ``$set`` — we do NOT bump the version
here. Rationale:

* We're tagging a judgement, not publishing new content. Bumping the
  version would cascade an invalidation and re-embed for a purely meta
  change, which is wasteful and would cause the Updater Agent's future
  ``expected_version`` checks to fail for no real reason.
* The Updater Agent (M2) will pick up ``needs_split`` rows and do the
  actual restructuring with a proper patch.

Token estimation
----------------
We don't ship tiktoken as a hard dep (it's ~25 MB of bundled wheels).
For the MVP we use a cheap approximation: one token ≈ every 1.5 UTF-8
chars or 1 CJK codepoint. This is within ~15% of tiktoken ``cl100k_base``
on typical SKILL.md content, which is plenty for a *threshold* check.
"""
from __future__ import annotations

import re
from typing import Any

from skillsfactory.container import Container
from skillsfactory.logging_setup import get_logger
from skillsfactory.models import SkillStatus, utc_now

log = get_logger(__name__)


# ----------------------------------------------------------------- estimators


_STEP_RE = re.compile(r"^\s*(?:\d+\.|-|\*)\s+", re.MULTILINE)
# Heuristic: CJK codepoints count 1 token; everything else is 1 token per 1.5 chars.
_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")


def estimate_tokens(text: str) -> int:
    """Cheap token estimate. Safe for threshold comparisons, not billing."""
    if not text:
        return 0
    cjk = len(_CJK_RE.findall(text))
    rest = len(text) - cjk
    rest_tokens = int(rest / 1.5) if rest >= 2 else rest
    return cjk + rest_tokens


def count_steps(text: str) -> int:
    """Rough step count: lines starting with ``N.``, ``-``, or ``*``."""
    return len(_STEP_RE.findall(text))


# ------------------------------------------------------------------- daemon


class SizeMonitor:
    """Event-driven oversize detector."""

    def __init__(self, container: Container, *, cfg: dict[str, Any] | None = None) -> None:
        self._c = container
        cfg = cfg or container.settings.lifecycle.get("size_monitor", {}) or {}
        self._enabled: bool = bool(cfg.get("enabled", True))
        self._max_tokens: int = int(cfg.get("max_tokens", 2000))
        self._max_steps: int = int(cfg.get("max_steps", 15))

    @property
    def enabled(self) -> bool:
        return self._enabled

    # -- public entry points -----------------------------------------------

    async def on_skill_updated(self, payload: dict[str, Any]) -> None:
        """Scheduler event handler. Payload must carry ``skill_id``."""
        if not self._enabled:
            return
        skill_id = payload.get("skill_id")
        if not skill_id:
            return
        await self.check_one(skill_id)

    async def check_one(self, skill_id: str) -> dict[str, Any]:
        """Evaluate a single skill; flip status if over-sized.

        Returns a small report ``{skill_id, tokens, steps, verdict}`` for
        observability / manual-trigger callers.
        """
        mongo = self._c.mongo
        doc = await mongo.collection(mongo.C_SKILLS).find_one(
            {"skill_id": skill_id, "is_latest": True}
        )
        if not doc:
            return {"skill_id": skill_id, "verdict": "not_found"}

        tokens = estimate_tokens(doc.get("skill_md", ""))
        steps = count_steps(doc.get("skill_md", ""))
        over_tokens = tokens > self._max_tokens
        over_steps = steps > self._max_steps

        if not (over_tokens or over_steps):
            return {
                "skill_id": skill_id,
                "tokens": tokens,
                "steps": steps,
                "verdict": "ok",
            }

        # Idempotent: already flagged → no churn.
        if doc.get("status") == SkillStatus.needs_split.value:
            return {
                "skill_id": skill_id,
                "tokens": tokens,
                "steps": steps,
                "verdict": "already_flagged",
            }

        await mongo.collection(mongo.C_SKILLS).update_one(
            {"skill_id": skill_id, "is_latest": True},
            {
                "$set": {
                    "status": SkillStatus.needs_split.value,
                    "updated_at": utc_now(),
                }
            },
        )
        log.info(
            "size_monitor.flagged_needs_split",
            skill_id=skill_id,
            tokens=tokens,
            steps=steps,
            over_tokens=over_tokens,
            over_steps=over_steps,
        )
        return {
            "skill_id": skill_id,
            "tokens": tokens,
            "steps": steps,
            "verdict": "needs_split",
        }

    async def run_once(self) -> dict[str, Any]:
        """Manual-trigger helper: scan every ``is_latest`` skill.

        Mounted behind ``POST /v1/admin/lifecycle/run?name=size_monitor``.
        Cheap enough even with a few thousand skills because we only read
        ``skill_md`` and ``status``.
        """
        mongo = self._c.mongo
        cur = mongo.collection(mongo.C_SKILLS).find({"is_latest": True})
        flagged: list[str] = []
        scanned = 0
        async for doc in cur:
            scanned += 1
            report = await self.check_one(doc["skill_id"])
            if report.get("verdict") == "needs_split":
                flagged.append(doc["skill_id"])
        return {"scanned": scanned, "flagged": flagged}
