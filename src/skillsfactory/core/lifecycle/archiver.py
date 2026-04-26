"""Archiver daemon — retire skills that stopped earning their keep.

Daily cron (``0 3 * * *``). A skill flips to :attr:`SkillStatus.archived`
when *either* condition holds:

* **Unused**: ``usage.last_used_at`` older than ``unused_days`` (or the
  skill has never been used AND its ``created_at`` is older than
  ``unused_days``). This catches skills that the Creator Agent dumped
  into the catalog but no caller ever found useful.
* **Failing**: ``call_count ≥ min_calls`` and ``success_rate < min_success_rate``.
  We only trust success_rate once we have enough samples — otherwise a
  single failed call on a brand-new skill would retire it.

Archiving is a metadata flip: we ``$set`` ``status=archived`` and remove
the skill's vector from Faiss so the retriever stops surfacing it. We
keep the Mongo doc around — ``skill_redirects`` still resolves it, and
history is preserved in ``skill_versions``.
"""
from __future__ import annotations

from datetime import timedelta
from typing import Any

from skillsfactory.container import Container
from skillsfactory.logging_setup import get_logger
from skillsfactory.models import SkillStatus, utc_now

log = get_logger(__name__)


class Archiver:
    """Scheduled low-usage / low-quality retirement."""

    def __init__(self, container: Container, *, cfg: dict[str, Any] | None = None) -> None:
        self._c = container
        cfg = cfg or container.settings.lifecycle.get("archiver", {}) or {}
        self._enabled: bool = bool(cfg.get("enabled", True))
        self._unused_days: int = int(cfg.get("unused_days", 30))
        self._min_success_rate: float = float(cfg.get("min_success_rate", 0.3))
        # Don't punish brand-new skills for a single flaky run.
        self._min_calls_for_quality: int = int(cfg.get("min_calls_for_quality", 5))

    @property
    def enabled(self) -> bool:
        return self._enabled

    async def run_once(self) -> dict[str, Any]:
        if not self._enabled:
            return {"archived": [], "skipped": "disabled"}

        mongo = self._c.mongo
        now = utc_now()
        cutoff = now - timedelta(days=self._unused_days)

        cur = mongo.collection(mongo.C_SKILLS).find(
            {"is_latest": True, "status": SkillStatus.active.value}
        )

        archived: list[dict[str, Any]] = []
        async for doc in cur:
            verdict = self._verdict(doc, cutoff)
            if verdict is None:
                continue
            sid = doc["skill_id"]
            await mongo.collection(mongo.C_SKILLS).update_one(
                {"skill_id": sid, "is_latest": True},
                {
                    "$set": {
                        "status": SkillStatus.archived.value,
                        "updated_at": now,
                    }
                },
            )
            # Best-effort: remove from Faiss so the retriever stops surfacing it.
            if self._c.faiss is not None:
                try:
                    await self._c.faiss.remove(sid)
                except Exception as e:  # noqa: BLE001
                    log.warning("archiver.faiss_remove_failed", skill_id=sid, error=str(e))

            archived.append({"skill_id": sid, "reason": verdict})
            log.info("archiver.archived", skill_id=sid, reason=verdict)

        log.info("archiver.done", archived_count=len(archived))
        return {
            "archived": archived,
            "unused_days": self._unused_days,
            "min_success_rate": self._min_success_rate,
        }

    # -- policy -------------------------------------------------------------

    def _verdict(self, doc: dict[str, Any], cutoff) -> str | None:
        usage = doc.get("usage") or {}
        calls = int(usage.get("call_count", 0) or 0)
        succ = int(usage.get("success_count", 0) or 0)
        last_used = usage.get("last_used_at")
        reference_time = last_used or doc.get("created_at")

        # Compare only if we have a reference point.
        if reference_time is not None and _before(reference_time, cutoff):
            return f"unused_for_{self._unused_days}d"

        if calls >= self._min_calls_for_quality:
            rate = succ / calls
            if rate < self._min_success_rate:
                return f"low_success_rate_{rate:.2f}"

        return None


def _before(moment, cutoff) -> bool:
    """Return ``moment < cutoff`` tolerating mixed tz-naive / tz-aware datetimes."""
    if moment is None:
        return False
    try:
        return moment < cutoff
    except TypeError:
        # One is tz-aware and the other is naive. Strip tzinfo on both for
        # comparison — Mongo stores UTC either way, so this is safe enough.
        m = moment.replace(tzinfo=None) if getattr(moment, "tzinfo", None) else moment
        c = cutoff.replace(tzinfo=None) if getattr(cutoff, "tzinfo", None) else cutoff
        return m < c
