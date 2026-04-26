"""Constraint Digest daemon — compact accumulated constraints into SKILL.md.

Daily cron (``0 4 * * *``). For each skill that has constraints with
``digested=false``, we:

1. Collect the undigested constraint texts (deduplicated, preserving
   insertion order).
2. Find or create a ``## Constraints`` section in ``skill_md`` and append
   the new bullets beneath it.
3. Publish the new content through :meth:`SkillService.patch` so the
   version chain stays intact.
4. Mark those constraints ``digested=true`` on the fresh latest version.

We lean on the regular patch pipeline (fuzzy matcher + optimistic lock +
history mirror) rather than reinvent it. The only twist is that
``SkillService.patch`` normally resets ``constraints`` from the previous
version — that's fine for the **external_constraint** semantics, but we
need to flip the flag on the *new* latest version AFTER the patch, which
we do with a single ``$set`` right below.
"""
from __future__ import annotations

from typing import Any

from skillsfactory.container import Container
from skillsfactory.core.lifecycle.service import (
    OptimisticLockError,
    SkillFuzzyPatchError,
    SkillService,
)
from skillsfactory.logging_setup import get_logger
from skillsfactory.models import SkillPatchRequest, utc_now

log = get_logger(__name__)


_SECTION_HEADING = "## Constraints"


class ConstraintDigest:
    """Scheduled Constraint → SKILL.md compactor."""

    def __init__(
        self,
        container: Container,
        *,
        cfg: dict[str, Any] | None = None,
        service: SkillService | None = None,
    ) -> None:
        self._c = container
        self._svc = service or SkillService(container)
        cfg = cfg or container.settings.lifecycle.get("constraint_digest", {}) or {}
        self._enabled: bool = bool(cfg.get("enabled", True))
        self._max_per_skill: int = int(cfg.get("max_per_skill", 20))

    @property
    def enabled(self) -> bool:
        return self._enabled

    async def run_once(self) -> dict[str, Any]:
        if not self._enabled:
            return {"digested": [], "skipped": "disabled"}

        mongo = self._c.mongo
        cur = mongo.collection(mongo.C_SKILLS).find(
            {"is_latest": True, "constraints.digested": False}
        )
        digested: list[dict[str, Any]] = []
        failed: list[dict[str, Any]] = []

        async for doc in cur:
            try:
                result = await self._digest_one(doc)
            except (OptimisticLockError, SkillFuzzyPatchError) as e:
                failed.append({"skill_id": doc["skill_id"], "error": str(e)})
                log.warning(
                    "constraint_digest.patch_failed",
                    skill_id=doc["skill_id"],
                    error=str(e),
                )
                continue
            if result:
                digested.append(result)

        log.info(
            "constraint_digest.done",
            digested_count=len(digested),
            failed_count=len(failed),
        )
        return {"digested": digested, "failed": failed}

    # -- internals ----------------------------------------------------------

    async def _digest_one(self, doc: dict[str, Any]) -> dict[str, Any] | None:
        """Compact the undigested constraints for a single skill."""
        skill_id = doc["skill_id"]
        version = int(doc["version"])
        skill_md = doc.get("skill_md", "") or ""

        constraints = doc.get("constraints") or []
        undigested = [c for c in constraints if not c.get("digested")]
        if not undigested:
            return None

        # Dedup against existing bullets AND within the incoming batch.
        existing_bullets = _collect_existing_bullets(skill_md)
        seen: set[str] = set(existing_bullets)
        fresh_texts: list[str] = []
        for c in undigested[: self._max_per_skill]:
            text = (c.get("text") or "").strip()
            if not text or text in seen:
                continue
            seen.add(text)
            fresh_texts.append(text)

        if not fresh_texts:
            # Nothing new to merge — just mark the batch digested.
            await self._mark_digested(skill_id, version)
            return {"skill_id": skill_id, "merged": 0, "version": version}

        old_text, new_text = _build_patch(skill_md, fresh_texts)

        patch_req = SkillPatchRequest(
            expected_version=version,
            patches=[{"old_text": old_text, "new_text": new_text}],
        )
        updated = await self._svc.patch(
            skill_id, patch_req, created_by="constraint_digest"
        )
        await self._mark_digested(skill_id, updated.version)
        log.info(
            "constraint_digest.merged",
            skill_id=skill_id,
            merged=len(fresh_texts),
            new_version=updated.version,
        )
        return {
            "skill_id": skill_id,
            "merged": len(fresh_texts),
            "version": updated.version,
        }

    async def _mark_digested(self, skill_id: str, version: int) -> None:
        """Flip ``digested=true`` on every constraint of the latest version."""
        mongo = self._c.mongo
        now = utc_now()
        # We update by version (not is_latest) to avoid an accidental race
        # with a concurrent patch that bumped us again.
        await mongo.collection(mongo.C_SKILLS).update_one(
            {"skill_id": skill_id, "version": version},
            {
                "$set": {
                    "constraints.$[].digested": True,
                    "updated_at": now,
                }
            },
        )


# ----------------------------------------------------------------- helpers


def _collect_existing_bullets(skill_md: str) -> list[str]:
    """Extract current ``- `` bullets under the ``## Constraints`` section.

    We stop at the next top-level ``##`` heading so bullets from other
    sections don't leak into the dedup set.
    """
    if _SECTION_HEADING not in skill_md:
        return []
    body = skill_md.split(_SECTION_HEADING, 1)[1]
    bullets: list[str] = []
    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("## ") or stripped.startswith("# "):
            break  # next section — stop
        if stripped.startswith("- "):
            bullets.append(stripped[2:].strip())
    return bullets


def _build_patch(skill_md: str, fresh_texts: list[str]) -> tuple[str, str]:
    """Return ``(old_text, new_text)`` for a fuzzy-patch that appends bullets.

    Two cases:
    * Section exists → target its heading + immediate following newline
      and prepend new bullets right after the heading. We use the
      heading line itself as the anchor (unique enough in practice) and
      splice the bullets underneath.
    * Section missing → append a new section at EOF.
    """
    bullets = "\n".join(f"- {t}" for t in fresh_texts)
    if _SECTION_HEADING in skill_md:
        anchor = _SECTION_HEADING
        # Attach under the existing heading, leaving one blank line below.
        return anchor, f"{anchor}\n\n{bullets}"

    # Section absent — append a minimal trailing anchor we know exists:
    # the final ~40 chars of skill_md, so the fuzzy matcher locks in
    # cleanly. Fall back to the whole document if it's short.
    tail = skill_md[-80:] if len(skill_md) > 80 else skill_md
    new_section = f"\n\n{_SECTION_HEADING}\n\n{bullets}\n"
    return tail, tail + new_section
