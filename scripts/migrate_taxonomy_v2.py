"""One-off migration: v1 → v2 taxonomy on the ``skills`` collection.

What this does
--------------
For every document in the ``skills`` collection (regardless of
``is_latest``) we do **two** things:

1. Rewrite ``category`` from a v1 value to a v2 canonical value, using the
   alias table::

      backend_dev     → backend
      frontend_dev    → frontend
      business_flow   → backend
      troubleshooting → backend  (see point 2 for the side-effect)

2. Stamp a ``skill_type`` field if missing:

   * If the old ``category`` was ``troubleshooting`` → skill_type becomes
     ``troubleshooting`` (the action facet captures the original intent).
   * Otherwise → ``how_to`` (the v2 default).

We also fix up the ``history.skills_history`` / ``skill_versions`` mirror
collection so older snapshots stay readable by the canonical enum.

This script is **idempotent**: running it twice is a no-op on already-
migrated documents (both fields are checked before mutating).

Safety rails
------------
* Runs in dry-run mode by default; pass ``--apply`` to actually write.
* Prints a summary line per collection with updated / skipped counts.
* Does NOT bump ``version`` or emit ``skill_updated`` events — this is a
  pure schema migration, not a content edit. Downstream daemons will see
  the skills unchanged by virtue of identical ``version`` / ``updated_at``.

Usage
-----
::

    uv run python scripts/migrate_taxonomy_v2.py --apply

or, to just see what would change::

    uv run python scripts/migrate_taxonomy_v2.py
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Any

# Allow running as ``python scripts/migrate_taxonomy_v2.py`` without
# installing the package (mirrors scripts/poc_kimi_embedding.py).
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from skillsfactory.container import get_container  # noqa: E402
from skillsfactory.logging_setup import get_logger  # noqa: E402
from skillsfactory.models.common import SkillType, canonical_category  # noqa: E402

log = get_logger(__name__)


# Collections that host per-version skill documents. The primary live
# collection is ``skills``; everything else is historical.
_COLLECTIONS = ("skills", "skill_versions")


async def _migrate_collection(
    coll: Any, *, apply: bool
) -> tuple[int, int, int]:
    """Scan one collection; return (updated, already_v2, skipped_missing)."""
    updated = 0
    already_v2 = 0
    missing = 0

    cursor = coll.find({})
    async for doc in cursor:
        raw_category = doc.get("category")
        if not raw_category:
            missing += 1
            continue

        canonical = canonical_category(str(raw_category))
        needs_category_rewrite = (
            canonical is not None and str(canonical.value) != str(raw_category)
        )
        needs_skill_type_stamp = "skill_type" not in doc or not doc.get("skill_type")

        if not needs_category_rewrite and not needs_skill_type_stamp:
            already_v2 += 1
            continue

        patch: dict[str, Any] = {}
        if needs_category_rewrite and canonical is not None:
            patch["category"] = canonical.value
        if needs_skill_type_stamp:
            # Preserve the v1 "troubleshooting" meaning as the action facet.
            patch["skill_type"] = (
                SkillType.troubleshooting.value
                if str(raw_category) == "troubleshooting"
                else SkillType.how_to.value
            )

        log.info(
            "migrate.plan",
            skill_id=doc.get("skill_id") or doc.get("_id"),
            old_category=raw_category,
            patch=patch,
        )

        if apply:
            await coll.update_one({"_id": doc["_id"]}, {"$set": patch})
        updated += 1

    return updated, already_v2, missing


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Actually write changes (default is dry-run).",
    )
    args = parser.parse_args()

    container = get_container()
    await container.mongo.connect()
    try:
        print(f"{'APPLY' if args.apply else 'DRY-RUN'} — taxonomy v1→v2 migration")
        grand_updated = 0
        for name in _COLLECTIONS:
            coll = container.mongo.collection(name)
            updated, same, missing = await _migrate_collection(coll, apply=args.apply)
            print(
                f"  [{name:<16}] updated={updated:<5} already_v2={same:<5} "
                f"missing_category={missing}"
            )
            grand_updated += updated

        if not args.apply:
            print("\nDry-run complete. Re-run with --apply to commit.")
        else:
            print(f"\nDone. {grand_updated} documents updated.")
    finally:
        await container.mongo.close()
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
