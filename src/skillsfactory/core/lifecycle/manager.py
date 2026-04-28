"""LifecycleManager — single entry point that wires the five daemons.

The scheduler, size monitor, archiver, dedup inspector, constraint
digest and git archiver all live in the same package, but they share a
common lifecycle (start with the container, stop on shutdown) and a
common event bus (``skill_updated`` is fired by ``SkillService`` after
every successful write).

This module is what :class:`skillsfactory.container.Container` holds a
reference to — it's the only object other code needs to know about
when it comes to the lifecycle subsystem.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from skillsfactory.container import Container
from skillsfactory.core.lifecycle.archiver import Archiver
from skillsfactory.core.lifecycle.constraint_digest import ConstraintDigest
from skillsfactory.core.lifecycle.dedup_inspector import DedupInspector
from skillsfactory.core.lifecycle.git_archiver import GitArchiver
from skillsfactory.core.lifecycle.scheduler import LifecycleScheduler
from skillsfactory.core.lifecycle.size_monitor import SizeMonitor
from skillsfactory.core.lifecycle.updater import UpdaterAgent
from skillsfactory.logging_setup import get_logger

log = get_logger(__name__)

SKILL_UPDATED_EVENT = "skill_updated"


@dataclass
class LifecycleManager:
    """Composite wiring the six lifecycle daemons + their scheduler."""

    container: Container
    scheduler: LifecycleScheduler = field(default_factory=LifecycleScheduler)
    size_monitor: SizeMonitor = field(init=False)
    dedup_inspector: DedupInspector = field(init=False)
    archiver: Archiver = field(init=False)
    constraint_digest: ConstraintDigest = field(init=False)
    git_archiver: GitArchiver = field(init=False)
    updater: UpdaterAgent = field(init=False)
    _started: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        c = self.container
        self.size_monitor = SizeMonitor(c)
        self.dedup_inspector = DedupInspector(c)
        self.archiver = Archiver(c)
        self.constraint_digest = ConstraintDigest(c)
        self.git_archiver = GitArchiver(c)
        self.updater = UpdaterAgent(c)

    # -- lifecycle ----------------------------------------------------------

    async def start(self) -> None:
        if self._started:
            return

        cfg = self.container.settings.lifecycle or {}

        # Cron jobs -------------------------------------------------------
        dedup_cfg = cfg.get("dedup_inspector") or {}
        if self.dedup_inspector.enabled and dedup_cfg.get("cron"):
            self.scheduler.add_cron(
                "dedup_inspector", str(dedup_cfg["cron"]), self.dedup_inspector.run_once
            )

        archiver_cfg = cfg.get("archiver") or {}
        if self.archiver.enabled and archiver_cfg.get("cron"):
            self.scheduler.add_cron(
                "archiver", str(archiver_cfg["cron"]), self.archiver.run_once
            )

        digest_cfg = cfg.get("constraint_digest") or {}
        if self.constraint_digest.enabled and digest_cfg.get("cron"):
            self.scheduler.add_cron(
                "constraint_digest",
                str(digest_cfg["cron"]),
                self.constraint_digest.run_once,
            )

        updater_cfg = cfg.get("updater") or {}
        if self.updater.enabled and updater_cfg.get("cron"):
            self.scheduler.add_cron(
                "updater",
                str(updater_cfg["cron"]),
                self.updater.run_once,
            )

        # Event-driven daemons -------------------------------------------
        if self.size_monitor.enabled:
            self.scheduler.on(SKILL_UPDATED_EVENT, self.size_monitor.on_skill_updated)
        if self.git_archiver.enabled:
            self.scheduler.on(SKILL_UPDATED_EVENT, self.git_archiver.on_skill_updated)

        await self.scheduler.start()
        self._started = True
        log.info("lifecycle.manager_started")

    async def stop(self) -> None:
        if not self._started:
            return
        await self.scheduler.stop()
        self._started = False
        log.info("lifecycle.manager_stopped")

    # -- manual trigger -----------------------------------------------------

    async def run_daemon(self, name: str) -> dict[str, Any]:
        """Manually invoke a daemon by name. Used by the admin endpoint."""
        name = name.strip().lower()
        if name == "size_monitor":
            return await self.size_monitor.run_once()
        if name == "dedup_inspector":
            return await self.dedup_inspector.run_once()
        if name == "archiver":
            return await self.archiver.run_once()
        if name == "constraint_digest":
            return await self.constraint_digest.run_once()
        if name == "git_archiver":
            return await self.git_archiver.run_once()
        if name == "updater":
            return await self.updater.run_once()
        raise ValueError(f"unknown daemon: {name!r}")

    async def emit_skill_updated(self, skill_id: str) -> None:
        """Helper used by :class:`SkillService` after every write."""
        await self.scheduler.emit(SKILL_UPDATED_EVENT, {"skill_id": skill_id})
