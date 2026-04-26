"""Lightweight asyncio-based cron + event scheduler for lifecycle daemons.

Why not APScheduler?
--------------------
We need *very* little: a handful of cron-style jobs and a pub/sub hook for
event-driven daemons (size_monitor, git_archiver). Dragging APScheduler in
just for that bloats the dep tree and its background thread model doesn't
mesh cleanly with the rest of the service's pure-asyncio layout.

Cron parsing is deliberately a minimal subset — enough for the five
schedules declared in ``config/lifecycle.yaml``:

* ``"0 2 * * 0"``   every Sunday 02:00 UTC (dedup_inspector)
* ``"0 3 * * *"``   every day 03:00 UTC (archiver)
* ``"0 4 * * *"``   every day 04:00 UTC (constraint_digest)

Supported fields::

    <minute> <hour> <day_of_month> <month> <day_of_week>

Each field is either ``*`` or a single integer (MVP). Comma-lists and
step values can be added later if we ever need them — until then,
keep-it-simple beats clever.
"""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

from skillsfactory.logging_setup import get_logger

log = get_logger(__name__)


CronJob = Callable[[], Awaitable[Any]]
EventHandler = Callable[[dict[str, Any]], Awaitable[Any]]


# ------------------------------------------------------------------- cron parse


@dataclass(frozen=True)
class CronExpr:
    """Parsed cron expression. ``None`` means wildcard (``*``)."""

    minute: int | None
    hour: int | None
    dom: int | None   # day-of-month
    month: int | None
    dow: int | None   # day-of-week (0=Sun ... 6=Sat)

    @classmethod
    def parse(cls, expr: str) -> "CronExpr":
        parts = expr.strip().split()
        if len(parts) != 5:
            raise ValueError(
                f"cron expression must have 5 fields, got {len(parts)}: {expr!r}"
            )

        def _one(field_name: str, raw: str, lo: int, hi: int) -> int | None:
            if raw == "*":
                return None
            try:
                val = int(raw)
            except ValueError as e:
                raise ValueError(
                    f"cron field {field_name!r} must be int or '*', got {raw!r}"
                ) from e
            if not (lo <= val <= hi):
                raise ValueError(
                    f"cron field {field_name!r} out of range [{lo},{hi}]: {val}"
                )
            return val

        return cls(
            minute=_one("minute", parts[0], 0, 59),
            hour=_one("hour", parts[1], 0, 23),
            dom=_one("dom", parts[2], 1, 31),
            month=_one("month", parts[3], 1, 12),
            dow=_one("dow", parts[4], 0, 6),
        )

    def matches(self, now: datetime) -> bool:
        """Does the given moment (second-truncated) match this expression?"""
        # Python weekday(): Monday=0 .. Sunday=6. Cron dow: Sunday=0 .. Saturday=6.
        cron_dow = (now.weekday() + 1) % 7
        if self.minute is not None and now.minute != self.minute:
            return False
        if self.hour is not None and now.hour != self.hour:
            return False
        if self.dom is not None and now.day != self.dom:
            return False
        if self.month is not None and now.month != self.month:
            return False
        if self.dow is not None and cron_dow != self.dow:
            return False
        return True


# ----------------------------------------------------------------- scheduler


@dataclass
class _CronEntry:
    name: str
    expr: CronExpr
    job: CronJob
    last_fired_minute: str | None = None  # "YYYY-MM-DD HH:MM" dedup key


@dataclass
class LifecycleScheduler:
    """Runs cron jobs in a single background task and dispatches events.

    Usage::

        sched = LifecycleScheduler()
        sched.add_cron("archiver", "0 3 * * *", archiver.run)
        sched.on("skill_updated", size_monitor.on_skill_updated)
        await sched.start()
        ...
        await sched.stop()

    Jobs that raise are logged and swallowed — one buggy daemon must not
    take the scheduler down.
    """

    tick_seconds: float = 30.0
    _cron: list[_CronEntry] = field(default_factory=list)
    _events: dict[str, list[EventHandler]] = field(default_factory=dict)
    _task: asyncio.Task | None = None
    _stopping: asyncio.Event = field(default_factory=asyncio.Event)

    # -- registration -------------------------------------------------------

    def add_cron(self, name: str, expr: str, job: CronJob) -> None:
        self._cron.append(_CronEntry(name=name, expr=CronExpr.parse(expr), job=job))
        log.info("scheduler.cron_registered", name=name, cron_expr=expr)

    def on(self, event: str, handler: EventHandler) -> None:
        self._events.setdefault(event, []).append(handler)
        log.info(
            "scheduler.event_registered",
            event_name=event,
            handler=handler.__qualname__,
        )

    # -- lifecycle ----------------------------------------------------------

    async def start(self) -> None:
        if self._task is not None:
            return
        self._stopping.clear()
        self._task = asyncio.create_task(self._loop(), name="lifecycle-scheduler")
        log.info("scheduler.started", cron_jobs=len(self._cron), tick=self.tick_seconds)

    async def stop(self) -> None:
        if self._task is None:
            return
        self._stopping.set()
        self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            pass
        self._task = None
        log.info("scheduler.stopped")

    # -- event dispatch -----------------------------------------------------

    async def emit(self, event: str, payload: dict[str, Any] | None = None) -> None:
        """Dispatch an event to all registered handlers, in parallel.

        Handlers run concurrently but we gather errors so that a broken
        handler cannot silently swallow the others' results.
        """
        handlers = list(self._events.get(event, []))
        if not handlers:
            return
        data = payload or {}
        results = await asyncio.gather(
            *(self._safe_call(h, data, label=f"event:{event}") for h in handlers),
            return_exceptions=False,
        )
        del results  # side effects only

    # -- internals ----------------------------------------------------------

    async def _loop(self) -> None:
        try:
            while not self._stopping.is_set():
                await self._tick(datetime.now(timezone.utc))
                try:
                    await asyncio.wait_for(
                        self._stopping.wait(), timeout=self.tick_seconds
                    )
                except asyncio.TimeoutError:
                    pass
        except asyncio.CancelledError:
            raise

    async def _tick(self, now: datetime) -> None:
        minute_key = now.strftime("%Y-%m-%d %H:%M")
        for entry in self._cron:
            if not entry.expr.matches(now):
                continue
            if entry.last_fired_minute == minute_key:
                continue  # already fired within this minute — avoid double-shot
            entry.last_fired_minute = minute_key
            log.info("scheduler.cron_fire", name=entry.name, at=minute_key)
            await self._safe_call(entry.job, None, label=f"cron:{entry.name}")

    async def _safe_call(
        self,
        fn: Callable[..., Awaitable[Any]],
        payload: dict[str, Any] | None,
        *,
        label: str,
    ) -> None:
        try:
            if payload is None:
                await fn()  # type: ignore[call-arg]
            else:
                await fn(payload)  # type: ignore[call-arg]
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            log.warning("scheduler.job_failed", label=label, error=str(e))


# ---------------------------------------------------------------- helpers


def next_match(expr: CronExpr, start: datetime, horizon_minutes: int = 24 * 60) -> datetime | None:
    """Find the next datetime (minute-precision) that matches ``expr``.

    Exposed for tests and ops diagnostics; the scheduler itself just
    sweeps once per tick and trusts dedup.
    """
    cur = (start.replace(second=0, microsecond=0) + timedelta(minutes=1))
    for _ in range(horizon_minutes):
        if expr.matches(cur):
            return cur
        cur += timedelta(minutes=1)
    return None
