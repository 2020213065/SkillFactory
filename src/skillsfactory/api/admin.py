"""Operational/admin endpoints.

These are intentionally unauthenticated in Step 3 — M4 (production
hardening) will add auth & RBAC. For now they're only meant for local dev
and internal ops.
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

from skillsfactory.api.schemas import AdminReindexResponse
from skillsfactory.config import get_settings
from skillsfactory.container import get_container
from skillsfactory.core.trigger import TriggerEngine
from skillsfactory.logging_setup import get_logger

log = get_logger(__name__)

router = APIRouter(prefix="/v1/admin", tags=["admin"])


@router.get("/config", summary="Return the effective (non-secret) configuration.")
async def dump_config() -> dict:
    cfg = get_settings()
    return {
        "tenant_id": cfg.tenant_id,
        "server": cfg.server.model_dump(),
        "mongo": {"uri": _redact(cfg.mongo.uri), "db_name": cfg.mongo.db_name},
        "embedding": {
            "provider": cfg.embedding.provider,
            "model": cfg.embedding.model,
            "dim": cfg.embedding.dim,
            "fallback": (
                cfg.embedding.fallback.provider
                if cfg.embedding.fallback is not None
                else None
            ),
        },
        "llm": {
            "provider": cfg.llm.provider,
            "model": cfg.llm.model,
        },
        "faiss": cfg.faiss.model_dump(),
        "categories": [c["id"] for c in cfg.categories],
        "trigger": cfg.trigger,
        "value_judge_enabled": cfg.value_judge.get("enabled", False),
    }


@router.post(
    "/faiss/rebuild",
    response_model=AdminReindexResponse,
    summary="Full Faiss rebuild from Mongo (sync; use sparingly).",
)
async def rebuild_faiss() -> AdminReindexResponse:
    container = get_container()
    if container.faiss is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="faiss store not initialised",
        )
    # TODO(Step 5): scan Mongo is_latest=true, embed descriptions, bulk upsert.
    log.warning("admin.faiss.rebuild.stub")
    return AdminReindexResponse(
        scheduled=False,
        message="rebuild routine will be implemented in Step 5",
    )


@router.get("/stats", summary="Service-level counters (skills, events, usage).")
async def stats() -> dict:
    container = get_container()
    mongo = container.mongo
    if mongo is None or not await mongo.ping():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="mongo unavailable",
        )
    db = mongo.db
    skills = await db[mongo.C_SKILLS].count_documents({"is_latest": True})
    versions = await db[mongo.C_SKILL_VERSIONS].estimated_document_count()
    events = await db[mongo.C_EVENTS].estimated_document_count()
    candidates = await db[mongo.C_CANDIDATES].estimated_document_count()
    faiss_size = container.faiss.size if container.faiss else 0
    return {
        "skills_latest": skills,
        "skill_versions": versions,
        "events_pending": events,
        "candidate_pool": candidates,
        "faiss_vectors": faiss_size,
    }


@router.post(
    "/trigger/run",
    summary="Scan candidate_pool and materialise ready clusters into skills.",
)
async def trigger_run() -> dict:
    """Synchronous trigger run — useful for cron jobs and curl validation.

    Returns a report describing which clusters fired, which skills were
    created, and how many candidate_pool rows were consumed. Idempotent:
    if nothing is ready, the response is an empty report with 200.
    """
    container = get_container()
    if container.mongo is None or not await container.mongo.ping():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="mongo unavailable",
        )
    engine = TriggerEngine(container)
    report = await engine.run_once()
    log.info("admin.trigger.run", **report.to_dict())
    return report.to_dict()


_LIFECYCLE_DAEMONS = {
    "size_monitor",
    "dedup_inspector",
    "archiver",
    "constraint_digest",
    "git_archiver",
    "updater",
}


@router.post(
    "/lifecycle/run",
    summary="Manually invoke one of the five lifecycle daemons.",
)
async def lifecycle_run(name: str) -> dict:
    """Trigger a daemon immediately — handy for smoke tests and cron-less envs.

    Accepts ``name`` as a query parameter; valid values are listed in
    :data:`_LIFECYCLE_DAEMONS`.
    """
    if name not in _LIFECYCLE_DAEMONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"unknown daemon '{name}', expected one of {sorted(_LIFECYCLE_DAEMONS)}",
        )
    container = get_container()
    manager = container.lifecycle_manager
    if manager is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="lifecycle manager not initialised",
        )
    report = await manager.run_daemon(name)
    log.info("admin.lifecycle.run", daemon=name)
    return {"daemon": name, "report": report}


def _redact(uri: str) -> str:
    """Hide credentials in mongo URI when surfaced over the wire."""
    if "@" in uri and "://" in uri:
        scheme, rest = uri.split("://", 1)
        if "@" in rest:
            _, host = rest.split("@", 1)
            return f"{scheme}://***@{host}"
    return uri
