"""Event ingestion endpoint (SDK.report_event entry point).

The SDK buffers events locally and pushes them here. Each event is
immediately evaluated by :class:`Evaluator` (value_judge) and the resulting
verdict is written back on the event document. ``candidate`` verdicts are
parked in ``candidate_pool`` for the Trigger Engine / Creator to pick up.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, BackgroundTasks, HTTPException, status

from skillsfactory.api.schemas import EventIngestRequest, EventIngestResponse
from skillsfactory.container import get_container
from skillsfactory.core.evaluator import Evaluator
from skillsfactory.logging_setup import get_logger

log = get_logger(__name__)

router = APIRouter(prefix="/v1/events", tags=["events"])


async def _evaluate_and_update(event_id: str, payload: dict, agent_id: str | None) -> None:
    """Run value_judge off the hot path and annotate the event document."""
    container = get_container()
    mongo = container.mongo
    if mongo is None:
        return
    try:
        evaluator = Evaluator(mongo=mongo)
        report = await evaluator.evaluate(
            payload, snapshot_id=event_id, persist_candidate=True
        )
        await mongo.collection(mongo.C_EVENTS).update_one(
            {"_id": event_id},
            {
                "$set": {
                    "eval_verdict": report.verdict,
                    "eval_score": report.total_score,
                    "eval_category": report.category_guess,
                    "eval_llm_used": report.llm_fallback_used,
                    "eval_at": datetime.now(timezone.utc),
                }
            },
        )
        log.info(
            "events.evaluated",
            event_id=event_id,
            agent_id=agent_id,
            verdict=report.verdict,
            score=report.total_score,
        )
    except Exception as e:  # noqa: BLE001 - never kill the background task
        log.warning("events.evaluate_failed", event_id=event_id, err=str(e))


@router.post(
    "",
    response_model=EventIngestResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Ingest a conversation event from the SDK.",
)
async def ingest_event(
    req: EventIngestRequest, background: BackgroundTasks
) -> EventIngestResponse:
    container = get_container()
    mongo = container.mongo
    if mongo is None or not await mongo.ping():
        # Mongo unavailable: fail fast so the SDK retries / buffers locally.
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="event store unavailable",
        )

    event_id = str(uuid.uuid4())
    doc = {
        "_id": event_id,
        "session_id": req.session_id,
        "trigger_type": req.event_type,  # keyed as trigger_type to match index
        "agent_id": req.agent_id,
        "payload": req.payload,
        "created_at": datetime.now(timezone.utc),
    }
    try:
        await mongo.collection(mongo.C_EVENTS).insert_one(doc)
    except Exception as e:  # pragma: no cover - defensive
        log.warning("events.ingest.insert_failed", err=str(e))
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="failed to persist event",
        ) from e

    # Fire-and-forget evaluation. The ack is returned immediately so the SDK
    # is not blocked on LLM latency.
    background.add_task(_evaluate_and_update, event_id, req.payload, req.agent_id)

    log.info(
        "events.ingested",
        event_id=event_id,
        session_id=req.session_id,
        type=req.event_type,
    )
    return EventIngestResponse(accepted=True, event_id=event_id)
