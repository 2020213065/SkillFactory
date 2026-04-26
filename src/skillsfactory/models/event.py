"""Event stream model — SDK → Trigger Engine pipe.

Events are written by the SDK (via ``POST /v1/events``) and consumed by the
Trigger Engine (Step 7). Raw event documents live in the ``events`` collection
with a 1h TTL; anything interesting is promoted into ``candidate_pool`` /
``skills`` before expiry.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from skillsfactory.models.common import TriggerType, utc_now


class EventIngestRequest(BaseModel):
    """Body posted by SDK.report_event."""

    session_id: str = Field(..., min_length=1, max_length=128)
    event_type: TriggerType
    agent_id: str | None = Field(default=None, max_length=128)
    payload: dict[str, Any] = Field(default_factory=dict)

    model_config = ConfigDict(use_enum_values=True)


class EventIngestResponse(BaseModel):
    accepted: bool
    event_id: str


class Event(BaseModel):
    """Stored event document. TTL-cleaned after 1h."""

    event_id: str
    session_id: str
    trigger_type: TriggerType          # column keeps the API name ``event_type``
    agent_id: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)

    model_config = ConfigDict(use_enum_values=True)

    def to_mongo(self) -> dict[str, Any]:
        d = self.model_dump(mode="python")
        d["_id"] = d.pop("event_id")
        return d

    @classmethod
    def from_mongo(cls, doc: dict[str, Any]) -> "Event":
        payload = dict(doc)
        payload["event_id"] = payload.pop("_id")
        return cls.model_validate(payload)
