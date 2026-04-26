"""Trigger Engine + Creator Agent pipeline (Step 7).

The Trigger Engine watches ``candidate_pool`` for enough same-cluster
snapshots, then hands each cluster to the Creator Agent to materialise into
a brand-new Skill document.

Public entry point:

    engine = TriggerEngine(container)
    report = await engine.run_once()

``run_once`` is idempotent and safe to call from a cron job or the
``/v1/admin/trigger/run`` endpoint.
"""
from skillsfactory.core.trigger.clusterer import Cluster, Clusterer
from skillsfactory.core.trigger.creator import CreatorAgent, CreatorDraft
from skillsfactory.core.trigger.engine import TriggerEngine, TriggerRunReport

__all__ = [
    "Cluster",
    "Clusterer",
    "CreatorAgent",
    "CreatorDraft",
    "TriggerEngine",
    "TriggerRunReport",
]
