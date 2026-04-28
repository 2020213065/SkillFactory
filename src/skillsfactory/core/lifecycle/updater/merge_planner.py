"""MergePlanner — pick a winner and synthesise the merged content.

Round-2 wires the real Kimi call, sharing the HTTP pattern with
:mod:`split_planner` and :mod:`skillsfactory.core.trigger.creator`. The
planner receives the pre-chosen winner / loser (selection is the agent's
job, see :meth:`~skillsfactory.core.lifecycle.updater.agent.UpdaterAgent._pick_winner`)
and only fills in the *content* of the merged skill. The merged skill
keeps the winner's ``skill_id``, inherits the winner's ``category``, and
must never be empty — any anomaly raises :class:`PlannerUnavailable`.
"""
from __future__ import annotations

import json
import re
from typing import Any, Awaitable, Callable

import httpx

from skillsfactory.config import Settings, get_settings, resolve_llm_credentials
from skillsfactory.core.lifecycle.updater.plans import (
    MergePlan,
    PlanValidationError,
)
from skillsfactory.core.lifecycle.updater.split_planner import PlannerUnavailable
from skillsfactory.logging_setup import get_logger
from skillsfactory.models import Skill
from skillsfactory.models.common import SkillCategory, SkillType

log = get_logger(__name__)

OverrideFn = Callable[[Skill, Skill, dict], Awaitable[MergePlan]]


_SYSTEM_PROMPT = (
    "你是 SkillsFactory 的 Skill 合并器。"
    "用户会提交两份高度相似的 SKILL.md（winner 与 loser）以及它们的去重分数，"
    "你的任务是把两者合并成一份更完整、去重、可执行的 winner 新内容，"
    "不要丢失 loser 独有的关键步骤或约束。必须严格输出一个 JSON 对象"
    "（不要 Markdown 代码块、不要解释），结构如下："
    '{"name": string, "description": string, "tags": string[], "body": string}。'
    "要求："
    "- name：英文小写短横线，3~40 字符，优先沿用 winner.name；若 loser.name 更合适可替换。"
    "- description：一句话中文，8~180 字，综合两者适用场景。"
    "- tags：3~6 个小写英文标签，合并去重。"
    "- body：完整 SKILL.md，Markdown，必须含 '## Steps'；"
    "  融合两份内容，去掉重复步骤，把 loser 独有信息并入合适的小节；"
    "  至少 100 字符。"
    "只输出 JSON。"
)


class MergePlanner:
    def __init__(
        self,
        *,
        settings: Settings | None = None,
        api_key: str | None = None,
        api_base: str | None = None,
        model: str = "moonshot-v1-32k",
        timeout: float = 45.0,
        max_tokens: int = 3000,
    ) -> None:
        s = settings or get_settings()
        default_base, default_key = resolve_llm_credentials(
            s.llm, legacy_key=s.kimi_api_key or ""
        )
        self._api_key = api_key if api_key is not None else default_key
        self._api_base = (api_base or default_base or "").rstrip("/")
        self._model = model
        self._timeout = timeout
        self._max_tokens = max_tokens
        self._override: OverrideFn | None = None

    # -- test hook ---------------------------------------------------------

    def bind_override(self, fn: OverrideFn | None) -> None:
        self._override = fn

    # -- public API --------------------------------------------------------

    async def plan(
        self, winner: Skill, loser: Skill, report: dict
    ) -> MergePlan:
        """Build a validated :class:`MergePlan`."""
        if self._override is not None:
            plan = await self._override(winner, loser, report)
        else:
            plan = await self._call_llm(winner, loser, report)
        plan.validate()
        return plan

    # -- real LLM path -----------------------------------------------------

    async def _call_llm(
        self, winner: Skill, loser: Skill, report: dict
    ) -> MergePlan:
        if not self._api_key:
            log.info(
                "merge_planner.no_api_key",
                winner_id=winner.skill_id,
                loser_id=loser.skill_id,
            )
            raise PlannerUnavailable("llm api key not configured")
        if not self._api_base:
            log.info(
                "merge_planner.no_api_base",
                winner_id=winner.skill_id,
                loser_id=loser.skill_id,
            )
            raise PlannerUnavailable("llm api base not configured")

        user_payload = self._serialise_pair(winner, loser, report)
        body = {
            "model": self._model,
            "max_tokens": self._max_tokens,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_payload},
            ],
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self._api_base}/chat/completions"

        try:
            async with httpx.AsyncClient(timeout=self._timeout) as cli:
                resp = await cli.post(url, headers=headers, json=body)
        except Exception as e:  # noqa: BLE001
            log.warning("merge_planner.http_exception", error=str(e))
            raise PlannerUnavailable(f"http error: {e}") from e

        if resp.status_code >= 400:
            log.warning(
                "merge_planner.http_error",
                status=resp.status_code,
                body=resp.text[:200],
            )
            raise PlannerUnavailable(f"http {resp.status_code}")

        try:
            data = resp.json()
            raw = (
                data.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
            )
        except Exception as e:  # noqa: BLE001
            raise PlannerUnavailable(f"bad response shape: {e}") from e

        parsed = _extract_json(raw)
        if parsed is None:
            log.warning("merge_planner.json_parse_failed", raw=raw[:200])
            raise PlannerUnavailable("could not parse JSON response")

        try:
            return self._build_plan(winner, loser, report, parsed)
        except PlanValidationError:
            raise
        except (KeyError, ValueError, TypeError) as e:
            raise PlannerUnavailable(f"response schema invalid: {e}") from e

    # -- helpers -----------------------------------------------------------

    @staticmethod
    def _serialise_pair(winner: Skill, loser: Skill, report: dict) -> str:
        view = {
            "dedup_score": report.get("score"),
            "threshold": report.get("threshold"),
            "winner": {
                "skill_id": winner.skill_id,
                "name": winner.name,
                "description": winner.description,
                "category": str(winner.category),
                "skill_type": str(winner.skill_type),
                "tags": list(winner.tags),
                "version": winner.version,
                "skill_md": winner.skill_md,
            },
            "loser": {
                "skill_id": loser.skill_id,
                "name": loser.name,
                "description": loser.description,
                "category": str(loser.category),
                "skill_type": str(loser.skill_type),
                "tags": list(loser.tags),
                "version": loser.version,
                "skill_md": loser.skill_md,
            },
        }
        blob = json.dumps(view, ensure_ascii=False)
        # 28k chars hard cap — two skill_md + overhead; Kimi 32k model.
        return blob[:28000]

    def _build_plan(
        self,
        winner: Skill,
        loser: Skill,
        report: dict,
        obj: dict[str, Any],
    ) -> MergePlan:
        category = (
            winner.category
            if isinstance(winner.category, SkillCategory)
            else SkillCategory(winner.category)
        )
        # v2: merged skill inherits the winner's skill_type — prompt never
        # asks the LLM about it, so the final action facet is stable across
        # merges regardless of model drift.
        skill_type = (
            winner.skill_type
            if isinstance(winner.skill_type, SkillType)
            else SkillType(winner.skill_type)
        )

        return MergePlan(
            winner_id=winner.skill_id,
            winner_version=winner.version,
            loser_id=loser.skill_id,
            loser_version=loser.version,
            merged_name=_slugify_name(
                str(obj.get("name", "") or "") or winner.name
            ),
            merged_description=str(obj.get("description", "") or "").strip()[:500],
            merged_tags=_clean_tags(obj.get("tags")),
            merged_skill_md=str(obj.get("body", "") or "").strip(),
            merged_category=category,
            merged_skill_type=skill_type,
            report_id=str(report.get("_id") or f"{winner.skill_id}::{loser.skill_id}"),
            reason="merged",
        )


# ------------------------------------------------------- module-private


_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)
_NAME_RE = re.compile(r"[^a-z0-9\-]+")


def _extract_json(raw: str) -> dict[str, Any] | None:
    if not raw:
        return None
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if "\n" in text:
            text = text.split("\n", 1)[1]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = _JSON_BLOCK_RE.search(text)
    if m is None:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def _slugify_name(raw: str) -> str:
    s = (raw or "").strip().lower()
    s = _NAME_RE.sub("-", s).strip("-")
    return s[:40] or "merged"


def _clean_tags(raw: Any) -> list[str]:
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for t in raw:
        if not isinstance(t, str):
            continue
        s = t.strip().lower()[:20]
        if s and s not in out:
            out.append(s)
        if len(out) >= 6:
            break
    return out
