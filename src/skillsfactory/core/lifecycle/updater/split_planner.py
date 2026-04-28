"""SplitPlanner — produce a :class:`SplitPlan` for an oversize skill.

Round-2 wires the real Kimi (OpenAI-compatible) ``chat/completions`` call.
The design mirrors :mod:`skillsfactory.core.trigger.creator` so operators
only need to keep one HTTP pattern in their head:

* JSON-only response enforced by the system prompt + post-parse ``_extract_json``
* no code-block fences, no prose, no trailing commentary
* validation failures raise :class:`PlannerUnavailable` (caught by the
  agent as ``skipped: planner_unavailable``) — we refuse a templated
  fallback for Split because the ripple effects of a bad structural
  split are much worse than leaving the parent ``needs_split`` for
  another day.

Tests can still short-circuit this module via :meth:`bind_override` (see
``tests/test_step9_updater_skeleton.py``); the real HTTP path has its
own coverage in ``tests/test_step9_updater_llm.py``.
"""
from __future__ import annotations

import json
import re
from typing import Any, Awaitable, Callable

import httpx

from skillsfactory.config import Settings, get_settings, resolve_llm_credentials
from skillsfactory.core.lifecycle.updater.plans import (
    ChildSkillDraft,
    PlanValidationError,
    SplitPlan,
)
from skillsfactory.logging_setup import get_logger
from skillsfactory.models import Skill
from skillsfactory.models.common import SkillCategory, SkillType

log = get_logger(__name__)

OverrideFn = Callable[[Skill], Awaitable[SplitPlan]]


class PlannerUnavailable(RuntimeError):
    """Raised when the LLM can't be reached or returned junk.

    The agent catches this and skips the skill for this run — no fallback
    template is produced because per our round-0 decision, Split/Merge
    are too structurally sensitive to hand-roll without the model.
    """


# ------------------------------------------------------------------ prompt


_SYSTEM_PROMPT = (
    "你是 SkillsFactory 的 Skill 拆分器。"
    "用户会提交一份过大的 SKILL.md（超过 2000 tokens 或 15 步），"
    "你的任务是把它拆成 2~5 个独立、可单独执行的子 skill，使每个子 skill "
    "聚焦一个子能力。必须严格输出一个 JSON 对象（不要 Markdown 代码块、"
    "不要解释），结构如下："
    '{"children": [{"name": string, "description": string, '
    '"tags": string[], "body": string}, ...]}。'
    "每个子 skill 要求："
    "- name：英文小写短横线（仅 a-z / 0-9 / -），3~40 字符，与父 skill "
    "前缀相近便于溯源。"
    "- description：一句话中文，8~180 字，说明适用场景与输出。"
    "- tags：3~6 个小写英文标签。"
    "- body：完整的 SKILL.md 正文（Markdown，必须含 '## Steps' 小节），"
    "  至少 100 字符；步骤之间保持原文顺序。"
    "只输出 JSON。"
)


# ---------------------------------------------------------------- planner


class SplitPlanner:
    """Stateless planner — one call per oversize parent."""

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
        """Inject (or clear) a fake LLM response for tests."""
        self._override = fn

    # -- public API --------------------------------------------------------

    async def plan(self, parent: Skill) -> SplitPlan:
        """Return a validated :class:`SplitPlan` for ``parent``.

        Raises :class:`PlannerUnavailable` if the LLM can't produce a
        usable plan; raises :class:`PlanValidationError` if validation
        fails on an otherwise-parsed plan (agent treats both as skip).
        """
        if self._override is not None:
            plan = await self._override(parent)
        else:
            plan = await self._call_llm(parent)
        plan.validate()
        return plan

    # -- real LLM path -----------------------------------------------------

    async def _call_llm(self, parent: Skill) -> SplitPlan:
        if not self._api_key:
            log.info("split_planner.no_api_key", skill_id=parent.skill_id)
            raise PlannerUnavailable("llm api key not configured")
        if not self._api_base:
            log.info("split_planner.no_api_base", skill_id=parent.skill_id)
            raise PlannerUnavailable("llm api base not configured")

        user_payload = self._serialise_parent(parent)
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
            log.warning("split_planner.http_exception", error=str(e))
            raise PlannerUnavailable(f"http error: {e}") from e

        if resp.status_code >= 400:
            log.warning(
                "split_planner.http_error",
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
        except Exception as e:  # noqa: BLE001 — bad payload shape
            raise PlannerUnavailable(f"bad response shape: {e}") from e

        parsed = _extract_json(raw)
        if parsed is None:
            log.warning("split_planner.json_parse_failed", raw=raw[:200])
            raise PlannerUnavailable("could not parse JSON response")

        try:
            return self._build_plan(parent, parsed)
        except PlanValidationError:
            raise
        except (KeyError, ValueError, TypeError) as e:
            # Planner output is close but not quite schema-compliant. Treat
            # as unavailable rather than asking the agent to retry — the
            # prompt is deterministic enough that a schema miss almost
            # certainly repeats.
            raise PlannerUnavailable(f"response schema invalid: {e}") from e

    # -- helpers -----------------------------------------------------------

    @staticmethod
    def _serialise_parent(parent: Skill) -> str:
        """Compact view of the parent fed to the LLM — caps length to stay in budget."""
        view = {
            "skill_id": parent.skill_id,
            "name": parent.name,
            "description": parent.description,
            "category": str(parent.category),
            "skill_type": str(parent.skill_type),
            "tags": list(parent.tags),
            "version": parent.version,
            "skill_md": parent.skill_md,
        }
        blob = json.dumps(view, ensure_ascii=False)
        # Kimi 32k context — be conservative but keep room for the
        # response. 24k chars is ~6~8k Chinese tokens.
        return blob[:24000]

    def _build_plan(self, parent: Skill, obj: dict[str, Any]) -> SplitPlan:
        raw_children = obj.get("children")
        if not isinstance(raw_children, list):
            raise ValueError("'children' must be a list")

        parent_category = (
            parent.category
            if isinstance(parent.category, SkillCategory)
            else SkillCategory(parent.category)
        )
        # v2: children inherit the parent's skill_type — the prompt never
        # asks the LLM about it to keep structural splits deterministic and
        # avoid the 4-value enum drifting across child boundaries.
        parent_skill_type = (
            parent.skill_type
            if isinstance(parent.skill_type, SkillType)
            else SkillType(parent.skill_type)
        )

        drafts: list[ChildSkillDraft] = []
        for i, entry in enumerate(raw_children):
            if not isinstance(entry, dict):
                raise ValueError(f"children[{i}] must be a mapping")
            drafts.append(
                ChildSkillDraft(
                    name=_slugify_name(str(entry.get("name", "") or "")),
                    description=str(entry.get("description", "") or "").strip()[:500],
                    category=parent_category,  # inherit; prompt doesn't pick
                    skill_type=parent_skill_type,  # inherit; prompt doesn't pick
                    tags=_clean_tags(entry.get("tags")),
                    skill_md=str(entry.get("body", "") or "").strip(),
                )
            )

        return SplitPlan(
            parent_skill_id=parent.skill_id,
            parent_version=parent.version,
            children=drafts,
            reason="split_from_oversize",
        )


# ------------------------------------------------------- module-private


_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)
_NAME_RE = re.compile(r"[^a-z0-9\-]+")


def _extract_json(raw: str) -> dict[str, Any] | None:
    """Best-effort JSON extraction — tolerate stray ``` fences."""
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
    return s[:40] or "child"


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
