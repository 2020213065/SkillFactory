"""Creator Agent — turn a cluster of candidate snapshots into a new Skill.

Design
------
The Creator Agent is the first place SkillsFactory *writes a SKILL.md from
nothing*. It consumes a :class:`~skillsfactory.core.trigger.clusterer.Cluster`
and returns a :class:`CreatorDraft` ready to be handed to
:class:`~skillsfactory.core.lifecycle.service.SkillService.create`.

* The LLM (Kimi ``chat/completions``, OpenAI-compatible) is asked for a
  single JSON object with a locked-down schema. Extra fields are ignored;
  missing/invalid fields fall back to the rule-based template below.
* If the LLM is unavailable (no key / HTTP error / parse failure), the
  agent still produces a usable draft from a deterministic template so
  the Trigger Engine keeps moving. Humans can polish it afterwards.
* The category is **not** LLM-chosen — it comes from the cluster id (which
  was seeded by value_judge's ``category_match``). This keeps Creator
  inside the fixed 8-category enum without an extra validation round.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

import httpx

from skillsfactory.config import Settings, get_settings, resolve_llm_credentials
from skillsfactory.core.trigger.clusterer import Cluster
from skillsfactory.logging_setup import get_logger
from skillsfactory.models.common import (
    SkillCategory,
    SkillType,
    canonical_category,
)

log = get_logger(__name__)


# ---------------------------------------------------------------- draft type


@dataclass
class CreatorDraft:
    """Output of :meth:`CreatorAgent.draft` — inputs for ``SkillService.create``."""

    name: str                          # slug-safe: matches ``^[a-z0-9-]+$``
    description: str                   # 8..500 chars
    category: SkillCategory
    skill_type: SkillType              # v2 taxonomy — orthogonal action facet
    tags: list[str]
    skill_md: str                      # >= 20 chars
    source_event_ids: list[str]
    llm_used: bool


# ------------------------------------------------------------- prompt bundle


_SYSTEM_PROMPT = (
    "你是 SkillsFactory 的 Skill 初稿生成器。"
    "你的任务：把若干条同类经验快照合并成一份可被 Agent 直接执行的 SKILL.md。"
    "必须严格输出一个 JSON 对象（不要 Markdown 代码块，不要解释），字段如下："
    '{"name": string, "description": string, "skill_type": string, '
    '"tags": string[], "body": string}。'
    "要求："
    "- name：英文小写短横线风格（仅 a-z / 0-9 / -），3~40 字符，描述技能主干。"
    "- description：一句话中文描述，20~180 字，说明适用场景与输出。"
    "- skill_type：动作维标签，必须从 "
    "[\"how_to\", \"troubleshooting\", \"best_practice\", \"reference\"] "
    "中选一个。how_to=面向操作步骤，troubleshooting=问题排查/修复，"
    "best_practice=规范/约定/建议，reference=速查手册/文档索引。"
    "- tags：3~6 个小写英文标签数组，每个不超过 20 字符。"
    "- body：完整的 SKILL.md 正文，必须包含 '## Steps' 小节和可执行的步骤列表；"
    "  用 Markdown 表达；至少 100 字符。"
    "只输出 JSON。"
)


# --------------------------------------------------------------- agent class


class CreatorAgent:
    """Stateless agent — one call per cluster."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        api_key: str | None = None,
        api_base: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
        max_tokens: int = 1200,
    ) -> None:
        s = settings or get_settings()
        # Resolve from settings.llm by default; explicit overrides win.
        default_base, default_key = resolve_llm_credentials(
            s.llm, legacy_key=s.kimi_api_key or ""
        )
        self._api_key = api_key if api_key is not None else default_key
        self._api_base = (api_base or default_base or "").rstrip("/")
        self._model = model or s.llm.model or "moonshot-v1-8k"
        self._timeout = timeout if timeout is not None else s.llm.timeout_seconds
        self._max_tokens = max_tokens

    # ------------------------------------------------------------------ API

    async def draft(self, cluster: Cluster) -> CreatorDraft:
        """Build a :class:`CreatorDraft` for the given cluster.

        Always returns a valid draft — either LLM-generated and validated,
        or a deterministic fallback built from the cluster payloads.
        """
        category = self._category_of(cluster)
        default_skill_type = self._default_skill_type_for_cluster(cluster)
        payload_text = self._serialise_cluster(cluster)

        llm_draft = await self._try_llm(
            payload_text, category, default_skill_type, cluster
        )
        if llm_draft is not None:
            return llm_draft

        log.info("creator.fallback_template", cluster=cluster.cluster_id)
        return self._fallback(cluster, category, default_skill_type)

    # --------------------------------------------------------------- LLM path

    async def _try_llm(
        self,
        payload_text: str,
        category: SkillCategory,
        default_skill_type: SkillType,
        cluster: Cluster,
    ) -> CreatorDraft | None:
        if not self._api_key or not self._api_base:
            return None
        body = {
            "model": self._model,
            "max_tokens": self._max_tokens,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": payload_text},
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
            if resp.status_code >= 400:
                log.warning(
                    "creator.llm.http_error",
                    status=resp.status_code,
                    body=resp.text[:200],
                )
                return None
            data = resp.json()
            raw = (
                data.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
            )
        except Exception as e:  # noqa: BLE001
            log.warning("creator.llm.exception", error=str(e))
            return None

        parsed = self._extract_json(raw)
        if parsed is None:
            log.warning("creator.llm.json_parse_failed", raw=raw[:200])
            return None

        try:
            return self._validate(
                parsed,
                cluster,
                category,
                default_skill_type=default_skill_type,
                llm_used=True,
            )
        except ValueError as e:
            log.warning("creator.llm.validation_failed", error=str(e))
            return None

    # --------------------------------------------------------------- helpers

    @staticmethod
    def _category_of(cluster: Cluster) -> SkillCategory:
        """Cluster id → canonical v2 :class:`SkillCategory`.

        The cluster id is seeded by ``value_judge.category_match``, which may
        still emit the deprecated ``backend_dev`` / ``frontend_dev`` /
        ``business_flow`` / ``troubleshooting`` values. We normalise them via
        :func:`canonical_category`; unknown ids fall back to ``backend`` —
        the v2 \"general-purpose\" default (``troubleshooting`` is no longer
        a category, it's a ``SkillType``).
        """
        cid = (cluster.cluster_id or "").strip().lower()
        canonical = canonical_category(cid)
        if canonical is not None:
            return canonical
        return SkillCategory.backend

    @staticmethod
    def _default_skill_type_for_cluster(cluster: Cluster) -> SkillType:
        """Infer a default :class:`SkillType` from the raw cluster id.

        Historically a cluster with id ``\"troubleshooting\"`` represented a
        troubleshooting workflow; under the v2 taxonomy that category is
        gone but we preserve the signal by mapping it onto
        :attr:`SkillType.troubleshooting`. All other clusters default to
        :attr:`SkillType.how_to` so the Creator produces step-oriented
        SKILL.md by default.
        """
        cid = (cluster.cluster_id or "").strip().lower()
        if cid == "troubleshooting":
            return SkillType.troubleshooting
        return SkillType.how_to

    @staticmethod
    def _serialise_cluster(cluster: Cluster) -> str:
        """Compact JSON view fed to the LLM — caps at 4k chars to stay in budget."""
        view = {
            "cluster_id": cluster.cluster_id,
            "size": cluster.size,
            "candidates": [
                {
                    "id": c.get("_id"),
                    "payload": c.get("payload", {}),
                    "verdict": (c.get("eval_report") or {}).get("verdict"),
                    "score": (c.get("eval_report") or {}).get("total_score"),
                }
                for c in cluster.candidates
            ],
        }
        blob = json.dumps(view, ensure_ascii=False)
        return blob[:4000]

    _JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)

    @classmethod
    def _extract_json(cls, raw: str) -> dict[str, Any] | None:
        """Best-effort JSON extraction — tolerate stray ```json fences."""
        if not raw:
            return None
        # Strip obvious code fences.
        text = raw.strip()
        if text.startswith("```"):
            text = text.strip("`")
            # The first line may be "json" — drop it.
            if "\n" in text:
                text = text.split("\n", 1)[1]
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
        m = cls._JSON_BLOCK_RE.search(text)
        if m is None:
            return None
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None

    _NAME_RE = re.compile(r"[^a-z0-9\-]+")

    @classmethod
    def _slugify_name(cls, raw: str) -> str:
        s = (raw or "").strip().lower()
        s = cls._NAME_RE.sub("-", s).strip("-")
        return s[:40] or "skill"

    def _validate(
        self,
        obj: dict[str, Any],
        cluster: Cluster,
        category: SkillCategory,
        *,
        default_skill_type: SkillType,
        llm_used: bool,
    ) -> CreatorDraft:
        """Enforce the Skill model contract; raises ``ValueError`` on failure."""
        name = self._slugify_name(str(obj.get("name", "")))
        if len(name) < 3:
            raise ValueError("name too short")

        description = str(obj.get("description", "")).strip()
        if not (8 <= len(description) <= 500):
            raise ValueError(f"description length out of range: {len(description)}")

        body = str(obj.get("body", "")).strip()
        if len(body) < 20:
            raise ValueError(f"body too short: {len(body)}")

        raw_tags = obj.get("tags") or []
        tags: list[str] = []
        for t in raw_tags:
            if not isinstance(t, str):
                continue
            s = t.strip().lower()[:20]
            if s and s not in tags:
                tags.append(s)
            if len(tags) >= 6:
                break

        # skill_type is optional in the LLM output — an unknown or missing
        # value quietly falls back to the cluster-derived default instead of
        # failing the whole draft, so a slightly-off LLM response still
        # produces a usable skill.
        raw_skill_type = obj.get("skill_type")
        skill_type = default_skill_type
        if isinstance(raw_skill_type, str):
            try:
                skill_type = SkillType(raw_skill_type.strip().lower())
            except ValueError:
                log.info(
                    "creator.llm.skill_type_fallback",
                    raw=raw_skill_type,
                    fallback=default_skill_type.value,
                )

        return CreatorDraft(
            name=name,
            description=description[:500],
            category=category,
            skill_type=skill_type,
            tags=tags,
            skill_md=body,
            source_event_ids=cluster.source_event_ids,
            llm_used=llm_used,
        )

    # ----------------------------------------------------- fallback template

    def _fallback(
        self,
        cluster: Cluster,
        category: SkillCategory,
        skill_type: SkillType,
    ) -> CreatorDraft:
        """Deterministic template so the pipeline works without an LLM."""
        # Derive a short slug from the most common word across cluster texts.
        keywords = self._top_keywords(cluster)
        slug_suffix = "-".join(keywords[:2]) if keywords else "workflow"
        name = self._slugify_name(f"{category.value}-{slug_suffix}")

        description = (
            f"从 {cluster.size} 条 {category.value}/{skill_type.value} 类经验快照"
            f"聚合的初稿技能（关键词：{', '.join(keywords[:3]) or '无'}）。"
            "建议人工 review 后再启用。"
        )

        steps_lines: list[str] = []
        for i, cand in enumerate(cluster.candidates[:5], start=1):
            txt = (cand.get("payload", {}) or {}).get("text") or ""
            summary = str(txt).strip().splitlines()[0][:120] if txt else "(无描述)"
            steps_lines.append(f"{i}. {summary}")

        body_lines = [
            f"# {name}",
            "",
            f"> 自动聚合自 {cluster.size} 条候选经验。",
            "",
            "## Context",
            f"类别：{category.value}",
            f"类型：{skill_type.value}",
            f"关键词：{', '.join(keywords[:5]) or '—'}",
            "",
            "## Steps",
            *steps_lines,
            "",
            "## Notes",
            "- 本 SKILL.md 由 Creator fallback 模板生成，尚未经过 LLM 润色。",
            "- 请在 review 后将 tags / description 打磨后正式启用。",
        ]
        body = "\n".join(body_lines)

        tags = [w[:20] for w in keywords[:4] if w.isascii()]
        if not tags:
            tags = [category.value]

        return CreatorDraft(
            name=name,
            description=description[:500],
            category=category,
            skill_type=skill_type,
            tags=tags,
            skill_md=body,
            source_event_ids=cluster.source_event_ids,
            llm_used=False,
        )

    _STOPWORDS = {
        "the", "a", "an", "and", "or", "of", "to", "in", "on",
        "is", "it", "for", "with", "this", "that",
        "的", "了", "和", "与", "是", "在", "我", "你", "他", "她",
    }

    @classmethod
    def _top_keywords(cls, cluster: Cluster, *, k: int = 6) -> list[str]:
        counts: dict[str, int] = {}
        for c in cluster.candidates:
            payload = c.get("payload", {}) or {}
            text = payload.get("text")
            if isinstance(text, str):
                for tok in re.findall(r"[\w\u4e00-\u9fff]+", text.lower()):
                    if len(tok) < 2 or tok in cls._STOPWORDS:
                        continue
                    counts[tok] = counts.get(tok, 0) + 1
            tool_calls = payload.get("tool_calls") or []
            if isinstance(tool_calls, list):
                for tc in tool_calls:
                    if isinstance(tc, dict) and isinstance(tc.get("name"), str):
                        n = tc["name"].lower()
                        counts[n] = counts.get(n, 0) + 1
        # Sort by frequency desc, then alpha for determinism.
        return [w for w, _ in sorted(counts.items(), key=lambda x: (-x[1], x[0]))][:k]
