"""
Markdown Renderer —— SkillManifest → SKILL.md

职责：
- 纯函数，零 I/O
- 把结构化的 SkillManifest 渲染为标准 Markdown
- 同时抽出 scripts 字典，便于消费方（如 OpenClaw）自行写入 scripts/ 目录

这是 SkillMemos "纯 DB + 渲染即传输" 架构的唯一渲染出口。
"""

from __future__ import annotations
from typing import Optional

from src.models.skill import Skill, RenderedSkill, SkillManifest


def _fmt_list(items: list[str], bullet: str = "-") -> str:
    if not items:
        return "_(none)_"
    return "\n".join(f"{bullet} {item}" for item in items)


def _render_pitfalls(manifest: SkillManifest) -> str:
    if not manifest.pitfalls:
        return "_(none)_"
    lines = []
    for p in manifest.pitfalls:
        suffix = f"  _(since v{p.added_at_version}, hits: {p.hit_count})_"
        lines.append(f"- {p.text}{suffix}")
    return "\n".join(lines)


def _render_verification(manifest: SkillManifest) -> str:
    if not manifest.verification:
        return "_(none)_"
    lines = []
    for v in manifest.verification:
        expected = f" → expected: `{v.expected}`" if v.expected else ""
        lines.append(f"- [{v.check_type}] {v.text}{expected}")
    return "\n".join(lines)


def _render_scripts_section(manifest: SkillManifest) -> str:
    if not manifest.scripts:
        return "_(no frozen scripts)_"
    lines = []
    for s in manifest.scripts:
        lines.append(
            f"- `scripts/{s.filename}` ({s.language}) — {s.purpose or 'no description'} "
            f"_(used {s.usage_count}×, since v{s.added_at_version})_"
        )
    return "\n".join(lines)


def _render_changelog(manifest: SkillManifest) -> str:
    if not manifest.changelog:
        return "_(no history)_"
    lines = []
    for c in manifest.changelog:
        ts = c.timestamp.isoformat() if hasattr(c.timestamp, "isoformat") else str(c.timestamp)
        types = ", ".join(t.value if hasattr(t, "value") else str(t) for t in c.patch_types)
        lines.append(f"### v{c.from_version} → v{c.to_version}  ({ts})")
        lines.append(f"- **type**: {types}")
        lines.append(f"- **trigger**: {c.triggered_by}")
        if c.changes:
            lines.append("- **changes**:")
            for ch in c.changes:
                lines.append(f"  - {ch}")
        lines.append("")
    return "\n".join(lines).strip()


def render_manifest_markdown(skill: Skill) -> str:
    """
    把 Skill 渲染为 SKILL.md 文本。

    - 若 skill.manifest 存在：按结构化字段渲染
    - 若 skill.manifest 为空（遗留 skill）：把 skill.content 作为主体渲染

    返回：完整的 Markdown 字符串
    """
    parts: list[str] = []
    parts.append(f"# {skill.name}")
    parts.append("")
    parts.append(f"> **version**: v{skill.version}  ·  **status**: {skill.status.value}"
                 f"  ·  **type**: {skill.skill_type.value}")
    if skill.tags:
        parts.append(f"> **tags**: {', '.join(skill.tags)}")
    parts.append("")
    parts.append("## Description")
    parts.append(skill.description or "_(no description)_")
    parts.append("")

    m: Optional[SkillManifest] = skill.manifest
    if m is None:
        # 遗留 skill：直接把 content 放入
        parts.append("## Content")
        parts.append(skill.content or "_(empty)_")
        parts.append("")
        return "\n".join(parts).rstrip() + "\n"

    # ---- 结构化 manifest ----
    parts.append("## When to Use")
    parts.append(m.when_to_use or "_(not specified)_")
    parts.append("")

    parts.append("## Steps")
    if m.steps:
        parts.extend(f"{i+1}. {step}" for i, step in enumerate(m.steps))
    else:
        parts.append("_(none)_")
    parts.append("")

    parts.append("## Pitfalls")
    parts.append(_render_pitfalls(m))
    parts.append("")

    parts.append("## Verification")
    parts.append(_render_verification(m))
    parts.append("")

    parts.append("## Scripts")
    parts.append(_render_scripts_section(m))
    parts.append("")

    if m.examples:
        parts.append("## Examples")
        parts.append(_fmt_list(m.examples))
        parts.append("")

    if m.references:
        parts.append("## References")
        parts.append(_fmt_list(m.references))
        parts.append("")

    parts.append("## Changelog")
    parts.append(_render_changelog(m))
    parts.append("")

    return "\n".join(parts).rstrip() + "\n"


def render_skill(skill: Skill) -> RenderedSkill:
    """
    把 Skill 渲染为 RenderedSkill（含 markdown + scripts 字典）。

    消费方（如 OpenClaw）可以：
      - 把 .markdown 写入 `<skill_dir>/SKILL.md`
      - 把 .scripts 中每一条写入 `<skill_dir>/scripts/<filename>`
    """
    markdown = render_manifest_markdown(skill)
    scripts_map: dict[str, str] = {}
    if skill.manifest is not None:
        for s in skill.manifest.scripts:
            scripts_map[s.filename] = s.code
    return RenderedSkill(
        skill_id=skill.skill_id,
        name=skill.name,
        version=skill.version,
        markdown=markdown,
        scripts=scripts_map,
    )
