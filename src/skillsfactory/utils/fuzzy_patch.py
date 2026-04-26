"""Fuzzy find-and-replace engine for SKILL.md patches.

Why fuzzy?
----------
Updater agents cite text from the *rendered* SKILL.md they read, which may
have been reflowed, whitespace-trimmed, or indented differently than the
source stored in Mongo. A strict ``str.replace`` fails in those cases and
the agent is blamed for "hallucinating".

Inspired by NousResearch/Hermes' ``fuzzy_find_and_replace`` —
three-tier matching ordered by fidelity:

1. **Exact substring** — fast path, no ambiguity.
2. **Whitespace-tolerant** — ignore leading indent + collapse inner
   whitespace runs while anchoring on non-space tokens.
3. **Line-wise similarity** — split both sides by newline; find the
   contiguous block of lines whose `difflib` ratio against ``old_text`` is
   the highest, and require it to clear a threshold.

If all three fail, we raise :class:`PatchFailure` so the caller can 422.

Determinism & safety
--------------------
* Matching scans **top-to-bottom** and returns the *first* hit that
  satisfies the rule — no global "best" search, which would be ambiguous
  when the same snippet appears twice.
* Every patch is applied against the *already-patched* text, so patches
  are ordered and side-effecting — the caller is expected to provide them
  in author order.
* No regex, no backrefs. ``new_text`` is inserted verbatim.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

# Tunables kept small and boring. They're used in tests, so change with care.
_LINE_RATIO_THRESHOLD = 0.80
_WS_RE = re.compile(r"\s+")


class PatchFailure(ValueError):
    """Raised when a patch cannot be safely applied."""

    def __init__(self, message: str, *, patch_index: int, old_text: str) -> None:
        super().__init__(message)
        self.patch_index = patch_index
        self.old_text = old_text


@dataclass(frozen=True)
class PatchResult:
    new_text: str                    # post-patch document
    applied: list[str]               # which strategy hit, per patch
    # applied[i] ∈ {"exact", "whitespace", "line_similarity"}


# --------------------------------------------------------------------- internals


def _apply_exact(doc: str, old: str, new: str) -> str | None:
    idx = doc.find(old)
    if idx == -1:
        return None
    return doc[:idx] + new + doc[idx + len(old) :]


def _normalise_ws(s: str) -> str:
    """Collapse every run of whitespace to a single space, strip ends."""
    return _WS_RE.sub(" ", s).strip()


def _apply_whitespace(doc: str, old: str, new: str) -> str | None:
    """Find a substring whose *normalised* form equals the normalised ``old``.

    We walk word boundaries only (cheap ``re.finditer``). For each candidate
    start, we grow the window until its normalised form length matches the
    target, then compare.
    """
    old_norm = _normalise_ws(old)
    if not old_norm:
        return None

    # Build a list of (position, word) in the doc — we anchor on words.
    tokens = [(m.start(), m.group(0)) for m in re.finditer(r"\S+", doc)]
    if not tokens:
        return None

    target_words = old_norm.split(" ")
    n_target = len(target_words)

    for i in range(len(tokens) - n_target + 1):
        window_words = [w for _, w in tokens[i : i + n_target]]
        if window_words != target_words:
            continue
        # Inclusive span in the original doc
        start = tokens[i][0]
        last_pos, last_word = tokens[i + n_target - 1]
        end = last_pos + len(last_word)
        return doc[:start] + new + doc[end:]

    return None


def _apply_line_similarity(doc: str, old: str, new: str) -> str | None:
    """Find a contiguous block of lines that best matches ``old``.

    The block size is fixed at ``max(1, lines_in(old))``; we slide it and
    pick the first window whose similarity ratio >= threshold. The "first"
    choice (instead of global best) mirrors how humans patch — the earliest
    plausible anchor wins, which is robust when the document has repeated
    boilerplate.
    """
    old_lines = old.splitlines()
    doc_lines = doc.splitlines(keepends=True)

    block_size = max(1, len(old_lines))
    if block_size > len(doc_lines):
        return None

    old_norm = "\n".join(line.strip() for line in old_lines)
    if not old_norm:
        return None

    for i in range(len(doc_lines) - block_size + 1):
        window = doc_lines[i : i + block_size]
        window_norm = "\n".join(line.strip().rstrip("\n") for line in window)
        ratio = difflib.SequenceMatcher(None, window_norm, old_norm).ratio()
        if ratio >= _LINE_RATIO_THRESHOLD:
            head = "".join(doc_lines[:i])
            tail = "".join(doc_lines[i + block_size :])
            # Preserve trailing newline state of the matched window so the
            # document shape stays intact.
            trailing_nl = window[-1].endswith("\n")
            replacement = new if new.endswith("\n") or not trailing_nl else new + "\n"
            return head + replacement + tail

    return None


# --------------------------------------------------------------------- public


def apply_patches(
    doc: str, patches: list[dict[str, str]]
) -> PatchResult:
    """Apply ordered ``patches`` to ``doc``; raise on any miss.

    Parameters
    ----------
    doc:
        The current SKILL.md body.
    patches:
        Ordered list of ``{"old_text": ..., "new_text": ...}``. Validation
        of the dict shape is caller's responsibility (``SkillPatchRequest``
        already does it).

    Raises
    ------
    PatchFailure:
        If a patch cannot be applied by any strategy. Carries ``patch_index``
        so callers can surface a precise 422.
    """
    out = doc
    applied: list[str] = []

    for idx, p in enumerate(patches):
        old, new = p["old_text"], p["new_text"]

        next_doc = _apply_exact(out, old, new)
        if next_doc is not None:
            out = next_doc
            applied.append("exact")
            continue

        next_doc = _apply_whitespace(out, old, new)
        if next_doc is not None:
            out = next_doc
            applied.append("whitespace")
            continue

        next_doc = _apply_line_similarity(out, old, new)
        if next_doc is not None:
            out = next_doc
            applied.append("line_similarity")
            continue

        raise PatchFailure(
            f"patch[{idx}] could not be located in the document",
            patch_index=idx,
            old_text=old,
        )

    return PatchResult(new_text=out, applied=applied)
