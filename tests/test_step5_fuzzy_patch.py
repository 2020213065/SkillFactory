"""Step 5: unit tests for fuzzy_patch — pure logic, no IO.

These directly exercise the three strategies of ``apply_patches``. The
matrix is small but hits every fallback branch:

* exact match
* whitespace-normalised match (leading indent / collapsed spaces)
* line-similarity match (minor wording drift)
* deterministic ordering when two candidates are plausible
* PatchFailure for unreachable patches
"""
from __future__ import annotations

import pytest

from skillsfactory.utils.fuzzy_patch import PatchFailure, apply_patches


def test_exact_strategy_is_preferred() -> None:
    doc = "alpha\nbeta\ngamma\n"
    res = apply_patches(doc, [{"old_text": "beta", "new_text": "BETA"}])
    assert res.new_text == "alpha\nBETA\ngamma\n"
    assert res.applied == ["exact"]


def test_whitespace_strategy_tolerates_indent_and_extra_spaces() -> None:
    doc = "prelude\n    run   the   command\npostlude\n"
    # Author quoted it with single spaces and no indent.
    res = apply_patches(
        doc,
        [{"old_text": "run the command", "new_text": "run the NEW command"}],
    )
    assert "run the NEW command" in res.new_text
    assert "run the command" not in res.new_text
    assert res.applied == ["whitespace"]


def test_line_similarity_strategy_handles_minor_drift() -> None:
    doc = (
        "# Fix docker permission\n"
        "\n"
        "1. Stop all running containers.\n"
        "2. Chown the volume back to the host user.\n"
        "3. Restart the docker daemon.\n"
    )
    # Updater quoted the step with slightly different punctuation and word
    # order; exact and whitespace strategies both miss.
    patch = {
        "old_text": "2. Chown volume back to host user.",
        "new_text": "2. Chown the volume to uid 1000.",
    }
    res = apply_patches(doc, [patch])
    assert "uid 1000" in res.new_text
    # The original line must be gone.
    assert "Chown the volume back" not in res.new_text
    assert res.applied == ["line_similarity"]


def test_first_match_wins_when_multiple_candidates_exist() -> None:
    doc = "TODO\nstuff\nTODO\n"
    res = apply_patches(doc, [{"old_text": "TODO", "new_text": "DONE"}])
    # Only the *first* TODO must be replaced — deterministic ordering.
    assert res.new_text == "DONE\nstuff\nTODO\n"


def test_patches_are_applied_in_order_against_mutated_doc() -> None:
    doc = "a\nb\nc\n"
    patches = [
        {"old_text": "a", "new_text": "A"},
        {"old_text": "c", "new_text": "C"},
    ]
    res = apply_patches(doc, patches)
    assert res.new_text == "A\nb\nC\n"
    assert res.applied == ["exact", "exact"]


def test_unreachable_patch_raises_with_index() -> None:
    doc = "hello world\n"
    with pytest.raises(PatchFailure) as exc:
        apply_patches(
            doc,
            [
                {"old_text": "hello world", "new_text": "hi"},
                {"old_text": "nonexistent phrase right here", "new_text": "x"},
            ],
        )
    assert exc.value.patch_index == 1


def test_empty_patches_return_doc_unchanged() -> None:
    doc = "anything"
    res = apply_patches(doc, [])
    assert res.new_text == doc
    assert res.applied == []
