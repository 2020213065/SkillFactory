"""Unit tests for value_judge signal executors.

Each signal type gets its own focused test. Snapshot shape is a dict
that mirrors the events.payload structure the SDK will eventually push.
"""
from __future__ import annotations

import pytest

from skillsfactory.core.evaluator.signals import (
    _flatten_text,
    _get_path,
    _threshold_score,
    extract_category_guess,
    run_signal,
)


# ----------------------------------------------------------------- helpers

CATS = [
    {"id": "devops", "keywords": ["docker", "k8s", "部署"]},
    {"id": "data_eng", "keywords": ["etl", "spark"]},
]


def test_get_path_flatten() -> None:
    snap = {"tool_calls": [{"name": "shell"}, {"name": "fs"}]}
    assert _get_path(snap, "tool_calls[].name") == ["shell", "fs"]
    # snapshot. prefix is tolerated
    assert _get_path(snap, "snapshot.tool_calls[].name") == ["shell", "fs"]
    # missing path → None
    assert _get_path(snap, "nope.bla") is None


def test_threshold_score_buckets() -> None:
    # thresholds = [3,6,10], weight = 3 → step 1.0
    assert _threshold_score(0, [3, 6, 10], 3.0) == 0.0
    assert _threshold_score(3, [3, 6, 10], 3.0) == 1.0
    assert _threshold_score(6, [3, 6, 10], 3.0) == 2.0
    assert _threshold_score(10, [3, 6, 10], 3.0) == 3.0
    # ceiling is the weight even if we shoot way past t3
    assert _threshold_score(100, [3, 6, 10], 3.0) == 3.0


def test_flatten_text_only_strings() -> None:
    snap = {"a": "hello", "b": {"c": ["world", 42]}, "n": 7}
    out = _flatten_text(snap)
    assert "hello" in out and "world" in out
    # numbers are dropped so they can't trigger regex signals accidentally
    assert "42" not in out and "7" not in out


# ----------------------------------------------------------------- signals


def test_signal_count_full_weight() -> None:
    cfg = {
        "name": "has_tool_calls",
        "type": "count",
        "field": "snapshot.tool_calls",
        "thresholds": [3, 6, 10],
    }
    snap = {"tool_calls": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]}
    hit = run_signal(cfg, snap, weight=3.0)
    assert hit.matched and hit.score == 3.0


def test_signal_count_below_first_threshold() -> None:
    cfg = {
        "name": "has_tool_calls",
        "type": "count",
        "field": "snapshot.tool_calls",
        "thresholds": [3, 6, 10],
    }
    snap = {"tool_calls": [1, 2]}
    hit = run_signal(cfg, snap, weight=3.0)
    assert not hit.matched and hit.score == 0.0


def test_signal_regex_any_hit() -> None:
    cfg = {
        "name": "has_io",
        "type": "regex_any",
        "patterns": ["输入[:：]", "输出[:：]"],
        "score": 1.0,
    }
    snap = {"text": "步骤 1 输入：abc\n输出：ok"}
    hit = run_signal(cfg, snap, weight=3.0)
    assert hit.matched and hit.score == 1.0


def test_signal_regex_any_miss() -> None:
    cfg = {
        "name": "has_io",
        "type": "regex_any",
        "patterns": ["输入[:：]"],
        "score": 1.0,
    }
    snap = {"text": "无关内容"}
    hit = run_signal(cfg, snap, weight=3.0)
    assert not hit.matched and hit.score == 0.0


def test_signal_regex_none_penalises_phone() -> None:
    cfg = {
        "name": "no_pii",
        "type": "regex_none",
        "patterns": [r"\b1[3-9]\d{9}\b"],
        "score": 1.5,
    }
    snap = {"text": "联系我 13812345678"}
    hit = run_signal(cfg, snap, weight=2.5)
    assert not hit.matched and hit.score == 0.0
    assert "penalised" in (hit.detail or "")


def test_signal_regex_none_clean() -> None:
    cfg = {
        "name": "no_pii",
        "type": "regex_none",
        "patterns": [r"\b1[3-9]\d{9}\b"],
        "score": 1.5,
    }
    snap = {"text": "完全干净的文本"}
    hit = run_signal(cfg, snap, weight=2.5)
    assert hit.matched and hit.score == 1.5


def test_signal_keyword_any_case_insensitive() -> None:
    cfg = {
        "name": "abstract",
        "type": "keyword_any",
        "keywords": ["通用", "模板"],
        "score": 1.0,
    }
    snap = {"text": "这是一个通用流程"}
    hit = run_signal(cfg, snap, weight=2.5)
    assert hit.matched and hit.score == 1.0


def test_signal_unique_count() -> None:
    cfg = {
        "name": "tool_diversity",
        "type": "unique_count",
        "field": "snapshot.tool_calls[].name",
        "thresholds": [2, 3, 5],
    }
    snap = {
        "tool_calls": [
            {"name": "shell"},
            {"name": "shell"},
            {"name": "fs"},
            {"name": "git"},
        ]
    }
    hit = run_signal(cfg, snap, weight=2.0)
    # 3 distinct → 2 steps earned = 2.0 * 2/3 ≈ 1.3333
    assert hit.matched
    assert 1.3 <= hit.score <= 1.4


def test_signal_category_match_hits_devops() -> None:
    cfg = {"name": "category_hit", "type": "category_match", "required": True, "score": 2.5}
    snap = {"text": "k8s 部署 docker 镜像"}
    hit = run_signal(cfg, snap, weight=2.5, categories=CATS)
    assert hit.matched and hit.score == 2.5
    assert extract_category_guess(hit) is not None
    assert extract_category_guess(hit).value == "devops"


def test_signal_category_match_no_match() -> None:
    cfg = {"name": "category_hit", "type": "category_match", "required": True, "score": 2.5}
    snap = {"text": "完全不相关"}
    hit = run_signal(cfg, snap, weight=2.5, categories=CATS)
    assert not hit.matched and hit.score == 0.0


def test_signal_unknown_type_is_zero() -> None:
    cfg = {"name": "weird", "type": "not_a_real_type"}
    hit = run_signal(cfg, {}, weight=3.0)
    assert hit.score == 0.0 and not hit.matched
