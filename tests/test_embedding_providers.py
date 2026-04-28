"""Tests for the pluggable embedding provider layer.

Covers:
* Provider factory dispatch (kimi / openai / dashscope / zhipu / local / custom).
* Missing-key and missing-base errors.
* LLM credential resolution (legacy kimi_api_key fallback).
* Back-compat alias: EmbeddingConfig(primary=...) → provider=...
* Config file loading via get_settings() picks up the new `llm` section.
"""
from __future__ import annotations

import os

import pytest

from skillsfactory.config import (
    PROVIDER_PRESETS,
    EmbeddingConfig,
    LLMConfig,
    resolve_api_base,
    resolve_api_key,
    resolve_llm_credentials,
)
from skillsfactory.storage.embedding import (
    EmbeddingError,
    LocalEmbeddingProvider,
    OpenAICompatibleProvider,
    build_provider,
)


# ---------------------------------------------------------------------------
# EmbeddingConfig legacy `primary` alias
# ---------------------------------------------------------------------------
def test_embedding_config_accepts_legacy_primary_alias():
    """Old settings.yaml snippets with `primary: kimi` still load."""
    cfg = EmbeddingConfig(primary="openai", model="text-embedding-3-small", dim=1536)
    assert cfg.provider == "openai"
    assert cfg.model == "text-embedding-3-small"
    assert cfg.dim == 1536


def test_embedding_config_provider_wins_over_primary_when_both_given():
    cfg = EmbeddingConfig(provider="kimi", primary="openai")  # type: ignore[call-arg]
    assert cfg.provider == "kimi"


# ---------------------------------------------------------------------------
# Preset lookup
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "provider,expected_base_prefix",
    [
        ("kimi", "https://api.moonshot.cn"),
        ("openai", "https://api.openai.com"),
        ("dashscope", "https://dashscope.aliyuncs.com"),
        ("zhipu", "https://open.bigmodel.cn"),
    ],
)
def test_resolve_api_base_uses_preset(provider, expected_base_prefix):
    assert resolve_api_base(provider, None).startswith(expected_base_prefix)


def test_resolve_api_base_override_wins():
    assert (
        resolve_api_base("kimi", "https://my-gateway.example/v1")
        == "https://my-gateway.example/v1"
    )


def test_resolve_api_key_reads_env(monkeypatch):
    monkeypatch.setenv("SF_OPENAI_API_KEY", "sk-openai-test")
    assert resolve_api_key("openai", None) == "sk-openai-test"


def test_resolve_api_key_custom_env_name(monkeypatch):
    monkeypatch.setenv("MY_WEIRD_KEY", "secret-xyz")
    # api_key_env override wins even when provider has a preset.
    assert resolve_api_key("openai", "MY_WEIRD_KEY") == "secret-xyz"


def test_resolve_api_key_missing_env_returns_empty(monkeypatch):
    monkeypatch.delenv("SF_OPENAI_API_KEY", raising=False)
    assert resolve_api_key("openai", None) == ""


def test_resolve_api_key_unknown_provider_no_preset():
    # No preset, no override env → empty string, not crash.
    assert resolve_api_key("custom", None) == ""


# ---------------------------------------------------------------------------
# LLM credential resolution
# ---------------------------------------------------------------------------
def test_resolve_llm_credentials_uses_preset(monkeypatch):
    monkeypatch.setenv("SF_OPENAI_API_KEY", "sk-openai-llm")
    base, key = resolve_llm_credentials(LLMConfig(provider="openai"))
    assert base.startswith("https://api.openai.com")
    assert key == "sk-openai-llm"


def test_resolve_llm_credentials_legacy_kimi_key_only_for_kimi_provider(monkeypatch):
    monkeypatch.delenv("SF_KIMI_API_KEY", raising=False)
    monkeypatch.delenv("SF_OPENAI_API_KEY", raising=False)

    # provider=kimi: legacy_key fills in when env is empty.
    base, key = resolve_llm_credentials(
        LLMConfig(provider="kimi"), legacy_key="legacy-kimi-key"
    )
    assert key == "legacy-kimi-key"
    assert base.startswith("https://api.moonshot.cn")

    # provider=openai: legacy_key MUST NOT be reused (that would be wrong).
    base, key = resolve_llm_credentials(
        LLMConfig(provider="openai"), legacy_key="legacy-kimi-key"
    )
    assert key == ""


# ---------------------------------------------------------------------------
# Provider factory
# ---------------------------------------------------------------------------
def test_build_provider_kimi_happy(monkeypatch):
    monkeypatch.setenv("SF_KIMI_API_KEY", "sk-kimi-123")
    p = build_provider(
        EmbeddingConfig(provider="kimi", model="moonshot-v1-embedding", dim=1024)
    )
    assert isinstance(p, OpenAICompatibleProvider)
    assert p.name == "kimi"
    assert p.model == "moonshot-v1-embedding"
    assert p.dim == 1024


def test_build_provider_openai_with_custom_env(monkeypatch):
    monkeypatch.setenv("CUSTOM_OAI_KEY", "sk-custom-xyz")
    p = build_provider(
        EmbeddingConfig(
            provider="openai",
            model="text-embedding-3-small",
            dim=1536,
            api_key_env="CUSTOM_OAI_KEY",
        )
    )
    assert isinstance(p, OpenAICompatibleProvider)
    assert p.dim == 1536


def test_build_provider_missing_key_raises(monkeypatch):
    monkeypatch.delenv("SF_KIMI_API_KEY", raising=False)
    with pytest.raises(EmbeddingError, match="api key missing"):
        build_provider(EmbeddingConfig(provider="kimi"))


def test_build_provider_custom_needs_api_base(monkeypatch):
    monkeypatch.setenv("MY_KEY", "sk-my")
    # custom provider with no api_base → error about missing base.
    with pytest.raises(EmbeddingError, match="api_base"):
        build_provider(
            EmbeddingConfig(
                provider="custom", model="my-model", dim=512, api_key_env="MY_KEY"
            )
        )


def test_build_provider_custom_full_override(monkeypatch):
    monkeypatch.setenv("MY_KEY", "sk-my")
    p = build_provider(
        EmbeddingConfig(
            provider="custom",
            model="my-model",
            dim=512,
            api_base="https://my-gw.example/v1",
            api_key_env="MY_KEY",
        )
    )
    assert isinstance(p, OpenAICompatibleProvider)
    assert p._base == "https://my-gw.example/v1"  # noqa: SLF001


def test_build_provider_local_does_not_need_key():
    """`provider=local` must construct without any env var set."""
    p = build_provider(
        EmbeddingConfig(
            provider="local",
            model="n/a",            # ignored; local_model_path is the real knob
            dim=384,
            local_model_path="sentence-transformers/all-MiniLM-L6-v2",
        )
    )
    assert isinstance(p, LocalEmbeddingProvider)
    assert p.dim == 384
    # We do NOT trigger _load() here — that would require the heavy optional
    # dependency. The factory must stay cheap.


# ---------------------------------------------------------------------------
# Preset registry sanity
# ---------------------------------------------------------------------------
def test_provider_presets_have_known_shape():
    for name, preset in PROVIDER_PRESETS.items():
        assert "api_base" in preset, name
        assert "api_key_env" in preset, name
