"""POC: call Kimi /embeddings once and report availability.

Usage:
    SF_KIMI_API_KEY=sk-xxx uv run python scripts/poc_kimi_embedding.py

This lets us verify Moonshot's embedding endpoint BEFORE integrating it
into the main retriever path. If this POC fails, we switch `embedding.primary`
in `config/settings.yaml` to dashscope / zhipu / openai_compatible.
"""
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

# Allow running as `python scripts/poc_kimi_embedding.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from skillsfactory.config import get_settings  # noqa: E402
from skillsfactory.storage.embedding import (  # noqa: E402
    OpenAICompatibleProvider,
)

SAMPLE = [
    "如何排查 Docker 挂载卷的权限问题",
    "部署一个 Kubernetes pod 并暴露 service",
]


async def main() -> int:
    settings = get_settings()
    api_key = os.getenv("SF_KIMI_API_KEY") or settings.kimi_api_key
    if not api_key:
        print("✗ SF_KIMI_API_KEY not set — cannot run POC", file=sys.stderr)
        return 2

    provider = OpenAICompatibleProvider(
        name=settings.embedding.primary,
        api_base=settings.embedding.api_base,
        api_key=api_key,
        model=settings.embedding.model,
        dim=settings.embedding.dim,
        timeout=settings.embedding.timeout_seconds,
        max_retries=settings.embedding.max_retries,
    )
    print(f"→ provider={provider.name} model={provider.model} base={provider._base}")

    try:
        vecs = await provider.embed_raw(SAMPLE)
    except Exception as e:
        print(f"✗ embed_raw failed: {type(e).__name__}: {e}", file=sys.stderr)
        print(
            "  → If Kimi doesn't expose /embeddings, switch `embedding.primary` "
            "to an alternative provider in config/settings.yaml.",
            file=sys.stderr,
        )
        return 1

    print(f"✓ got {len(vecs)} vectors, dim={len(vecs[0]) if vecs else 0}")
    print(f"  first 5 dims of #1: {vecs[0][:5]}")
    if len(vecs[0]) != settings.embedding.dim:
        print(
            f"⚠ dim mismatch: config says {settings.embedding.dim}, "
            f"provider returned {len(vecs[0])}. Update config/settings.yaml:embedding.dim"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
