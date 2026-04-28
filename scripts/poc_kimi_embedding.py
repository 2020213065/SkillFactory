"""POC: run one embedding round-trip using whatever provider is configured.

Usage:
    uv run python scripts/poc_kimi_embedding.py

This lets you verify your embedding backend BEFORE wiring it into the main
retriever path. If this fails, switch `embedding.provider` in
`config/settings.yaml` (kimi / openai / dashscope / zhipu / local / custom).

Script name is kept as ``poc_kimi_embedding.py`` for backward compatibility;
it now works with ANY configured provider, not just Kimi.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

# Allow running as `python scripts/poc_kimi_embedding.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from skillsfactory.config import get_settings  # noqa: E402
from skillsfactory.storage.embedding import (  # noqa: E402
    EmbeddingError,
    build_embedding_service,
)

SAMPLE = [
    "如何排查 Docker 挂载卷的权限问题",
    "部署一个 Kubernetes pod 并暴露 service",
]


async def main() -> int:
    settings = get_settings()
    cfg = settings.embedding
    print(f"→ provider={cfg.provider} model={cfg.model}")

    try:
        svc = build_embedding_service(cfg)
    except EmbeddingError as e:
        print(f"✗ cannot build embedding service: {e}", file=sys.stderr)
        return 2

    try:
        vecs = await svc.embed(SAMPLE)
    except Exception as e:  # noqa: BLE001
        print(f"✗ embed failed: {type(e).__name__}: {e}", file=sys.stderr)
        print(
            "  → Try switching `embedding.provider` in config/settings.yaml "
            "(kimi / openai / dashscope / zhipu / local).",
            file=sys.stderr,
        )
        return 1

    print(f"✓ got {len(vecs)} vectors, dim={len(vecs[0]) if vecs else 0}")
    print(f"  first 5 dims of #1: {vecs[0][:5]}")
    if vecs and len(vecs[0]) != cfg.dim:
        print(
            f"⚠ dim mismatch: config says {cfg.dim}, "
            f"provider returned {len(vecs[0])}. Update config/settings.yaml:embedding.dim"
        )
    svc.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
