"""CLI entrypoint: `skillsfactory [serve|bootstrap|rebuild-faiss|...]`."""
from __future__ import annotations

import click


@click.group()
@click.version_option()
def main() -> None:
    """SkillsFactory command-line interface."""


@main.command()
@click.option("--host", default="0.0.0.0", show_default=True)
@click.option("--port", default=8080, show_default=True, type=int)
@click.option("--reload", is_flag=True, help="Enable auto-reload for dev")
def serve(host: str, port: int, reload: bool) -> None:
    """Start the SkillsFactory HTTP service."""
    import uvicorn

    uvicorn.run(
        "skillsfactory.api.app:create_app",
        host=host,
        port=port,
        reload=reload,
        factory=True,
    )


@main.command(name="bootstrap-mongo")
def bootstrap_mongo() -> None:
    """Create MongoDB indexes required by SkillsFactory (idempotent)."""
    import asyncio

    from skillsfactory.config import get_settings
    from skillsfactory.storage.mongo import bootstrap_indexes

    cfg = get_settings().mongo
    asyncio.run(bootstrap_indexes(cfg))
    click.echo(f"✓ indexes ensured on {cfg.db_name}")


@main.command(name="rebuild-faiss")
def rebuild_faiss() -> None:
    """Rebuild the Faiss index from MongoDB source of truth. (stub, Step 5)"""
    click.echo("[stub] faiss rebuild will be implemented in Step 5")


if __name__ == "__main__":
    main()
