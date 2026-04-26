"""FastAPI application factory."""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from skillsfactory import __version__
from skillsfactory.api import admin as admin_routes
from skillsfactory.api import event_ingest as event_routes
from skillsfactory.api import skill_manager as skill_routes
from skillsfactory.config import get_settings
from skillsfactory.container import get_container
from skillsfactory.logging_setup import configure_logging, get_logger

log = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(level=settings.server.log_level)

    container = get_container()
    log.info(
        "skillsfactory.starting",
        version=__version__,
        tenant=settings.tenant_id,
        categories=len(settings.categories),
    )
    await container.startup()
    try:
        yield
    finally:
        await container.shutdown()
        log.info("skillsfactory.stopping")


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title="SkillsFactory",
        version=__version__,
        description="Skill lifecycle platform for multi-agent systems.",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.server.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/healthz", tags=["meta"])
    async def healthz() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/readyz", tags=["meta"])
    async def readyz() -> JSONResponse:
        container = get_container()
        status = await container.readiness()
        ready = status["mongo"] and status["faiss"]
        payload = {"ready": ready, "components": status}
        return JSONResponse(
            content=payload,
            status_code=200 if ready else 503,
        )

    # Feature routers
    app.include_router(skill_routes.router)
    app.include_router(event_routes.router)
    app.include_router(admin_routes.router)

    return app
