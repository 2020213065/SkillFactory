"""应用入口"""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from src.config import settings
from src.services.skill_service import SkillService
from src.api.routes import router, set_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"正在启动 {settings.APP_NAME} v2...")
    service = SkillService()
    service.initialize()
    set_service(service)
    logger.info(f"API 文档: http://localhost:{settings.APP_PORT}/docs")
    yield
    service.shutdown()


app = FastAPI(
    title=settings.APP_NAME,
    description="Multi-Agent Shared Skill Memory System v2 - 支持自动提取 + 混合检索",
    version="0.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


@app.get("/")
def root():
    return {"name": settings.APP_NAME, "version": "0.2.0", "docs": "/docs"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.main:app", host=settings.APP_HOST, port=settings.APP_PORT, reload=settings.DEBUG)
