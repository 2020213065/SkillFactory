"""Embedding 服务"""

import numpy as np
from loguru import logger
from src.config import settings


class EmbeddingService:
    def __init__(self):
        self._openai_client = None
        self._local_model = None

    def _get_openai_client(self):
        if self._openai_client is None and settings.OPENAI_API_KEY:
            from openai import OpenAI
            kwargs = {"api_key": settings.OPENAI_API_KEY}
            if settings.OPENAI_BASE_URL:
                kwargs["base_url"] = settings.OPENAI_BASE_URL
            self._openai_client = OpenAI(**kwargs)
        return self._openai_client

    def _get_local_model(self):
        if self._local_model is None:
            from sentence_transformers import SentenceTransformer
            self._local_model = SentenceTransformer(settings.LOCAL_EMBEDDING_MODEL)
            logger.info(f"本地 embedding 模型已加载: {settings.LOCAL_EMBEDDING_MODEL}")
        return self._local_model

    def embed(self, text: str) -> list[float]:
        if settings.use_local_embedding:
            model = self._get_local_model()
            return model.encode(text, normalize_embeddings=True).tolist()
        else:
            client = self._get_openai_client()
            resp = client.embeddings.create(model=settings.EMBEDDING_MODEL, input=text)
            return resp.data[0].embedding

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if settings.use_local_embedding:
            model = self._get_local_model()
            return model.encode(texts, normalize_embeddings=True, batch_size=32).tolist()
        else:
            client = self._get_openai_client()
            resp = client.embeddings.create(model=settings.EMBEDDING_MODEL, input=texts)
            return [item.embedding for item in resp.data]
