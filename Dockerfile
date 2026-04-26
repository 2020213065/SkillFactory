# syntax=docker/dockerfile:1.7
# ---------------------------------------------------------------------------
# SkillsFactory runtime image — multi-stage build powered by uv.
# ---------------------------------------------------------------------------

FROM python:3.12-slim AS builder

ENV UV_SYSTEM_PYTHON=1 \
    UV_LINK_MODE=copy \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential curl ca-certificates git \
    && rm -rf /var/lib/apt/lists/*

# Install uv
RUN curl -LsSf https://astral.sh/uv/install.sh | sh \
    && ln -s /root/.local/bin/uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock* ./
COPY src ./src

RUN uv sync --frozen --no-dev || uv sync --no-dev

# ---------------------------------------------------------------------------
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

COPY --from=builder /app /app
COPY config ./config
COPY start.sh ./start.sh
RUN chmod +x /app/start.sh \
    && mkdir -p /app/var/faiss /app/var/logs /app/skills

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request, sys; \
    sys.exit(0 if urllib.request.urlopen('http://localhost:8080/healthz', timeout=3).status==200 else 1)"

CMD ["uvicorn", "skillsfactory.api.app:create_app", \
     "--factory", "--host", "0.0.0.0", "--port", "8080"]
