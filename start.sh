#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# start.sh — standard entrypoint for SkillsFactory.
#
# Responsibilities:
#   1. Stop any previously running instance (respects user's Flask/Gunicorn
#      habit of stopping before build/deploy).
#   2. Sync deps with uv (idempotent, fast).
#   3. Launch the FastAPI service via `uvicorn --factory`.
# ---------------------------------------------------------------------------
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

MODE="${1:-dev}"
PORT="${SF_PORT:-8080}"
HOST="${SF_HOST:-0.0.0.0}"

# ---- 1. Stop previous instance (by port) -----------------------------------
if command -v lsof >/dev/null 2>&1; then
  PIDS="$(lsof -ti tcp:"$PORT" || true)"
  if [ -n "$PIDS" ]; then
    echo "[start.sh] stopping previous instance on port $PORT: $PIDS"
    kill $PIDS 2>/dev/null || true
    sleep 1
  fi
fi

# ---- 2. Sync deps ----------------------------------------------------------
echo "[start.sh] uv sync ($MODE)"
if [ "$MODE" = "dev" ]; then
  uv sync --extra dev
else
  uv sync
fi

# ---- 3. Ensure runtime dirs ------------------------------------------------
mkdir -p var/faiss var/logs skills

# ---- 4. Launch -------------------------------------------------------------
if [ "$MODE" = "dev" ]; then
  exec uv run uvicorn skillsfactory.api.app:create_app \
    --factory --host "$HOST" --port "$PORT" --reload
else
  exec uv run uvicorn skillsfactory.api.app:create_app \
    --factory --host "$HOST" --port "$PORT" --workers 2
fi
