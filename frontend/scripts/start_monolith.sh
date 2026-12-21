#!/usr/bin/env bash
# Menjalankan server monolit: Flask menyajikan API + hasil build Next.js (out/).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FRONTEND_DIR="$(dirname "$SCRIPT_DIR")"
PORT="${PORT:-8000}"

PY="${FRONTEND_PYTHON:-}"
if [ -z "$PY" ]; then
  if [ -x "$FRONTEND_DIR/../.venv/bin/python" ] \
    && "$FRONTEND_DIR/../.venv/bin/python" -c "import flask, torch, transformers" >/dev/null 2>&1; then
    PY="$FRONTEND_DIR/../.venv/bin/python"
  else
    PY="python3"
  fi
fi

cd "$FRONTEND_DIR"

if [ ! -f "out/index.html" ] && [ "${SKIP_BUILD:-0}" != "1" ]; then
  echo "[monolith] Build Next.js terlebih dahulu..."
  npm run build
fi

echo "[monolith] Menyajikan frontend + API di http://localhost:${PORT}"
exec "$PY" server/app.py --host "${HOST:-0.0.0.0}" --port "$PORT"
