#!/usr/bin/env bash
# Dijalankan otomatis setelah devcontainer dibuat.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "[devcontainer] Python: $(${FRONTEND_PYTHON:-python3} --version)"
echo "[devcontainer] Node  : $(node --version) / npm $(npm --version)"

if [ ! -d "$ROOT_DIR/model/model_indobert_judol" ]; then
  echo "[devcontainer] PERINGATAN: model/model_indobert_judol tidak ditemukan."
  echo "[devcontainer] Pastikan folder model/ & dataset/ tersedia di workspace."
fi

if [ -f "$ROOT_DIR/frontend/package.json" ]; then
  cd "$ROOT_DIR/frontend"
  if [ -f package-lock.json ]; then
    npm ci
  else
    npm install
  fi
  echo "[devcontainer] Build Next.js static export (out/) agar server monolit siap..."
  npm run build
fi

echo ""
echo "[devcontainer] Selesai! Cara menjalankan:"
echo "  1) Monolit produksi : cd frontend && npm run serve      -> http://localhost:8000"
echo "  2) Mode dev         : cd frontend && npm run dev        -> http://localhost:3000"
echo ""
