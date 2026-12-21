"""Server monolit Flask untuk aplikasi Deteksi Judol IndoBERT.

- Menyediakan REST API di /api/*
- Sekaligus menyajikan hasil build statis Next.js (frontend/out) sehingga
  frontend + backend berjalan sebagai satu server monolit.

Menjalankan:
    python server/app.py                 # default port 8000
    python server/app.py --port 5000     # mode dev (diproxy oleh `next dev`)
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

SERVER_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = SERVER_DIR.parent
WORKSPACE_DIR = FRONTEND_DIR.parent
OUT_DIR = FRONTEND_DIR / "out"

# Pastikan modul lokal bisa di-import saat dijalankan dari direktori mana pun
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from artifacts import load_artifacts  # noqa: E402
from dataset_store import get_dataset_store  # noqa: E402
from model_service import get_model_service  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("judol-server")

app = Flask(__name__, static_folder=None)
app.config["JSON_SORT_KEYS"] = False
app.config["MAX_CONTENT_LENGTH"] = 1 * 1024 * 1024  # 1 MB


def _json_error(message: str, status: int = 400, **extra):
    payload = {"ok": False, "error": message}
    payload.update(extra)
    return jsonify(payload), status


@app.after_request
def add_common_headers(response):
    if request.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


# ============================================================== API routes
@app.get("/api/health")
def api_health():
    service = get_model_service()
    artifacts = load_artifacts()
    return jsonify(
        {
            "ok": True,
            "status": "healthy",
            "app": artifacts["meta"]["title"],
            "model": service.status(),
            "dataset_exists": service.status()["dataset_exists"],
        }
    )


@app.get("/api/overview")
def api_overview():
    artifacts = load_artifacts()
    store = get_dataset_store()
    service = get_model_service()
    stats = store.stats()
    return jsonify(
        {
            "ok": True,
            "meta": artifacts["meta"],
            "config": artifacts["config"],
            "model": {**artifacts["model"], **service.status()},
            "dataset": {
                "raw": stats["raw"],
                "cleaning": stats["cleaning"],
                "split": stats["split"],
                "eda": stats["eda"],
            },
            "class_weights": artifacts["class_weights"],
            "optimization": artifacts["optimization"],
            "history": artifacts["history"],
            "training_summary": artifacts["training_summary"],
            "test_metrics": artifacts["test_metrics"],
            "confusion_matrix": artifacts["confusion_matrix"],
            "classification_report": artifacts["classification_report"],
            "threshold_tuning": artifacts["threshold_tuning"],
            "notebook_examples": artifacts["notebook_examples"],
            "prediction_examples": artifacts["prediction_examples"],
            "pipeline_steps": artifacts["pipeline_steps"],
            "artifacts": stats["artifacts"],
        }
    )


@app.get("/api/dataset")
def api_dataset():
    artifacts = load_artifacts()
    store = get_dataset_store()
    stats = store.stats()
    return jsonify(
        {
            "ok": True,
            "dataset_path": artifacts["meta"]["dataset_path"],
            **stats,
            "notebook_summary": {
                "raw_dataset": artifacts["raw_dataset"],
                "cleaning": artifacts["cleaning"],
                "split": artifacts["split"],
            },
        }
    )


@app.get("/api/dataset/samples")
def api_dataset_samples():
    label = request.args.get("label", "all")
    if label not in ("all", "0", "1"):
        return _json_error("Parameter label harus 'all', '0', atau '1'.", 400)
    query = request.args.get("q", "")
    try:
        offset = int(request.args.get("offset", "0"))
        limit = int(request.args.get("limit", "20"))
    except ValueError:
        return _json_error("Parameter offset dan limit harus berupa angka.", 400)
    store = get_dataset_store()
    return jsonify({"ok": True, **store.samples(label=label, query=query, offset=offset, limit=limit)})


@app.get("/api/pipeline")
def api_pipeline():
    artifacts = load_artifacts()
    service = get_model_service()
    store = get_dataset_store()
    stats = store.stats()
    return jsonify(
        {
            "ok": True,
            "meta": artifacts["meta"],
            "config": artifacts["config"],
            "raw_dataset": artifacts["raw_dataset"],
            "cleaning": artifacts["cleaning"],
            "split": artifacts["split"],
            "class_weights": artifacts["class_weights"],
            "tokenization": artifacts["tokenization"],
            "model": {**artifacts["model"], **service.status()},
            "optimization": artifacts["optimization"],
            "history": artifacts["history"],
            "training_summary": artifacts["training_summary"],
            "test_metrics": artifacts["test_metrics"],
            "confusion_matrix": artifacts["confusion_matrix"],
            "classification_report": artifacts["classification_report"],
            "threshold_tuning": artifacts["threshold_tuning"],
            "notebook_examples": artifacts["notebook_examples"],
            "prediction_examples": artifacts["prediction_examples"],
            "pipeline_steps": artifacts["pipeline_steps"],
            "artifacts": stats["artifacts"],
            "live": {
                "rows_loaded": stats["cleaning"]["rows_loaded"],
                "rows_after_dedup": stats["cleaning"]["rows_after_dedup"],
                "conflicting_texts": stats["cleaning"]["conflicting_texts"],
            },
        }
    )


@app.post("/api/preprocess")
def api_preprocess():
    payload = request.get_json(silent=True) or {}
    text = payload.get("text")
    if not isinstance(text, str):
        return _json_error("Field 'text' wajib berupa string.", 400)
    if not text.strip():
        return _json_error("Teks tidak boleh kosong.", 400)
    if len(text) > 5000:
        return _json_error("Teks terlalu panjang (maksimal 5000 karakter).", 400)

    service = get_model_service()
    try:
        result = service.preprocess_steps(text)
    except Exception as exc:
        logger.exception("Preprocess gagal")
        return _json_error(f"Gagal memproses teks: {exc}", 500)
    return jsonify({"ok": True, **result})


@app.post("/api/predict")
def api_predict():
    payload = request.get_json(silent=True) or {}
    text = payload.get("text")
    if not isinstance(text, str):
        return _json_error("Field 'text' wajib berupa string.", 400)
    if not text.strip():
        return _json_error("Teks tidak boleh kosong.", 400)
    if len(text) > 5000:
        return _json_error("Teks terlalu panjang (maksimal 5000 karakter).", 400)

    raw_threshold = payload.get("threshold", 0.5)
    try:
        threshold = float(raw_threshold)
    except (TypeError, ValueError):
        return _json_error("Field 'threshold' harus berupa angka 0-1.", 400)
    if not (0.0 <= threshold <= 1.0):
        return _json_error("Field 'threshold' harus di antara 0 dan 1.", 400)

    service = get_model_service()
    try:
        result = service.predict(text, threshold=threshold)
    except FileNotFoundError as exc:
        return _json_error(str(exc), 503)
    except Exception as exc:
        logger.exception("Prediksi gagal")
        return _json_error(f"Gagal melakukan prediksi: {exc}", 500)
    return jsonify({"ok": True, **result})


@app.errorhandler(404)
def handle_404(_err):
    if request.path.startswith("/api/"):
        return _json_error("Endpoint API tidak ditemukan.", 404)
    return serve_frontend(request.path.lstrip("/"))


@app.errorhandler(405)
def handle_405(_err):
    if request.path.startswith("/api/"):
        return _json_error("Method tidak diizinkan untuk endpoint ini.", 405)
    return serve_frontend(request.path.lstrip("/"))


@app.errorhandler(413)
def handle_413(_err):
    return _json_error("Payload terlalu besar (maksimal 1 MB).", 413)


@app.errorhandler(500)
def handle_500(_err):
    if request.path.startswith("/api/"):
        return _json_error("Terjadi kesalahan internal pada server.", 500)
    return "Terjadi kesalahan internal pada server.", 500


# ========================================================= static frontend
def serve_frontend(path: str):
    """Sajikan hasil export Next.js (frontend/out)."""
    if not OUT_DIR.exists():
        return (
            jsonify(
                {
                    "ok": False,
                    "error": "Frontend belum di-build.",
                    "hint": "Jalankan `npm run build` di folder frontend lalu restart server ini, "
                    "atau gunakan mode dev: `npm run dev` (Next.js :3000 + Flask :5000).",
                }
            ),
            503,
        )

    path = path.strip("/")
    if path:
        # 1) file persis (termasuk aset _next/static)
        candidate = (OUT_DIR / path).resolve()
        try:
            candidate.relative_to(OUT_DIR.resolve())
        except ValueError:
            return "Not found", 404
        if candidate.is_file():
            return send_from_directory(candidate.parent, candidate.name)

        # 2) route export dengan trailingSlash -> <path>/index.html
        dir_index = OUT_DIR / path / "index.html"
        if dir_index.is_file():
            return send_from_directory(dir_index.parent, "index.html")

        # 3) fallback <path>.html
        html_file = OUT_DIR / f"{path}.html"
        if html_file.is_file():
            return send_from_directory(html_file.parent, html_file.name)

    index = OUT_DIR / "index.html"
    if index.is_file():
        return send_from_directory(OUT_DIR, "index.html")
    return "Frontend belum di-build.", 503


@app.get("/")
def index():
    return serve_frontend("")


@app.get("/<path:path>")
def catch_all(path: str):
    if path.startswith("api/"):
        return _json_error("Endpoint API tidak ditemukan.", 404)
    return serve_frontend(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Server monolit Flask + Next.js Deteksi Judol")
    parser.add_argument("--host", default=os.environ.get("HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    parser.add_argument("--debug", action="store_true")
    parser.add_argument(
        "--preload",
        action="store_true",
        help="Muat model IndoBERT & baseline saat startup (default: env PRELOAD_MODEL=1).",
    )
    args = parser.parse_args()

    if args.preload or os.environ.get("PRELOAD_MODEL", "1") == "1":
        logger.info("Preloading model IndoBERT (tanpa training)...")
        get_model_service().preload()
        logger.info("Model siap: %s", get_model_service().status())

    if not OUT_DIR.exists():
        logger.warning(
            "Folder %s belum ada. Jalankan `npm run build` untuk mode monolit produksi, "
            "atau gunakan `npm run dev` untuk pengembangan.",
            OUT_DIR,
        )

    logger.info("Server berjalan di http://%s:%s", args.host, args.port)
    app.run(host=args.host, port=args.port, debug=args.debug, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
