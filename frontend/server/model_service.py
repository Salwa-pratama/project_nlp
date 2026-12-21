"""Layanan model: preprocessing, IndoBERT inference, dan baseline TF-IDF.

Model IndoBERT dan baseline sudah tersimpan di folder `model/`.
Tidak ada proses training di modul ini — hanya load & inference.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
import unicodedata
from pathlib import Path

import joblib
import torch

logger = logging.getLogger(__name__)

FRONTEND_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_DIR = FRONTEND_DIR.parent

MODEL_DIR = Path(os.environ.get("JUDOL_MODEL_DIR", WORKSPACE_DIR / "model" / "model_indobert_judol"))
BASELINE_PATH = Path(
    os.environ.get("JUDOL_BASELINE_PATH", WORKSPACE_DIR / "model" / "model_deteksi_judol.pkl")
)
DATASET_PATH = Path(os.environ.get("JUDOL_DATASET_PATH", WORKSPACE_DIR / "dataset" / "dataset.csv"))

MAX_LEN = 128
MODEL_LABEL = "IndoBERT Fine-tuned (indobert-base-p1)"
BASELINE_LABEL = "TF-IDF + Logistic Regression"

URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff]")


def unicode_step(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text))
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def normalize_text(text: str) -> str:
    """Normalisasi ringan BERT-friendly, identik dengan notebook training."""
    text = unicode_step(text)
    text = text.lower()
    text = URL_RE.sub(" ", text)
    text = ZERO_WIDTH_RE.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def baseline_clean_text(text: str) -> str:
    """Preprocessing untuk baseline TF-IDF + Logistic Regression."""
    if text is None:
        return ""
    text = unicodedata.normalize("NFKD", str(text)).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text, flags=re.MULTILINE)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


class ModelService:
    """Memuat model secara lazy dan thread-safe."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tokenizer = None
        self._model = None
        self._baseline = None
        self._baseline_failed = False
        self._load_error: str | None = None
        self._device = "cpu"

    # ------------------------------------------------------------------ load
    def _load_tokenizer(self):
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
        return self._tokenizer

    def _load_model(self):
        if self._model is None:
            from transformers import AutoModelForSequenceClassification

            if not MODEL_DIR.exists():
                raise FileNotFoundError(
                    f"Folder model IndoBERT tidak ditemukan di {MODEL_DIR}. "
                    "Pastikan model/model_indobert_judol tersedia."
                )
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            tokenizer = self._load_tokenizer()
            model = AutoModelForSequenceClassification.from_pretrained(
                str(MODEL_DIR), local_files_only=True
            )
            model.to(self._device)
            model.eval()
            self._model = model
            logger.info("IndoBERT dimuat di device=%s (vocab=%s)", self._device, tokenizer.vocab_size)
        return self._model

    def _load_baseline(self):
        if self._baseline is None and not self._baseline_failed:
            try:
                if not BASELINE_PATH.exists():
                    raise FileNotFoundError(f"Baseline tidak ditemukan: {BASELINE_PATH}")
                self._baseline = joblib.load(BASELINE_PATH)
                logger.info("Baseline TF-IDF + Logistic Regression dimuat.")
            except Exception as exc:  # pragma: no cover - tergantung artefak
                self._baseline_failed = True
                logger.warning("Gagal memuat baseline: %s", exc)
        return self._baseline

    def preload(self) -> None:
        """Muat semua komponen di awal (opsional, dipanggil dari startup)."""
        with self._lock:
            try:
                self._load_tokenizer()
                self._load_model()
                self._load_baseline()
            except Exception as exc:  # pragma: no cover
                self._load_error = str(exc)
                logger.exception("Preload model gagal: %s", exc)

    # ----------------------------------------------------------------- info
    @property
    def device(self) -> str:
        return self._device

    def status(self) -> dict:
        tokenizer_ready = self._tokenizer is not None
        model_ready = self._model is not None
        baseline_ready = self._baseline is not None
        return {
            "model_dir": str(MODEL_DIR),
            "model_dir_exists": MODEL_DIR.exists(),
            "baseline_path": str(BASELINE_PATH),
            "baseline_exists": BASELINE_PATH.exists(),
            "dataset_path": str(DATASET_PATH),
            "dataset_exists": DATASET_PATH.exists(),
            "model_loaded": model_ready,
            "tokenizer_loaded": tokenizer_ready,
            "baseline_loaded": baseline_ready,
            "baseline_failed": self._baseline_failed,
            "device": self._device,
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "load_error": self._load_error,
        }

    def tokenize_info(self, text: str) -> dict:
        with self._lock:
            tokenizer = self._load_tokenizer()
            normalized = normalize_text(text)
            tokens = tokenizer.tokenize(normalized)
            return {
                "normalized_text": normalized,
                "tokens": tokens,
                "token_count": len(tokens),
                "truncated": len(tokens) > MAX_LEN - 2,
                "max_length": MAX_LEN,
            }

    # ------------------------------------------------------------ preprocess
    def preprocess_steps(self, text: str) -> dict:
        original = str(text)
        after_unicode = unicode_step(original)
        after_lower = after_unicode.lower()
        after_url = URL_RE.sub(" ", after_lower)
        after_zero_width = ZERO_WIDTH_RE.sub("", after_url)
        normalized = re.sub(r"\s+", " ", after_zero_width).strip()
        baseline_clean = baseline_clean_text(original)

        token_info = None
        try:
            token_info = self.tokenize_info(original)
        except Exception as exc:  # pragma: no cover
            logger.warning("Tokenisasi gagal: %s", exc)

        return {
            "original": original,
            "steps": [
                {
                    "key": "unicode",
                    "title": "Normalisasi NFKD + buang combining mark",
                    "description": "Mengubah font unicode bergaya (mis. 𝗕𝗔𝗥𝗗𝗜𝟰𝗗 → BARDI4D).",
                    "result": after_unicode,
                },
                {
                    "key": "lowercase",
                    "title": "Case folding (lowercase)",
                    "description": "IndoBERT bersifat uncased.",
                    "result": after_lower,
                },
                {
                    "key": "url",
                    "title": "Hapus URL",
                    "description": "Regex http(s):// dan www. dibuang.",
                    "result": after_url,
                },
                {
                    "key": "zero_width",
                    "title": "Hapus zero-width & karakter arah teks",
                    "description": "Karakter tak terlihat yang sering dipakai untuk obfuscation.",
                    "result": after_zero_width,
                },
                {
                    "key": "whitespace",
                    "title": "Rapikan spasi",
                    "description": "Spasi berlebih diubah menjadi satu spasi lalu di-trim.",
                    "result": normalized,
                },
            ],
            "normalized_text": normalized,
            "baseline_clean_text": baseline_clean,
            "original_length": len(original),
            "normalized_length": len(normalized),
            "tokenization": token_info,
        }

    # -------------------------------------------------------------- predict
    def predict(self, text: str, threshold: float = 0.5) -> dict:
        threshold = float(min(max(threshold, 0.0), 1.0))
        started = time.perf_counter()

        with self._lock:
            tokenizer = self._load_tokenizer()
            model = self._load_model()
            baseline = self._load_baseline()
            self._load_error = None

            normalized = normalize_text(text)
            raw_tokens = tokenizer.tokenize(normalized)
            encoded = tokenizer(
                normalized,
                truncation=True,
                max_length=MAX_LEN,
                padding=True,
                return_tensors="pt",
            )
            encoded = {k: v.to(self._device) for k, v in encoded.items()}

            with torch.no_grad():
                logits = model(**encoded).logits
                probs = torch.softmax(logits, dim=-1)[0].detach().cpu().tolist()

            prob_normal = float(probs[0])
            prob_judol = float(probs[1])
            pred = 1 if prob_judol >= threshold else 0

            baseline_result = None
            if baseline is not None:
                try:
                    cleaned = baseline_clean_text(text)
                    base_proba = baseline.predict_proba([cleaned])[0]
                    base_judol = float(base_proba[1])
                    baseline_result = {
                        "available": True,
                        "model": BASELINE_LABEL,
                        "label": int(base_judol >= threshold),
                        "label_name": "Judol" if base_judol >= threshold else "Normal",
                        "prob_judol": round(base_judol, 6),
                        "prob_normal": round(float(base_proba[0]), 6),
                        "cleaned_text": cleaned,
                        "agrees_with_bert": bool((base_judol >= threshold) == bool(pred)),
                    }
                except Exception as exc:  # pragma: no cover
                    logger.warning("Prediksi baseline gagal: %s", exc)
                    baseline_result = {"available": False, "model": BASELINE_LABEL, "error": str(exc)}
            else:
                baseline_result = {"available": False, "model": BASELINE_LABEL}

            latency_ms = (time.perf_counter() - started) * 1000

            return {
                "text": text,
                "normalized_text": normalized,
                "tokens": raw_tokens[:MAX_LEN - 2],
                "token_count": len(raw_tokens),
                "truncated": len(raw_tokens) > MAX_LEN - 2,
                "max_length": MAX_LEN,
                "threshold": threshold,
                "prediction": {
                    "label": pred,
                    "label_name": "Judol" if pred == 1 else "Normal",
                    "is_judol": pred == 1,
                    "prob_judol": round(prob_judol, 6),
                    "prob_normal": round(prob_normal, 6),
                    "confidence": round(max(prob_judol, prob_normal), 6),
                },
                "baseline": baseline_result,
                "latency_ms": round(latency_ms, 2),
                "model": {
                    "name": MODEL_LABEL,
                    "base_model": MODEL_ARTIFACT_NAME,
                    "device": self._device,
                    "max_length": MAX_LEN,
                },
            }


MODEL_ARTIFACT_NAME = "indobenchmark/indobert-base-p1"

_service: ModelService | None = None
_service_lock = threading.Lock()


def get_model_service() -> ModelService:
    global _service
    if _service is None:
        with _service_lock:
            if _service is None:
                _service = ModelService()
    return _service
