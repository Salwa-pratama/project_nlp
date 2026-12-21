#!/usr/bin/env python3
"""Kumpulkan seluruh data laporan (offline, tanpa training).

Sumber:
- frontend/server/pipeline_artifacts.json  (hasil training yang sudah direkam)
- dataset/dataset.csv                      (statistik live + EDA)
- model/model_indobert_judol               (inference contoh)
- model/model_deteksi_judol.pkl            (baseline TF-IDF + Logistic Regression)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "frontend" / "server"))

from artifacts import load_artifacts  # noqa: E402
from dataset_store import get_dataset_store  # noqa: E402
from model_service import (  # noqa: E402
    baseline_clean_text,
    get_model_service,
    normalize_text,
)

PREPROCESS_DEMO = (
    "  ⭐ 𝗚𝗔𝗖𝗢𝗥 𝗠𝗔𝗫𝗪𝗜𝗡! Daftar di BÁRDI4D sekarang, depo 10K WD 500K "
    "\U0001f631\u200b\u200b https://situs-gacor.xyz/promo  "
)


def _token_length_stats(tokenizer, df) -> dict:
    import numpy as np

    sample_parts = []
    for label in (0, 1):
        part = df[df["label"] == label]
        n = min(len(part), 1500)
        sample_parts.append(part.sample(n=n, random_state=42))
    import pandas as pd

    sample = pd.concat(sample_parts).reset_index(drop=True)
    texts = sample["text_norm"].astype(str).tolist()
    enc = tokenizer(texts, truncation=False, padding=False, add_special_tokens=True)
    lengths = [len(ids) for ids in enc["input_ids"]]

    buckets = [
        (0, 16, "1-16"),
        (17, 32, "17-32"),
        (33, 64, "33-64"),
        (65, 96, "65-96"),
        (97, 128, "97-128"),
        (129, 10**9, ">128"),
    ]
    histogram = []
    for low, high, label in buckets:
        row = {"bucket": label, "min": low, "max": high}
        for cls, name in ((0, "normal"), (1, "judol")):
            cls_lens = [
                n for n, y in zip(lengths, sample["label"].tolist()) if int(y) == cls
            ]
            row[name] = int(sum(1 for n in cls_lens if low <= n <= high))
        row["total"] = row["normal"] + row["judol"]
        histogram.append(row)

    arr = np.asarray(lengths)
    normal_arr = np.asarray(
        [n for n, y in zip(lengths, sample["label"].tolist()) if int(y) == 0]
    )
    judol_arr = np.asarray(
        [n for n, y in zip(lengths, sample["label"].tolist()) if int(y) == 1]
    )

    def desc(a: np.ndarray) -> dict:
        return {
            "mean": round(float(a.mean()), 2),
            "median": float(np.median(a)),
            "p90": float(np.percentile(a, 90)),
            "p95": float(np.percentile(a, 95)),
            "max": int(a.max()),
            "truncated_128": int((a > 128).sum()),
            "truncated_rate": round(float((a > 128).mean()), 4),
        }

    return {
        "sample_size": len(sample),
        "sample_normal": int((sample["label"] == 0).sum()),
        "sample_judol": int((sample["label"] == 1).sum()),
        "includes_special_tokens": True,
        "max_length": 128,
        "histogram": histogram,
        "overall": desc(arr),
        "normal": desc(normal_arr),
        "judol": desc(judol_arr),
    }


def _baseline_eval(df, model_service, artifacts) -> dict | None:
    try:
        import numpy as np
        from sklearn.metrics import (
            accuracy_score,
            confusion_matrix,
            f1_score,
            precision_score,
            recall_score,
        )
        from sklearn.model_selection import train_test_split

        train_df, temp_df = train_test_split(
            df, test_size=0.2, stratify=df["label"], random_state=42
        )
        val_df, test_df = train_test_split(
            temp_df, test_size=0.5, stratify=temp_df["label"], random_state=42
        )
        baseline = model_service._load_baseline()
        if baseline is None:
            return None
        cleaned = test_df["text"].map(baseline_clean_text)
        proba = baseline.predict_proba(cleaned)[:, 1]
        pred = (proba >= 0.5).astype(int)
        y_true = test_df["label"].astype(int).values
        cm = confusion_matrix(y_true, pred, labels=[0, 1])
        tfidf = baseline.named_steps.get("tfidf") if hasattr(baseline, "named_steps") else None
        vocab_size = None
        if tfidf is not None:
            try:
                vocab_size = int(len(tfidf.vocabulary_))
            except Exception:
                vocab_size = None
        split_match = (
            len(train_df) == artifacts["split"]["train"]["total"]
            and len(test_df) == artifacts["split"]["test"]["total"]
        )
        return {
            "model": "TF-IDF + Logistic Regression (class_weight=balanced)",
            "vocab_size": vocab_size,
            "accuracy": round(float(accuracy_score(y_true, pred)), 4),
            "precision_1": round(float(precision_score(y_true, pred, zero_division=0)), 4),
            "recall_1": round(float(recall_score(y_true, pred, zero_division=0)), 4),
            "f1_1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
            "f1_macro": round(float(f1_score(y_true, pred, average="macro", zero_division=0)), 4),
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
            "split_match_artifacts": bool(split_match),
            "test_size": int(len(test_df)),
            "evaluated_live": True,
        }
    except Exception as exc:  # pragma: no cover
        return {"error": str(exc)}


def collect() -> dict:
    artifacts = load_artifacts()
    stats = get_dataset_store().stats()
    svc = get_model_service()
    svc.preload()

    preprocess_demo = svc.preprocess_steps(PREPROCESS_DEMO)
    preprocess_demo["baseline_clean_text"] = baseline_clean_text(PREPROCESS_DEMO)

    predictions = []
    for text in artifacts["prediction_examples"]:
        r = svc.predict(text, 0.5)
        r70 = svc.predict(text, 0.7)
        predictions.append(
            {
                "text": text,
                "normalized_text": r["normalized_text"],
                "tokens": r["tokens"],
                "token_count": r["token_count"],
                "pred_label": r["prediction"]["label"],
                "pred_name": r["prediction"]["label_name"],
                "prob_judol": r["prediction"]["prob_judol"],
                "prob_normal": r["prediction"]["prob_normal"],
                "confidence": r["prediction"]["confidence"],
                "label_at_0_7": r70["prediction"]["label"],
                "baseline_prob_judol": (r.get("baseline") or {}).get("prob_judol"),
                "baseline_label": (r.get("baseline") or {}).get("label"),
                "baseline_available": (r.get("baseline") or {}).get("available", False),
                "latency_ms": r["latency_ms"],
            }
        )

    dedup = get_dataset_store()._load_dedup_df()
    token_stats = _token_length_stats(svc._load_tokenizer(), dedup)
    baseline_eval = _baseline_eval(dedup, svc, artifacts)

    return {
        "artifacts": artifacts,
        "dataset_stats": stats,
        "preprocess_demo": preprocess_demo,
        "predictions": predictions,
        "token_stats": token_stats,
        "baseline_eval": baseline_eval,
    }


if __name__ == "__main__":
    data = collect()
    out = Path(__file__).resolve().with_name("report_data.json")
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print("report_data.json ditulis:", out)
    print("baseline:", data["baseline_eval"])
    print("token:", data["token_stats"]["overall"])
    for p in data["predictions"]:
        print(p["pred_name"], p["prob_judol"], p["baseline_prob_judol"], p["latency_ms"], p["text"][:45])
