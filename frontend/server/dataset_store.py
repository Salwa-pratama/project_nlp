"""Statistik dataset live dari dataset/dataset.csv.

Dihitung sekali lalu di-cache di memori (lazy). Ringan: hanya pandas +
Counter; tidak menyentuh proses training.
"""

from __future__ import annotations

import re
import threading
from collections import Counter

import pandas as pd

from model_service import DATASET_PATH, normalize_text

STOPWORDS = {
    "yang", "dan", "di", "ini", "itu", "aku", "gue", "gw", "lu", "lo", "kamu", "kita", "kami",
    "mereka", "dengan", "untuk", "dari", "ke", "pada", "dalam", "akan", "sudah", "udah",
    "juga", "aja", "saja", "ya", "yaa", "yg", "ga", "gak", "nggak", "enggak", "ngga", "tidak",
    "bukan", "ada", "adalah", "jadi", "jadi", "kalau", "kalo", "klo", "sama", "sama", "bisa",
    "bgt", "banget", "bang", "kak", "min", "nih", "sih", "deh", "dong", "kok", "kan", "lah",
    "pun", "nya", "the", "and", "to", "of", "is", "in", "it", "you", "my", "me", "we", "for",
    "tapi", "tapi", "atau", "karna", "karena", "lagi", "lagi", "dah", "dah", "udh", "sdh",
    "masih", "sangat", "lebih", "paling", "banyak", "semua", "setiap", "tiap", "buat", "bagi",
    "seperti", "kayak", "kaya", "sperti", "emang", "memang", "memang", "memang", "sih",
    "wkwk", "wkwkwk", "wk", "haha", "hehe", "hmm", "oh", "eh", "ah", "hah", "sih", "dong",
    "gimana", "gmn", "knp", "kenapa", "apa", "apakah", "siapa", "dimana", "mana", "kapan",
    "berapa", "boleh", "harus", "mau", "ingin", "pengen", "pingin", "lagi", "terus", "trus",
    "lalu", "kemudian", "terus", "sudah", "belum", "blm", "blum", "pernah", "sering", "selalu",
    "kadang", "kalo", "jika", "bila", "biar", "supaya", "agar", "biar", "sampai", "sampe",
    "sama", "dengan", "tanpa", "sambil", "sambil", "para", "si", "sang", "punya", "pnya",
}

TOKEN_RE = re.compile(r"[a-z0-9]{3,}")


def _histogram(lengths: list[int], buckets: list[tuple[int, int, str]]) -> list[dict]:
    result = []
    for low, high, label in buckets:
        count = sum(1 for n in lengths if low <= n <= high)
        result.append({"bucket": label, "min": low, "max": high, "count": count})
    return result


def _top_tokens(texts: pd.Series, top_n: int = 12) -> list[dict]:
    counter: Counter = Counter()
    for text in texts.values:
        for token in TOKEN_RE.findall(str(text)):
            if token in STOPWORDS or token.isdigit():
                continue
            counter[token] += 1
    return [{"token": tok, "count": count} for tok, count in counter.most_common(top_n)]


def _sample_rows(df: pd.DataFrame, per_class: int = 8) -> list[dict]:
    rng_df = df.sample(frac=1.0, random_state=42)
    rows = []
    for label in (0, 1):
        subset = rng_df[rng_df["label"] == label].head(per_class)
        for idx, row in subset.iterrows():
            rows.append(
                {
                    "id": int(idx),
                    "label": int(row["label"]),
                    "text": str(row["text"]),
                    "text_norm": str(row["text_norm"]),
                }
            )
    return rows


class DatasetStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._df: pd.DataFrame | None = None
        self._dedup_df: pd.DataFrame | None = None
        self._stats: dict | None = None

    def _load_df(self) -> pd.DataFrame:
        if self._df is None:
            raw = pd.read_csv(DATASET_PATH)
            raw = raw.dropna(subset=["text", "label"]).copy()
            raw["label"] = raw["label"].astype(int)
            raw["text"] = raw["text"].astype(str)
            raw["text_norm"] = raw["text"].map(normalize_text)
            raw = raw[raw["text_norm"].str.len() > 0].copy()
            self._df = raw.reset_index(drop=True)
        return self._df

    def _load_dedup_df(self) -> pd.DataFrame:
        """Data unik siap split: buang label konflik lalu dedup text_norm."""
        if self._dedup_df is None:
            df = self._load_df()
            conflict_mask = df.groupby("text_norm")["label"].transform("nunique") > 1
            dedup = df[~conflict_mask].drop_duplicates(subset=["text_norm"]).reset_index(drop=True)
            self._dedup_df = dedup
        return self._dedup_df

    def _compute_stats(self) -> dict:
        from artifacts import load_artifacts

        artifacts = load_artifacts()
        raw_csv = pd.read_csv(DATASET_PATH)
        df = self._load_df()
        dedup = self._load_dedup_df()

        conflict_mask = df.groupby("text_norm")["label"].transform("nunique") > 1
        conflicting_count = int(df.loc[conflict_mask, "text_norm"].nunique())
        label_counts_after = dedup["label"].value_counts().to_dict()
        normal_texts = dedup[dedup["label"] == 0]["text_norm"]
        judol_texts = dedup[dedup["label"] == 1]["text_norm"]

        char_buckets = [
            (0, 20, "0-20"),
            (21, 50, "21-50"),
            (51, 100, "51-100"),
            (101, 200, "101-200"),
            (201, 500, "201-500"),
            (501, 10**9, "500+"),
        ]
        word_buckets = [
            (1, 5, "1-5"),
            (6, 10, "6-10"),
            (11, 20, "11-20"),
            (21, 40, "21-40"),
            (41, 10**9, "41+"),
        ]

        char_lengths = dedup["text_norm"].str.len().tolist()
        word_lengths = dedup["text_norm"].str.split().str.len().tolist()
        normal_char = normal_texts.str.len().tolist()
        judol_char = judol_texts.str.len().tolist()

        avg_len_normal = float(sum(normal_char) / max(len(normal_char), 1))
        avg_len_judol = float(sum(judol_char) / max(len(judol_char), 1))

        manifest = []
        for rel in [
            "model/model_indobert_judol/model.safetensors",
            "model/model_indobert_judol/config.json",
            "model/model_indobert_judol/tokenizer.json",
            "model/model_indobert_judol/tokenizer_config.json",
            "model/model_deteksi_judol.pkl",
            "dataset/dataset.csv",
        ]:
            p = DATASET_PATH.parent.parent / rel
            manifest.append(
                {
                    "path": rel,
                    "exists": p.exists(),
                    "size_bytes": p.stat().st_size if p.exists() else 0,
                    "modified": (
                        __import__("datetime").datetime.fromtimestamp(p.stat().st_mtime).isoformat()
                        if p.exists()
                        else None
                    ),
                }
            )

        dedup["char_len"] = dedup["text_norm"].str.len()
        dedup["word_len"] = dedup["text_norm"].str.split().str.len()

        eda = {
            "char_length_histogram": _histogram(char_lengths, char_buckets),
            "word_length_histogram": _histogram(word_lengths, word_buckets),
            "char_length_by_class": {
                "normal": _histogram(normal_char, char_buckets),
                "judol": _histogram(judol_char, char_buckets),
            },
            "avg_char_length": {
                "all": round(sum(char_lengths) / len(char_lengths), 2),
                "normal": round(avg_len_normal, 2),
                "judol": round(avg_len_judol, 2),
            },
            "avg_word_length": {
                "all": round(sum(word_lengths) / len(word_lengths), 2),
                "normal": round(float(normal_texts.str.split().str.len().mean()), 2),
                "judol": round(float(judol_texts.str.split().str.len().mean()), 2),
            },
            "median_char_length": int(dedup["char_len"].median()),
            "median_word_length": int(dedup["word_len"].median()),
            "top_tokens_normal": _top_tokens(normal_texts),
            "top_tokens_judol": _top_tokens(judol_texts),
        }

        return {
            "raw": {
                "rows": int(len(raw_csv)),
                "columns": list(raw_csv.columns),
                "label_counts": {
                    str(k): int(v) for k, v in raw_csv["label"].value_counts().sort_index().items()
                },
                "missing": {
                    str(k): int(v)
                    for k, v in raw_csv.isna().sum().items()
                },
                "duplicate_texts": int(raw_csv["text"].duplicated().sum()),
                "sample_rows": [
                    {
                        "text": str(row["text"]),
                        "label": int(row["label"]),
                        "text_preprocessed": (
                            None if pd.isna(row["text_preprocessed"]) else str(row["text_preprocessed"])
                        ),
                    }
                    for _, row in raw_csv.head(8).iterrows()
                ],
            },
            "cleaning": {
                "rows_loaded": int(len(df)),
                "rows_after_dropna": int(len(raw_csv.dropna(subset=["text", "label"]))),
                "conflicting_texts": conflicting_count,
                "rows_after_dedup": int(len(dedup)),
                "removed_rows": int(len(df) - len(dedup)),
                "label_counts_after_dedup": {
                    "0": int(label_counts_after.get(0, 0)),
                    "1": int(label_counts_after.get(1, 0)),
                },
                "proportions_after_dedup": {
                    "0": round(label_counts_after.get(0, 0) / len(dedup), 4),
                    "1": round(label_counts_after.get(1, 0) / len(dedup), 4),
                },
                "duplicate_ratio": round(1 - len(dedup) / len(df), 4),
            },
            "split": artifacts["split"],
            "eda": eda,
            "samples": _sample_rows(dedup, per_class=8),
            "artifacts": manifest,
        }

    def stats(self) -> dict:
        if self._stats is None:
            with self._lock:
                if self._stats is None:
                    self._stats = self._compute_stats()
        return self._stats

    def samples(
        self,
        label: str = "all",
        query: str = "",
        offset: int = 0,
        limit: int = 20,
    ) -> dict:
        with self._lock:
            df = self._load_dedup_df()[["text", "label", "text_norm"]].copy()

        if label in ("0", "1"):
            df = df[df["label"] == int(label)]
        if query.strip():
            q = query.strip()
            mask = df["text"].str.contains(q, case=False, regex=False, na=False) | df[
                "text_norm"
            ].str.contains(q, case=False, regex=False, na=False)
            df = df[mask]

        total = int(len(df))
        offset = max(0, int(offset))
        limit = min(max(1, int(limit)), 100)
        page = df.iloc[offset : offset + limit]
        return {
            "total": total,
            "offset": offset,
            "limit": limit,
            "label": label,
            "query": query,
            "items": [
                {
                    "id": int(idx),
                    "text": str(row["text"]),
                    "text_norm": str(row["text_norm"]),
                    "label": int(row["label"]),
                }
                for idx, row in page.iterrows()
            ],
        }


_store: DatasetStore | None = None
_store_lock = threading.Lock()


def get_dataset_store() -> DatasetStore:
    global _store
    if _store is None:
        with _store_lock:
            if _store is None:
                _store = DatasetStore()
    return _store
