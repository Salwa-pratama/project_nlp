"""Artefak pipeline training IndoBERT (direkam dari train/train_bert.ipynb).

Nilai-nilai di file JSON adalah hasil training yang sudah dijalankan di notebook
(GPU). Backend TIDAK melakukan training ulang; file ini hanya menyajikan
informasi pipeline, metrik, dan konfigurasi.
"""

from __future__ import annotations

import json
from pathlib import Path

ARTIFACTS_PATH = Path(__file__).resolve().with_name("pipeline_artifacts.json")


def load_artifacts() -> dict:
    with ARTIFACTS_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)
