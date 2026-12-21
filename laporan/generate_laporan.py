#!/usr/bin/env python3
"""Generator Laporan PDF — Deteksi Promosi Judi Online dengan IndoBERT.

Menjalankan ulang:
    .venv/bin/python laporan/generate_laporan.py

Skrip ini:
1. Membaca statistik dataset live, artefak training (frontend/server/pipeline_artifacts.json),
   dan menjalankan inference model tersimpan (tanpa training).
2. Membuat grafik-grafik (matplotlib) ke laporan/assets/.
3. Menyusun laporan ilmiah BAB I–III + daftar pustaka + lampiran dengan ReportLab
   dan menyimpannya sebagai laporan/Laporan_Deteksi_Judol_IndoBERT.pdf.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from reportlab.platypus import NextPageTemplate, PageBreak, Spacer  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402

from report_data import collect  # noqa: E402
from report_charts import generate_all  # noqa: E402
from report_layout import ReportDoc, ReportLayout  # noqa: E402
from report_bab1 import build_abstrak, build_bab1  # noqa: E402
from report_bab2a import build_bab2a  # noqa: E402
from report_bab2b import build_bab2b  # noqa: E402
from report_bab3 import build_bab3, build_daftar_pustaka, build_lampiran  # noqa: E402

OUT_PDF = HERE / "Laporan_Deteksi_Judol_IndoBERT.pdf"
ASSETS = HERE / "assets"


def main() -> None:
    started = time.time()
    print("[1/4] Mengumpulkan data (dataset, artefak, inference model, baseline) ...")
    data = collect()
    (HERE / "report_data.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("[2/4] Membuat grafik ...")
    figures = generate_all(data, ASSETS)
    print(f"      {len(figures)} grafik dibuat di {ASSETS}")

    print("[3/4] Menyusun dokumen PDF ...")
    L = ReportLayout(data, ASSETS, OUT_PDF)
    story = [NextPageTemplate("normal"), PageBreak()]

    build_abstrak(L, story)

    # Daftar isi
    L.front_title(story, "DAFTAR ISI")
    story.append(Spacer(1, 2))
    story.append(L.toc)
    story.append(PageBreak())

    build_bab1(L, story)
    build_bab2a(L, story)
    build_bab2b(L, story)
    build_bab3(L, story)
    build_daftar_pustaka(L, story)
    build_lampiran(L, story)

    print("[4/4] Render PDF (multi-pass untuk nomor halaman daftar isi) ...")
    doc = ReportDoc(str(OUT_PDF), L)
    doc.multiBuild(story)

    # Validasi ringan
    size_kb = OUT_PDF.stat().st_size / 1024
    pages = None
    try:
        from pypdf import PdfReader

        pages = len(PdfReader(str(OUT_PDF)).pages)
    except Exception:
        pass
    print(f"Selesai: {OUT_PDF} ({size_kb:.1f} KB, {pages} halaman) dalam {time.time() - started:.1f} detik")
    print(f"Grafik: {len(figures)} gambar | Tabel: {L.tbl_no} (bab terakhir) | "
          f"Laporan memuat {len(data['predictions'])} contoh prediksi live.")


if __name__ == "__main__":
    main()
