#!/usr/bin/env python3
"""Diagram (matplotlib) untuk arsitektur, pipeline 12 langkah, dan preprocessing."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from report_charts import (
    AMBER,
    BLUE,
    GREEN,
    GRID,
    MUTED,
    NAVY,
    PURPLE,
    RED,
    SLATE,
    TEAL,
    _card,
    _save,
    clean_label,
)


def _wrap(text: str, width: int, max_lines: int = 4) -> list[str]:
    words = clean_label(text, 400).split()
    lines, line = [], ""
    for w in words:
        if len(line) + len(w) + 1 > width:
            lines.append(line)
            line = w
        else:
            line = (line + " " + w).strip()
    if line:
        lines.append(line)
    return lines[:max_lines]


def _arrow(ax, p1, p2, color=MUTED, lw=1.2, style="-|>", rad=0.0, ls="-"):
    ax.add_patch(
        FancyArrowPatch(
            p1,
            p2,
            arrowstyle=style,
            mutation_scale=11,
            color=color,
            lw=lw,
            linestyle=ls,
            connectionstyle=f"arc3,rad={rad}",
            zorder=5,
        )
    )


# ---------------------------------------------------------------------------
def fig_architecture(data, assets: Path) -> None:
    fig, ax = plt.subplots(figsize=(12.0, 6.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(19, 100)
    ax.axis("off")

    # ---------------- Panel offline (kiri) ----------------
    _card(ax, 1.5, 23, 47, 75, fc="#f8fafc", ec="#cbd5e1", rad=0.015)
    ax.text(4, 94.5, "A. PIPELINE OFFLINE (TRAINING)", fontsize=9.5, fontweight="bold", color=NAVY)
    ax.text(4, 90.6, "Dijalankan sekali di notebook, model disimpan ke disk", fontsize=6.8,
            color=MUTED, style="italic")
    offline = [
        ("dataset.csv", "45.592 komentar mentah\n(kolom text, label)", "#e0f2fe", BLUE),
        ("Load & EDA", "cek jumlah, distribusi label,\nmissing value, duplikat", "#e0f2fe", BLUE),
        ("Normalisasi ringan", "NFKD → lowercase → hapus URL\n→ hapus zero-width → trim", "#ccfbf1", TEAL),
        ("Deduplikasi + konflik", "buang label bertentangan,\n34.204 teks unik", "#ccfbf1", TEAL),
        ("Split stratified", "27.363 train · 3.420 val\n3.421 test (random_state 42)", "#ede9fe", PURPLE),
        ("Tokenisasi WordPiece", "max_length 128 · batch 16\npadding & truncation", "#ede9fe", PURPLE),
        ("Fine-tuning IndoBERT", "indobert-base-p1 · 3 epoch\nAdamW · class weight", "#fef3c7", AMBER),
        ("Seleksi checkpoint", "checkpoint val F1-macro terbaik\n= 0,9870 (epoch 3)", "#fef3c7", AMBER),
    ]
    xs = [4.0, 26.0]
    w, h = 19.5, 11.2
    ys = [75.5, 58.0, 40.5, 23.2 + 0.0]
    ys = [76.0, 57.5, 39.0, 24.8]
    for i, (title, desc, fc, ec) in enumerate(offline):
        row, col = divmod(i, 2)
        x, y = xs[col], ys[row]
        _card(ax, x, y, w, h, fc=fc, ec=ec, lw=1.2, rad=0.5)
        ax.text(x + w / 2, y + h - 3.2, title, ha="center", va="center", fontsize=7.9,
                fontweight="bold", color=NAVY)
        for k, line in enumerate(desc.split("\n")):
            ax.text(x + w / 2, y + h - 6.5 - k * 2.7, line, ha="center", va="center",
                    fontsize=6.4, color=SLATE)
        if col == 0:
            _arrow(ax, (x + w + 0.3, y + h / 2), (xs[1] - 0.3, y + h / 2))
        if row < 3:
            # panah dari kartu kanan baris ini ke kartu kiri baris berikutnya
            x0, y0 = xs[1] + 4.0, y + 0.2
            x1, y1 = xs[0] + w - 4.0, ys[row + 1] + h + 0.2
            _arrow(ax, (x0, y0), (x1, y1), rad=-0.28)

    # ---------------- Panel online (kanan) ----------------
    _card(ax, 51.5, 23, 47, 75, fc="#f8fafc", ec="#cbd5e1", rad=0.015)
    ax.text(54, 94.5, "B. PIPELINE ONLINE (INFERENCE)", fontsize=9.5, fontweight="bold", color=NAVY)
    ax.text(54, 90.6, "Monolith Flask + Next.js, tanpa training ulang", fontsize=6.8,
            color=MUTED, style="italic")

    _card(ax, 54, 75.5, 19.5, 11.2, fc="#e0f2fe", ec=BLUE, lw=1.2, rad=0.5)
    ax.text(63.75, 83.7, "Browser — Next.js UI", ha="center", fontsize=7.9, fontweight="bold", color=NAVY)
    ax.text(63.75, 79.9, "Dashboard, Dataset, Pipeline,\nEvaluasi, Prediksi", ha="center",
            fontsize=6.4, color=SLATE)

    _card(ax, 78, 75.5, 19.5, 11.2, fc="#ccfbf1", ec=TEAL, lw=1.2, rad=0.5)
    ax.text(87.75, 83.7, "Flask /api/predict", ha="center", fontsize=7.9, fontweight="bold", color=NAVY)
    ax.text(87.75, 79.9, "validasi input, threshold,\nrespons JSON", ha="center",
            fontsize=6.4, color=SLATE)
    _arrow(ax, (73.8, 81.1), (77.7, 81.1))
    ax.text(75.75, 83.0, "POST", ha="center", fontsize=6.2, color=MUTED)

    # Layanan model
    _card(ax, 78, 48.5, 19.5, 23.2, fc="#f1f5f9", ec="#94a3b8", lw=1.2, rad=0.5)
    ax.text(87.75, 69.4, "Layanan Model", ha="center", fontsize=8.2, fontweight="bold", color=NAVY)
    ax.text(87.75, 66.6, "model_service.py (lazy load)", ha="center", fontsize=6.0,
            color=MUTED, style="italic")
    inner = [
        ("1 · Preprocessing", "normalize_text()", "#ede9fe"),
        ("2 · Tokenizer WordPiece", "max_length 128", "#ede9fe"),
        ("3 · IndoBERT fine-tuned", "softmax → P(Normal), P(Judol)", "#fef3c7"),
        ("4 · Baseline", "TF-IDF + Logistic Regression", "#e0f2fe"),
    ]
    for k, (t1, t2, fc) in enumerate(inner):
        yy = 60.0 - k * 3.65
        _card(ax, 79.4, yy, 16.7, 3.15, fc=fc, ec="#cbd5e1", lw=0.8, rad=0.3)
        ax.text(87.75, yy + 2.0, t1, ha="center", fontsize=6.3, fontweight="bold", color=NAVY)
        ax.text(87.75, yy + 0.78, t2, ha="center", fontsize=5.6, color=SLATE)
    _arrow(ax, (87.75, 75.2), (87.75, 72.0))

    # Threshold + respons
    _card(ax, 54, 46.0, 19.5, 25.7, fc="#ffe4e6", ec=RED, lw=1.2, rad=0.45)
    ax.text(63.75, 69.9, "Threshold & Respons", ha="center", fontsize=8.2, fontweight="bold", color=NAVY)
    lines = [
        ("τ = 0,50 (default)", "bisa diubah 0,05–0,95 di UI", "#be123c"),
        ("P(Judol) ≥ τ → Judol", "selain itu → Normal", NAVY),
        ("JSON:", "label, prob_judol, prob_normal,\nconfidence, token, latensi, baseline", SLATE),
    ]
    yy = 65.8
    for k, (a, b, c) in enumerate(lines):
        ax.text(55.4, yy, a, fontsize=6.9, fontweight="bold", color=c)
        for j, ln in enumerate(b.split("\n")):
            ax.text(55.4, yy - 2.5 - j * 2.2, ln, fontsize=5.8, color=SLATE)
        yy -= 6.0 if k < 2 else 0
    _arrow(ax, (77.7, 60.1), (73.7, 60.1))
    ax.text(75.7, 62.0, "P(Judol)", ha="center", fontsize=6.0, color=MUTED)
    _arrow(ax, (55.3, 71.9), (55.3, 75.3), rad=0.0)
    ax.text(56.5, 73.6, "render", fontsize=5.9, color=MUTED)

    # Artefak model
    _card(ax, 54, 28.5, 43.5, 13.0, fc="#fff7ed", ec=AMBER, lw=1.2, rad=0.45)
    ax.text(75.75, 39.0, "Model tersimpan di disk (artefak hasil training offline)",
            ha="center", fontsize=7.6, fontweight="bold", color=NAVY)
    ax.text(75.75, 35.6, "model/model_indobert_judol/   (config.json, model.safetensors, tokenizer)",
            ha="center", fontsize=6.3, color=SLATE)
    ax.text(75.75, 32.5, "model/model_deteksi_judol.pkl   (baseline TF-IDF + Logistic Regression)",
            ha="center", fontsize=6.3, color=SLATE)
    _arrow(ax, (84.0, 41.8), (84.0, 48.3), color=AMBER, ls=(0, (3, 2)), lw=1.3)
    ax.text(84.9, 45.2, "dimuat sekali", fontsize=5.8, color=AMBER, style="italic")

    # panah dari offline ke artefak
    _arrow(ax, (48.8, 69.0), (53.8, 35.0), color=AMBER, ls=(0, (3, 2)), lw=1.2, rad=0.15)
    ax.text(36.5, 21.0, "Model hasil training dipakai ulang untuk inference — tidak ada retraining.",
            fontsize=6.8, color=AMBER, style="italic")
    _save(fig, assets, "fig_architecture.png")


# ---------------------------------------------------------------------------
def fig_pipeline_overview(data, assets: Path) -> None:
    steps = data["artifacts"]["pipeline_steps"]
    titles = [
        "Load Dataset & EDA",
        "Normalisasi Teks",
        "Deduplikasi & Konflik",
        "Split Stratified",
        "Class Weight",
        "Tokenisasi & Dataset",
        "Load Model & Optimizer",
        "Training & Checkpoint",
        "Evaluasi Data Test",
        "Threshold Tuning",
        "Simpan Model",
        "Inference Komentar",
    ]
    colors = ["#e0f2fe", "#ccfbf1", "#ccfbf1", "#ede9fe", "#ede9fe", "#ede9fe",
              "#fef3c7", "#fef3c7", "#ffe4e6", "#ffe4e6", "#dcfce7", "#dcfce7"]
    edges = [BLUE, TEAL, TEAL, PURPLE, PURPLE, PURPLE, AMBER, AMBER, RED, RED, GREEN, GREEN]
    fig, ax = plt.subplots(figsize=(11.8, 5.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    for i, step in enumerate(steps[:12]):
        row, col = divmod(i, 4)
        x = 2 + col * 24.5
        y = 69 - row * 32
        _card(ax, x, y, 22.8, 25.5, fc=colors[i], ec=edges[i], lw=1.2, rad=0.6)
        ax.add_patch(plt.Circle((x + 2.7, y + 20.9), 1.55, color=edges[i], zorder=3))
        ax.text(x + 2.7, y + 20.9, str(step["id"]), ha="center", va="center",
                fontsize=7.0, fontweight="bold", color="white", zorder=4)
        ax.text(x + 4.9, y + 20.9, titles[i], va="center", fontsize=7.2,
                fontweight="bold", color=NAVY)
        for k, ln in enumerate(_wrap(step["summary"], 33, 5)):
            ax.text(x + 1.5, y + 15.8 - k * 2.9, ln, fontsize=6.0, color=SLATE, va="center")
        if col < 3:
            _arrow(ax, (x + 22.9, y + 12.75), (x + 24.4, y + 12.75), lw=1.0)
    _save(fig, assets, "fig_pipeline_overview.png")


# ---------------------------------------------------------------------------
def fig_preprocessing_steps(data, assets: Path) -> None:
    demo = data["preprocess_demo"]
    steps = [
        ("0 · Teks asli (sebelum preprocessing)", demo["original"], "#f1f5f9", "#64748b"),
    ]
    names = {
        "unicode": "1 · NFKD + buang combining mark",
        "lowercase": "2 · Case folding (lowercase)",
        "url": "3 · Hapus URL (regex)",
        "zero_width": "4 · Hapus zero-width / bidi",
        "whitespace": "5 · Rapikan spasi + trim",
    }
    colors = {"unicode": ("#e0f2fe", BLUE), "lowercase": ("#e0f2fe", BLUE),
              "url": ("#ccfbf1", TEAL), "zero_width": ("#ccfbf1", TEAL),
              "whitespace": ("#cffafe", "#0891b2")}
    for st in demo["steps"]:
        fc, ec = colors[st["key"]]
        steps.append((names[st["key"]], st["result"], fc, ec))

    fig, ax = plt.subplots(figsize=(11.8, 5.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(28, 100)
    ax.axis("off")
    for i, (title, text, fc, ec) in enumerate(steps):
        row, col = divmod(i, 3)
        x = 1.5 + col * 33.0
        y = 69 - row * 38
        _card(ax, x, y, 30.5, 27.5, fc=fc, ec=ec, lw=1.2, rad=0.7)
        ax.text(x + 1.6, y + 23.6, title, fontsize=7.6, fontweight="bold", color=NAVY)
        shown = clean_label(text.replace("\u200b", "[ZW]"), 300)
        lines = _wrap(shown, 44, 4)
        for k, ln in enumerate(lines):
            ax.text(x + 1.6, y + 18.2 - k * 3.5, ln, fontsize=6.5, color="#1e293b")
        ax.text(x + 29.0, y + 1.6, f"{len(text)} karakter", ha="right", fontsize=7.3,
                fontweight="bold", color=ec)
        if col < 2:
            _arrow(ax, (x + 30.7, y + 13.75), (x + 32.8, y + 13.75), lw=1.2)
    _save(fig, assets, "fig_preprocessing_steps.png")
