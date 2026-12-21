#!/usr/bin/env python3
"""Generate semua grafik laporan dengan matplotlib (PNG 200 dpi)."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

NAVY = "#0f172a"
SLATE = "#475569"
MUTED = "#64748b"
GRID = "#e2e8f0"
BLUE = "#2563eb"
BLUE_L = "#93c5fd"
RED = "#e11d48"
RED_L = "#fda4af"
TEAL = "#0d9488"
AMBER = "#d97706"
PURPLE = "#7c3aed"
GREEN = "#16a34a"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.titlecolor": NAVY,
        "axes.labelsize": 9,
        "axes.labelcolor": SLATE,
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.8,
        "xtick.color": SLATE,
        "ytick.color": SLATE,
        "text.color": "#1e293b",
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.dpi": 200,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
    }
)

_EMOJI_RE = re.compile(
    "[\U0001f000-\U0001faff\u2600-\u27bf\u2b00-\u2bff\ufe0f\u200b-\u200f\u202a-\u202e\u2060\ufeff]"
)


def clean_label(text: str, limit: int = 46) -> str:
    """Bersihkan teks agar aman untuk font DejaVu (tanpa emoji/zero-width)."""
    text = unicodedata.normalize("NFKC", str(text))
    text = _EMOJI_RE.sub("", text).replace("\n", " ")
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > limit:
        text = text[: limit - 1].rstrip() + "…"
    return text


def _fmt(n: int) -> str:
    return f"{int(n):,}".replace(",", ".")


def _pct(n: float, total: float, dec: int = 1) -> str:
    if not total:
        return "0%"
    return f"{100 * n / total:.{dec}f}%".replace(".", ",")


def _save(fig, assets: Path, name: str) -> None:
    assets.mkdir(parents=True, exist_ok=True)
    fig.savefig(assets / name)
    plt.close(fig)


def _card(ax, x, y, w, h, fc="#ffffff", ec="#cbd5e1", lw=1.0, rad=0.035):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={rad}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
    )
    ax.add_patch(box)
    return box


# ---------------------------------------------------------------------------
# Diagram arsitektur
# ---------------------------------------------------------------------------
def fig_architecture(data, assets: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 6.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # Panel offline
    _card(ax, 2, 55, 47, 42, fc="#f8fafc", ec="#cbd5e1", rad=0.02)
    ax.text(5, 93, "A. PIPELINE OFFLINE (TRAINING — SUDAH DIJALANKAN)", fontsize=9.5,
            fontweight="bold", color=NAVY)
    offline = [
        ("dataset.csv", "45.592 komentar mentah", "#e0f2fe", BLUE),
        ("Load & EDA", "cek label, missing, duplikat", "#e0f2fe", BLUE),
        ("Normalisasi ringan", "NFKD, lowercase, URL, zero-width", "#ccfbf1", TEAL),
        ("Dedup + label konflik", "34.204 teks unik siap split", "#ccfbf1", TEAL),
        ("Split stratified", "27.363 / 3.420 / 3.421", "#ede9fe", PURPLE),
        ("Tokenisasi WordPiece", "max_length = 128, batch 16", "#ede9fe", PURPLE),
        ("Fine-tuning IndoBERT", "3 epoch, AdamW, class weight", "#fef3c7", AMBER),
        ("Seleksi checkpoint", "val F1-macro terbaik 0,9870", "#fef3c7", AMBER),
    ]
    for i, (title, desc, fc, ec) in enumerate(offline):
        row, col = divmod(i, 2)
        x = 5 + col * 21.5
        y = 80 - row * 10.6
        _card(ax, x, y, 20, 8.6, fc=fc, ec=ec, lw=1.1, rad=0.4)
        ax.text(x + 10, y + 5.5, title, ha="center", va="center", fontsize=8.2,
                fontweight="bold", color=NAVY)
        ax.text(x + 10, y + 2.4, desc, ha="center", va="center", fontsize=6.6, color=SLATE)
    for i in range(0, 8, 2):
        row = i // 2
        yc = 80 - row * 10.6 + 4.3
        ax.annotate("", xy=(47.2, yc), xytext=(26.2, yc),
                    arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.1))
        if row < 3:
            ax.annotate("", xy=(48.2, yc - 3.5), xytext=(48.2, yc + 0.9),
                        arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.0,
                                        connectionstyle="arc3,rad=-0.45"))
    # panah baris kiri -> kanan bawah
    ax.annotate("", xy=(5.5, 69.4), xytext=(15, 73.2),
                arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.0,
                                connectionstyle="arc3,rad=0.3"))

    # Panel online
    _card(ax, 51, 55, 47, 42, fc="#f8fafc", ec="#cbd5e1", rad=0.02)
    ax.text(54, 93, "B. PIPELINE ONLINE (INFERENCE — APLIKASI WEB)", fontsize=9.5,
            fontweight="bold", color=NAVY)
    online = [
        ("Browser / Next.js UI", "Dashboard, Dataset, Pipeline,\nEvaluasi, Prediksi", "#e0f2fe", BLUE, 6, 79),
        ("Flask Monolith /api/predict", "validasi request + threshold", "#ccfbf1", TEAL, 6, 62),
        ("Preprocessing identik\nsaat training", "NFKD → lowercase → hapus URL\n→ hapus zero-width → trim", "#ede9fe", PURPLE, 39, 70.5),
        ("Model tersimpan", "IndoBERT fine-tuned + TF-IDF\nLogistic Regression (baseline)", "#fef3c7", AMBER, 39, 56.5),
        ("Softmax + threshold", "P(Judol) ≥ τ → Judol\n(default τ = 0,5)", "#ffe4e6", RED, 22, 60.5),
        ("Respons JSON", "label, probabilitas, token,\nlatensi, prediksi baseline", "#dcfce7", GREEN, 22, 79),
    ]
    # layout custom yang rapi
    _card(ax, 54, 79, 19, 8.6, fc="#e0f2fe", ec=BLUE, rad=0.4)
    ax.text(63.5, 84.8, "Browser — Next.js UI", ha="center", fontsize=8.2, fontweight="bold", color=NAVY)
    ax.text(63.5, 81.7, "5 halaman + grafik interaktif", ha="center", fontsize=6.7, color=SLATE)

    _card(ax, 54, 62, 19, 8.6, fc="#ccfbf1", ec=TEAL, rad=0.4)
    ax.text(63.5, 67.8, "Flask /api/predict", ha="center", fontsize=8.2, fontweight="bold", color=NAVY)
    ax.text(63.5, 64.7, "monolith port 8000", ha="center", fontsize=6.7, color=SLATE)

    _card(ax, 78, 62, 17, 25.6, fc="#f1f5f9", ec="#94a3b8", rad=0.35)
    ax.text(86.5, 85.2, "Layanan Model", ha="center", fontsize=8.4, fontweight="bold", color=NAVY)
    ax.text(86.5, 81.9, "model_service.py", ha="center", fontsize=6.6, color=SLATE, style="italic")
    for j, (ttl, sub, c) in enumerate(
        [
            ("Preprocessing", "normalize_text()", "#ede9fe"),
            ("IndoBERT", "softmax → P(Judol)", "#fef3c7"),
            ("Baseline", "TF-IDF + LogReg", "#e0f2fe"),
        ]
    ):
        yy = 73.4 - j * 6.0
        _card(ax, 80, yy, 13.5, 4.8, fc=c, ec="#cbd5e1", rad=0.3)
        ax.text(86.75, yy + 3.1, ttl, ha="center", fontsize=7.4, fontweight="bold", color=NAVY)
        ax.text(86.75, yy + 1.2, sub, ha="center", fontsize=6.2, color=SLATE)

    _card(ax, 54, 79 - 0.1, 0.01, 0.01, fc="none", ec="none")
    _card(ax, 78, 79, 17, 8.6, fc="#ffe4e6", ec=RED, rad=0.4)
    ax.text(86.5, 84.8, "Threshold + Keputusan", ha="center", fontsize=7.8, fontweight="bold", color=NAVY)
    ax.text(86.5, 81.7, "τ = 0,5 (default) / 0,05–0,95", ha="center", fontsize=6.4, color=SLATE)

    _card(ax, 39, 62, 12.5, 8.6, fc="#f8fafc", ec="#94a3b8", rad=0.4)
    ax.text(45.25, 67.8, "Artefak Model", ha="center", fontsize=7.6, fontweight="bold", color=NAVY)
    ax.text(45.25, 64.5, "model_indobert_judol/\nmodel_deteksi_judol.pkl", ha="center", fontsize=5.9, color=SLATE)

    # Panah
    ax.annotate("", xy=(54, 66), xytext=(45.5, 66),
                arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.1))
    ax.annotate("", xy=(78, 66.3), xytext=(73, 66.3),
                arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.1))
    ax.annotate("", xy=(82.5, 79), xytext=(82.5, 70.6),
                arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.1))
    ax.annotate("", xy=(54, 83.3), xytext=(45.5, 83.3),
                arrowprops=dict(arrowstyle="<-", color=MUTED, lw=1.1))
    ax.annotate("", xy=(78, 83.3), xytext=(73, 83.3),
                arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.1))

    # Panah dari offline ke artefak
    ax.annotate("", xy=(45.25, 72), xytext=(49, 76),
                arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.4,
                                linestyle=(0, (3, 2))))
    ax.text(33.5, 51.8, "Disimpan ke disk (sekali saja, tidak ada retraining saat inference)",
            fontsize=7.3, color=AMBER, style="italic")
    ax.text(50, 3.5, "Gambar 2.1  Arsitektur sistem: pipeline offline training (kiri) dan pipeline online inference (kanan)",
            ha="center", fontsize=8.2, color=MUTED)
    _save(fig, assets, "fig_architecture.png")


# ---------------------------------------------------------------------------
# Pipeline 12 steps (overview)
# ---------------------------------------------------------------------------
def fig_pipeline_overview(data, assets: Path) -> None:
    steps = data["artifacts"]["pipeline_steps"]
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    colors = ["#e0f2fe", "#ccfbf1", "#ccfbf1", "#ede9fe", "#ede9fe", "#ede9fe",
              "#fef3c7", "#fef3c7", "#ffe4e6", "#ffe4e6", "#dcfce7", "#dcfce7"]
    edges = [BLUE, TEAL, TEAL, PURPLE, PURPLE, PURPLE, AMBER, AMBER, RED, RED, GREEN, GREEN]
    for i, step in enumerate(steps[:12]):
        row, col = divmod(i, 4)
        x = 2 + col * 24.4
        y = 70 - row * 31
        _card(ax, x, y, 22.6, 23.5, fc=colors[i], ec=edges[i], lw=1.2, rad=0.6)
        ax.add_patch(plt.Circle((x + 3.2, y + 19.3), 1.75, color=edges[i], zorder=3))
        ax.text(x + 3.2, y + 19.3, str(step["id"]), ha="center", va="center",
                fontsize=7.8, fontweight="bold", color="white", zorder=4)
        title = clean_label(step["title"], 34)
        ax.text(x + 6.0, y + 19.3, title, va="center", fontsize=7.8,
                fontweight="bold", color=NAVY)
        summary = clean_label(step["summary"], 120)
        # wrap manual 3 baris
        words, lines, line = summary.split(), [], ""
        for w in words:
            if len(line) + len(w) + 1 > 40:
                lines.append(line)
                line = w
            else:
                line = (line + " " + w).strip()
        if line:
            lines.append(line)
        for k, ln in enumerate(lines[:4]):
            ax.text(x + 1.6, y + 14.8 - k * 3.1, ln, fontsize=6.5, color=SLATE, va="center")
        if col < 3:
            ax.annotate("", xy=(x + 24.4, y + 11.7), xytext=(x + 22.6, y + 11.7),
                        arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.0))
        elif row < 2:
            ax.annotate("", xy=(x + 13.5, y - 6.2), xytext=(x + 13.5, y - 1.0),
                        arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.0,
                                        connectionstyle="arc3,rad=-0.35"))
    _save(fig, assets, "fig_pipeline_overview.png")


# ---------------------------------------------------------------------------
# Dataset charts
# ---------------------------------------------------------------------------
def fig_dataset_labels(data, assets: Path) -> None:
    st = data["dataset_stats"]
    raw = st["raw"]["label_counts"]
    clean = st["cleaning"]["label_counts_after_dedup"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.0), gridspec_kw={"width_ratios": [1.15, 1]})

    cats = ["Data mentah\n(45.592)", "Setelah cleaning\n& deduplikasi\n(34.204)"]
    normal = [raw.get("0", 0), clean.get("0", 0)]
    judol = [raw.get("1", 0), clean.get("1", 0)]
    x = np.arange(2)
    w = 0.34
    b1 = ax1.bar(x - w / 2, normal, w, color=BLUE, label="Normal (0)")
    b2 = ax1.bar(x + w / 2, judol, w, color=RED, label="Judol (1)")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 500, _fmt(h), ha="center",
                     va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x, cats)
    ax1.set_ylabel("Jumlah komentar")
    ax1.set_title("Distribusi jumlah label")
    ax1.set_ylim(0, 40000)
    ax1.legend(loc="upper right")

    # 100% stacked
    labels = ["Mentah", "Bersih"]
    n_pct = [100 * normal[0] / sum(raw.values()), 100 * normal[1] / sum(clean.values())]
    j_pct = [100 - p for p in n_pct]
    y = np.array([0.6, 0.15])
    ax2.barh(y, n_pct, height=0.3, color=BLUE, label="Normal")
    ax2.barh(y, j_pct, left=n_pct, height=0.3, color=RED, label="Judol")
    for i, yy in enumerate(y):
        ax2.text(n_pct[i] / 2, yy, f"Normal {n_pct[i]:.2f}%".replace(".", ","),
                 ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        ax2.text(n_pct[i] + j_pct[i] / 2, yy, f"Judol\n{j_pct[i]:.2f}%".replace(".", ","),
                 ha="center", va="center", color="white", fontsize=6.8, fontweight="bold")
    ax2.set_yticks(y, labels)
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Proporsi (%)")
    ax2.set_title("Rasio kelas (imbalanced)")
    ax2.grid(axis="y", visible=False)
    fig.tight_layout()
    _save(fig, assets, "fig_dataset_labels.png")


def fig_dataset_cleaning(data, assets: Path) -> None:
    art = data["artifacts"]
    raw = art["raw_dataset"]["rows"]
    after_dropna = art["cleaning"]["rows_after_dropna"]
    clean = art["cleaning"]["rows_after_dedup"]
    removed = art["cleaning"]["removed_rows"]
    conflict = art["cleaning"]["conflicting_texts"]
    fig, ax = plt.subplots(figsize=(10.2, 3.6))
    stages = [
        ("Data mentah\ndataset.csv", raw, NAVY),
        ("Setelah dropna\n(text & label)", after_dropna, "#1d4ed8"),
        ("Setelah dedup + hapus\nlabel konflik", clean, TEAL),
    ]
    y = np.arange(len(stages))[::-1]
    bars = ax.barh(y, [s[1] for s in stages], height=0.52,
                   color=[s[2] for s in stages], alpha=0.92)
    for b, (_, val, _) in zip(bars, stages):
        ax.text(val + 500, b.get_y() + b.get_height() / 2, f"{_fmt(val)} teks",
                va="center", fontsize=9, fontweight="bold", color=NAVY)
    ax.set_yticks(y, [s[0] for s in stages])
    ax.set_xlim(0, 54000)
    ax.set_xlabel("Jumlah baris / teks")
    ax.set_title("Tahapan pembersihan data (funnel deduplikasi)")
    ax.annotate(f"−{_fmt(raw - after_dropna)} baris NaN",
                xy=(after_dropna, y[1] + 0.28), xytext=(after_dropna - 9000, y[1] + 0.55),
                fontsize=7.8, color=SLATE,
                arrowprops=dict(arrowstyle="->", color=SLATE, lw=0.9))
    ax.annotate(f"−{_fmt(removed)} baris duplikat & {conflict} label konflik "
                f"({art['cleaning']['duplicate_ratio'] * 100:.2f}% dari data bersih)".replace(".", ","),
                xy=(clean + 200, y[2]), xytext=(clean + 2600, -0.38),
                fontsize=7.6, color=TEAL, va="center",
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.9))
    ax.set_ylim(-0.6, 2.75)
    fig.tight_layout()
    _save(fig, assets, "fig_dataset_cleaning.png")


def _bucket_pct(rows, key):
    total = sum(r[key] for r in rows) or 1
    return [100 * r[key] / total for r in rows]


def fig_dataset_length(data, assets: Path) -> None:
    eda = data["dataset_stats"]["eda"]
    cb = eda["char_length_by_class"]
    wb = eda["word_length_histogram"]
    char_labels = [r["bucket"] for r in cb["normal"]]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0))
    ax = axes[0]
    x = np.arange(len(char_labels))
    w = 0.38
    n_pct = _bucket_pct(cb["normal"], "count")
    j_pct = _bucket_pct(cb["judol"], "count")
    normal_n = data["dataset_stats"]["cleaning"]["label_counts_after_dedup"]["0"]
    judol_n = data["dataset_stats"]["cleaning"]["label_counts_after_dedup"]["1"]
    b1 = ax.bar(x - w / 2, n_pct, w, color=BLUE, label=f"Normal (n={_fmt(normal_n)})")
    b2 = ax.bar(x + w / 2, j_pct, w, color=RED, label=f"Judol (n={_fmt(judol_n)})")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            if h >= 0.4:
                ax.text(b.get_x() + b.get_width() / 2, h + 0.8, f"{h:.1f}".replace(".", ","),
                        ha="center", fontsize=6.6, color=SLATE)
    ax.set_xticks(x, char_labels)
    ax.set_xlabel("Jumlah karakter (setelah normalisasi)")
    ax.set_ylabel("Persentase dalam kelas (%)")
    ax.set_title("Sebaran panjang karakter per kelas")
    ax.legend()
    ax.text(0.98, 0.95,
            f"Rata-rata: Normal {eda['avg_char_length']['normal']:.0f} | Judol {eda['avg_char_length']['judol']:.0f} karakter".replace(".", ","),
            transform=ax.transAxes, ha="right", va="top", fontsize=7.3, color=SLATE)

    ax = axes[1]
    wl = [r["bucket"] for r in wb]
    wp = [100 * r["count"] / max(sum(r["count"] for r in wb), 1) for r in wb]
    x2 = np.arange(len(wl))
    bars = ax.bar(x2, wp, 0.55, color=[PURPLE, "#6d28d9", "#8b5cf6", "#a78bfa", "#c4b5fd"])
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.8, f"{h:.1f}%".replace(".", ","),
                ha="center", fontsize=7.4, color=SLATE)
    ax.set_xticks(x2, wl)
    ax.set_xlabel("Jumlah kata")
    ax.set_ylabel("Persentase data unik (%)")
    ax.set_title("Sebaran panjang kata (34.204 data unik)")
    ax.text(0.98, 0.95,
            f"Rata-rata: {eda['avg_word_length']['all']:.1f} kata | median {eda['median_word_length']} kata".replace(".", ","),
            transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=SLATE)
    fig.tight_layout()
    _save(fig, assets, "fig_dataset_length.png")


def fig_dataset_tokens(data, assets: Path) -> None:
    eda = data["dataset_stats"]["eda"]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0))
    for ax, rows, color, title in (
        (axes[0], eda["top_tokens_normal"][:10], BLUE, "Top 10 token — komentar Normal"),
        (axes[1], eda["top_tokens_judol"][:10], RED, "Top 10 token — komentar Judol"),
    ):
        rows = list(reversed(rows))
        y = np.arange(len(rows))
        bars = ax.barh(y, [r["count"] for r in rows], color=color, alpha=0.9, height=0.62)
        for b, r in zip(bars, rows):
            ax.text(r["count"] + max(x["count"] for x in rows) * 0.012,
                    b.get_y() + b.get_height() / 2, _fmt(r["count"]),
                    va="center", fontsize=7.6, color=SLATE)
        ax.set_yticks(y, [clean_label(r["token"], 18) for r in rows], fontsize=8.5)
        ax.set_xlim(0, max(r["count"] for r in rows) * 1.16)
        ax.set_xlabel("Frekuensi kemunculan")
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    _save(fig, assets, "fig_dataset_tokens.png")


# ---------------------------------------------------------------------------
# Preprocessing charts
# ---------------------------------------------------------------------------
def fig_preprocessing_steps(data, assets: Path) -> None:
    demo = data["preprocess_demo"]
    stages = [
        ("0 · Teks asli", demo["original"], len(demo["original"]), "#f1f5f9", "#64748b"),
    ]
    names = {
        "unicode": "1 · NFKD + buang combining mark",
        "lowercase": "2 · Case folding (lowercase)",
        "url": "3 · Hapus URL",
        "zero_width": "4 · Hapus zero-width / bidi",
        "whitespace": "5 · Rapikan spasi (trim)",
    }
    colors = {"unicode": ("#e0f2fe", BLUE), "lowercase": ("#e0f2fe", BLUE),
              "url": ("#ccfbf1", TEAL), "zero_width": ("#ccfbf1", TEAL),
              "whitespace": ("#cffafe", "#0891b2")}
    for st in demo["steps"]:
        fc, ec = colors[st["key"]]
        stages.append((names[st["key"]], st["result"], len(st["result"]), fc, ec))

    fig, ax = plt.subplots(figsize=(11.5, 5.9))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    positions = []
    for i, (title, text, nchar, fc, ec) in enumerate(stages):
        row, col = divmod(i, 3)
        x = 1.5 + col * 33.0
        y = 73 - row * 37
        _card(ax, x, y, 30.5, 25.5, fc=fc, ec=ec, lw=1.2, rad=0.7)
        ax.text(x + 1.6, y + 22.0, title, fontsize=7.9, fontweight="bold", color=NAVY)
        snippet = clean_label(text, 170)
        words, lines, line = snippet.split(), [], ""
        for w in words:
            if len(line) + len(w) + 1 > 44:
                lines.append(line)
                line = w
            else:
                line = (line + " " + w).strip()
        if line:
            lines.append(line)
        for k, ln in enumerate(lines[:4]):
            ax.text(x + 1.6, y + 17.0 - k * 3.4, ln, fontsize=6.7, color="#1e293b",
                    family="DejaVu Sans")
        ax.text(x + 29.0, y + 1.6, f"{nchar} karakter", ha="right", fontsize=7.3,
                fontweight="bold", color=ec)
        positions.append((x, y))
        if col < 2:
            ax.annotate("", xy=(x + 33.0, y + 12.7), xytext=(x + 30.5, y + 12.7),
                        arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.3))
    # konektor baris 1 -> baris 2
    ax.annotate("", xy=(1.2, 48.5), xytext=(97.5, 60.5),
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.3,
                                connectionstyle="arc3,rad=0.25"))
    ax.text(50, 47.0,
            "Setiap langkah hanya mengubah teks (disimpan sebagai text_norm); label tidak diubah. "
            "Contoh di atas adalah teks sintetis untuk demonstrasi.",
            ha="center", fontsize=7.2, color=SLATE, style="italic")
    _save(fig, assets, "fig_preprocessing_steps.png")


def fig_preprocessing_length(data, assets: Path) -> None:
    demo = data["preprocess_demo"]
    labels = ["Asli", "NFKD", "Lower", "Hapus URL", "Hapus ZW", "Rapikan spasi"]
    lengths = [demo["original_length"]] + [len(s["result"]) for s in demo["steps"]]
    colors = ["#64748b", BLUE, BLUE, TEAL, TEAL, "#0891b2"]
    fig, ax = plt.subplots(figsize=(9.6, 3.7))
    bars = ax.bar(labels, lengths, color=colors, width=0.58, alpha=0.92)
    prev = None
    for b, val in zip(bars, lengths):
        txt = f"{val}"
        if prev is not None and prev != val:
            txt += f"\n({val - prev:+d})"
        ax.text(b.get_x() + b.get_width() / 2, val + 1.5, txt, ha="center",
                va="bottom", fontsize=8.2, fontweight="bold", color=NAVY)
        prev = val
    ax.set_ylabel("Jumlah karakter")
    ax.set_title("Pengaruh tiap tahap preprocessing terhadap panjang teks (contoh judol)")
    ax.set_ylim(0, max(lengths) * 1.22)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    _save(fig, assets, "fig_preprocessing_length.png")


# ---------------------------------------------------------------------------
# Split & class weight
# ---------------------------------------------------------------------------
def fig_split(data, assets: Path) -> None:
    split = data["artifacts"]["split"]
    rows = [
        ("Train (80%)", split["train"]),
        ("Validasi (10%)", split["val"]),
        ("Test (10%)", split["test"]),
    ]
    fig, ax = plt.subplots(figsize=(10.2, 3.1))
    y = np.arange(len(rows))[::-1]
    for i, (name, d) in enumerate(rows):
        total = d["total"]
        n_pct = 100 * d["normal"] / total
        j_pct = 100 * d["judol"] / total
        ax.barh(y[i], n_pct, height=0.5, color=BLUE)
        ax.barh(y[i], j_pct, left=n_pct, height=0.5, color=RED)
        ax.text(n_pct / 2, y[i], f"Normal {_fmt(d['normal'])} ({n_pct:.2f}%)".replace(".", ","),
                ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        ax.text(n_pct + j_pct / 2, y[i],
                f"Judol {_fmt(d['judol'])} ({j_pct:.2f}%)".replace(".", ","),
                ha="center", va="center", color="white", fontsize=7.2, fontweight="bold")
    ax.set_yticks(y, [f"{r[0]}\nn = {_fmt(r[1]['total'])}" for r in rows])
    ax.set_xlim(0, 101)
    ax.set_xlabel("Proporsi kelas dalam split (%)")
    ax.set_title(f"Split stratified ({split['strategy']}, random_state={split['random_state']}) — "
                 f"kebocoran data terdeteksi: {split['leakage_found']}")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    _save(fig, assets, "fig_split.png")


def fig_class_weights(data, assets: Path) -> None:
    cw = data["artifacts"]["class_weights"]
    w0, w1 = cw["0"], cw["1"]
    fig, ax = plt.subplots(figsize=(7.6, 3.1))
    bars = ax.bar(["Normal (0)", "Judol (1)"], [w0, w1], color=[BLUE, RED], width=0.45)
    for b, val in zip(bars, [w0, w1]):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.12, f"{val:.4f}".replace(".", ","),
                ha="center", fontsize=9.5, fontweight="bold", color=NAVY)
    ax.set_ylabel("Bobot kelas (class weight)")
    ax.set_title("Bobot kelas dari compute_class_weight(balanced)")
    ax.text(0.5, 0.915, "w_c = N / (K × n_c)   →   kelas Judol (minoritas) mendapat bobot ±9,6× lebih besar",
            transform=ax.transAxes, ha="center", fontsize=7.6, color=SLATE)
    ax.set_ylim(0, max(w0, w1) * 1.32)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    _save(fig, assets, "fig_class_weights.png")


# ---------------------------------------------------------------------------
# Token length
# ---------------------------------------------------------------------------
def fig_token_length(data, assets: Path) -> None:
    ts = data["token_stats"]
    hist = ts["histogram"]
    labels = [r["bucket"] for r in hist]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.9), gridspec_kw={"width_ratios": [1.25, 1]})
    x = np.arange(len(labels))
    w = 0.38
    n_tot = ts["sample_normal"]
    j_tot = ts["sample_judol"]
    n_pct = [100 * r["normal"] / n_tot for r in hist]
    j_pct = [100 * r["judol"] / j_tot for r in hist]
    b1 = ax1.bar(x - w / 2, n_pct, w, color=BLUE, label=f"Normal (n={_fmt(n_tot)})")
    b2 = ax1.bar(x + w / 2, j_pct, w, color=RED, label=f"Judol (n={_fmt(j_tot)})")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            if h >= 1.0:
                ax1.text(b.get_x() + b.get_width() / 2, h + 0.8, f"{h:.1f}".replace(".", ","),
                         ha="center", fontsize=6.4, color=SLATE)
    ax1.set_xticks(x, labels)
    ax1.set_xlabel("Jumlah token WordPiece (termasuk [CLS], [SEP])")
    ax1.set_ylabel("Persentase dalam kelas (%)")
    ax1.set_title("Distribusi panjang token (sampel 3.000 teks)")
    ax1.legend()

    # CDF
    n_cum = np.cumsum([r["normal"] for r in hist]) / max(n_tot, 1) * 100
    j_cum = np.cumsum([r["judol"] for r in hist]) / max(j_tot, 1) * 100
    ax2.plot(range(len(labels)), n_cum, marker="o", color=BLUE, lw=1.8, label="Normal")
    ax2.plot(range(len(labels)), j_cum, marker="s", color=RED, lw=1.8, label="Judol")
    ax2.axhline(100, color=GRID, lw=0.8)
    ax2.set_xticks(range(len(labels)), labels, fontsize=7.6)
    ax2.set_xlabel("Batas atas bucket token")
    ax2.set_ylabel("Kumulatif (%)")
    ax2.set_title("CDF & efek truncation max_length = 128")
    ax2.set_ylim(0, 142)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.legend(loc="lower right")
    ax2.text(
        0.98, 0.96,
        f"Terpotong (>128): {ts['overall']['truncated_128']} dari {_fmt(ts['sample_size'])} teks "
        f"({ts['overall']['truncated_rate'] * 100:.2f}%)".replace(".", ","),
        transform=ax2.transAxes, ha="right", va="top", fontsize=7.0, color=AMBER, fontweight="bold")
    ax2.text(
        0.98, 0.885,
        f"p95 = {ts['overall']['p95']:.0f} token; maks = {ts['overall']['max']}".replace(".", ","),
        transform=ax2.transAxes, ha="right", va="top", fontsize=7.0, color=SLATE)
    fig.tight_layout()
    _save(fig, assets, "fig_token_length.png")


# ---------------------------------------------------------------------------
# Training & evaluation
# ---------------------------------------------------------------------------
def fig_training_curves(data, assets: Path) -> None:
    hist = data["artifacts"]["history"]
    ep = [h["epoch"] for h in hist]
    best = data["artifacts"]["training_summary"]["best_epoch"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.9))
    ax1.plot(ep, [h["train_loss"] for h in hist], marker="o", lw=2, color=BLUE, label="Train loss")
    ax1.plot(ep, [h["val_loss"] for h in hist], marker="s", lw=2, color=RED, label="Validation loss")
    for h in hist:
        ax1.annotate(f"{h['train_loss']:.4f}".replace(".", ","), (h["epoch"], h["train_loss"]),
                     textcoords="offset points", xytext=(-8, -16), fontsize=7, color=BLUE)
        ax1.annotate(f"{h['val_loss']:.4f}".replace(".", ","), (h["epoch"], h["val_loss"]),
                     textcoords="offset points", xytext=(-2, 11), fontsize=7, color=RED)
    ax1.set_xticks(ep)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-entropy loss (weighted)")
    ax1.set_title("Kurva loss training vs validasi")
    ax1.legend()
    ax1.set_ylim(0, max(h["train_loss"] for h in hist) * 1.22)

    ax2.plot(ep, [h["val_f1_macro"] for h in hist], marker="o", lw=2, color=TEAL, label="Val F1-macro")
    ax2.plot(ep, [h["val_f1_1"] for h in hist], marker="s", lw=2, color=PURPLE, label="Val F1 Judol (1)")
    ax2.plot(ep, [h["val_recall_1"] for h in hist], marker="^", lw=1.8, ls="--", color=RED, label="Val recall Judol")
    ax2.plot(ep, [h["val_precision_1"] for h in hist], marker="v", lw=1.8, ls="--", color=AMBER, label="Val precision Judol")
    for h in hist:
        ax2.annotate(f"{h['val_f1_macro']:.4f}".replace(".", ","),
                     (h["epoch"], h["val_f1_macro"]), textcoords="offset points",
                     xytext=(-6, 8), fontsize=7, color=TEAL)
    ax2.axvline(best, color=GREEN, lw=1.0, ls=":")
    ax2.text(best - 0.06, 0.935, f"checkpoint terbaik\n(epoch {best})", ha="right",
             fontsize=7.2, color=GREEN)
    ax2.set_xticks(ep)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Skor")
    ax2.set_title("Metrik validasi per epoch")
    ax2.set_ylim(0.91, 1.005)
    ax2.legend(loc="lower right", ncol=2, fontsize=7.2)
    fig.tight_layout()
    _save(fig, assets, "fig_training_curves.png")


def fig_confusion_matrix(data, assets: Path) -> None:
    cm = data["artifacts"]["confusion_matrix"]
    mat = np.array(cm["matrix"], dtype=float)
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    norm = mat / mat.sum(axis=1, keepdims=True) * 100
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=110)
    for i in range(2):
        for j in range(2):
            val = int(mat[i, j])
            pct = norm[i, j]
            ax.text(j, i, f"{_fmt(val)}\n({pct:.2f}%)".replace(".", ","),
                    ha="center", va="center", fontsize=12, fontweight="bold",
                    color="white" if pct > 60 else NAVY)
    ax.set_xticks([0, 1], ["Prediksi Normal (0)", "Prediksi Judol (1)"])
    ax.set_yticks([0, 1], ["Aktual Normal (0)", "Aktual Judol (1)"])
    ax.set_title("Confusion matrix data test (n = 3.421)")
    ax.grid(False)
    ax.text(0.5, -0.16, f"TN={cm['tn']}  FP={cm['fp']}  FN={cm['fn']}  TP={cm['tp']}  |  "
                        f"Akurasi = {data['artifacts']['test_metrics']['accuracy'] * 100:.2f}%".replace(".", ","),
            transform=ax.transAxes, ha="center", fontsize=8.6, color=SLATE)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="% dari kelas aktual")
    fig.tight_layout()
    _save(fig, assets, "fig_confusion_matrix.png")


def fig_test_metrics(data, assets: Path) -> None:
    rows = {r["label"]: r for r in data["artifacts"]["classification_report"]}
    groups = [
        ("Normal (0)", rows["Normal (0)"]),
        ("Judol (1)", rows["Judol (1)"]),
        ("Macro avg", rows["macro avg"]),
    ]
    fig, ax = plt.subplots(figsize=(9.8, 3.9))
    x = np.arange(3)
    w = 0.25
    series = [
        ("Precision", "precision", BLUE),
        ("Recall", "recall", TEAL),
        ("F1-score", "f1_score", PURPLE),
    ]
    for k, (name, key, color) in enumerate(series):
        vals = [g[1][key] for g in groups]
        bars = ax.bar(x + (k - 1) * w, vals, w, color=color, label=name)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.003, f"{v:.4f}".replace(".", ","),
                    ha="center", va="bottom", fontsize=7.2, color=SLATE, rotation=90)
    ax.set_xticks(x, [g[0] for g in groups])
    ax.set_ylim(0.90, 1.012)
    ax.set_ylabel("Skor")
    ax.set_title("Metrik evaluasi data test per kelas dan rata-rata makro")
    acc = data["artifacts"]["test_metrics"]["accuracy"]
    f1m = data["artifacts"]["test_metrics"]["f1_macro"]
    ax.text(0.99, 0.04,
            f"Akurasi = {acc * 100:.2f}%   |   F1-macro = {f1m * 100:.2f}%".replace(".", ","),
            transform=ax.transAxes, ha="right", fontsize=8.4, color=NAVY, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35", fc="#f1f5f9", ec="#cbd5e1"))
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.12))
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    _save(fig, assets, "fig_test_metrics.png")


def fig_threshold_tuning(data, assets: Path) -> None:
    tt = data["artifacts"]["threshold_tuning"]
    rows = tt["rows"]
    th = [r["threshold"] for r in rows]
    fig, ax = plt.subplots(figsize=(10.2, 3.9))
    ax.plot(th, [r["precision_1"] for r in rows], marker="o", lw=1.9, color=BLUE, label="Precision Judol")
    ax.plot(th, [r["recall_1"] for r in rows], marker="s", lw=1.9, color=RED, label="Recall Judol")
    ax.plot(th, [r["f1_1"] for r in rows], marker="D", lw=2.2, color=TEAL, label="F1 Judol")
    best = tt["best_threshold"]
    ax.axvline(best, color=GREEN, ls="--", lw=1.2)
    ax.axvline(0.5, color="#94a3b8", ls=":", lw=1.1)
    ax.text(best + 0.008, 0.958, f"τ terbaik = {best:.2f}\nF1 = {tt['best_f1']:.4f}".replace(".", ","),
            color=GREEN, fontsize=8, fontweight="bold")
    ax.text(0.505, 0.948, "τ default = 0,50", color=SLATE, fontsize=7.4)
    ax.set_xlabel("Threshold probabilitas Judol (τ)")
    ax.set_ylabel("Skor pada data validasi")
    ax.set_title("Threshold tuning pada data validasi (f1 kelas Judol)")
    ax.set_ylim(0.94, 1.002)
    ax.legend(loc="lower center", ncol=3)
    fig.tight_layout()
    _save(fig, assets, "fig_threshold_tuning.png")


def fig_prediction_probs(data, assets: Path) -> None:
    preds = data["predictions"]
    fig, ax = plt.subplots(figsize=(10.6, 4.4))
    y = np.arange(len(preds))[::-1]
    probs = [p["prob_judol"] for p in preds]
    colors = [RED if p["pred_label"] == 1 else BLUE for p in preds]
    bars = ax.barh(y, probs, color=colors, height=0.58, alpha=0.9)
    for b, p in zip(bars, preds):
        val = p["prob_judol"]
        txt = f"{val * 100:.2f}%  ({p['pred_name']})".replace(".", ",")
        if val > 0.72:
            ax.text(val - 0.012, b.get_y() + b.get_height() / 2, txt, ha="right", va="center",
                    fontsize=7.9, color="white", fontweight="bold")
        else:
            ax.text(val + 0.012, b.get_y() + b.get_height() / 2, txt, ha="left", va="center",
                    fontsize=7.9, color=NAVY, fontweight="bold")
    ax.axvline(0.5, color=NAVY, ls="--", lw=1.1)
    ax.text(0.505, 7.25, "threshold 0,50", fontsize=7.2, color=NAVY)
    ax.set_yticks(y, [clean_label(p["text"], 52) for p in preds], fontsize=8.1)
    ax.set_xlim(0, 1.12)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Probabilitas Judol menurut model IndoBERT")
    ax.set_title("Hasil prediksi live 8 contoh komentar (threshold 0,50)")
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=RED, label="Diprediksi Judol"), Patch(color=BLUE, label="Diprediksi Normal")],
              loc="lower right")
    fig.tight_layout()
    _save(fig, assets, "fig_prediction_probs.png")


def fig_baseline_compare(data, assets: Path) -> None:
    b = data.get("baseline_eval") or {}
    if not b or "error" in b:
        return
    tm = data["artifacts"]["test_metrics"]
    metrics = [
        ("Accuracy", tm["accuracy"], b["accuracy"]),
        ("F1-macro", tm["f1_macro"], b["f1_macro"]),
        ("F1 Judol", tm["f1_1"], b["f1_1"]),
        ("Recall Judol", tm["recall_1"], b["recall_1"]),
        ("Precision Judol", tm["precision_1"], b["precision_1"]),
    ]
    fig, ax = plt.subplots(figsize=(10.2, 3.8))
    x = np.arange(len(metrics))
    w = 0.36
    v1 = [m[1] * 100 for m in metrics]
    v2 = [m[2] * 100 for m in metrics]
    b1 = ax.bar(x - w / 2, v1, w, color=TEAL, label="IndoBERT fine-tuned")
    b2 = ax.bar(x + w / 2, v2, w, color="#94a3b8", label="Baseline TF-IDF + LogReg")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.25, f"{h:.2f}".replace(".", ","),
                    ha="center", fontsize=7.4, color=SLATE)
    ax.set_xticks(x, [m[0] for m in metrics])
    ax.set_ylim(80, 102.5)
    ax.set_ylabel("Skor pada data test (%)")
    ax.set_title("Perbandingan IndoBERT fine-tuned vs baseline pada data test (n = 3.421)")
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.14))
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    _save(fig, assets, "fig_baseline_compare.png")


def generate_all(data: dict, assets: Path) -> list[str]:
    assets = Path(assets)
    from report_diagrams import (
        fig_architecture as diagram_architecture,
        fig_pipeline_overview as diagram_pipeline,
        fig_preprocessing_steps as diagram_preprocessing,
    )

    figs = [
        diagram_architecture,
        diagram_pipeline,
        fig_dataset_labels,
        fig_dataset_cleaning,
        fig_dataset_length,
        fig_dataset_tokens,
        diagram_preprocessing,
        fig_preprocessing_length,
        fig_split,
        fig_class_weights,
        fig_token_length,
        fig_training_curves,
        fig_confusion_matrix,
        fig_test_metrics,
        fig_threshold_tuning,
        fig_prediction_probs,
        fig_baseline_compare,
    ]
    for fn in figs:
        fn(data, assets)
    names = [
        "fig_architecture.png",
        "fig_pipeline_overview.png",
        "fig_dataset_labels.png",
        "fig_dataset_cleaning.png",
        "fig_dataset_length.png",
        "fig_dataset_tokens.png",
        "fig_preprocessing_steps.png",
        "fig_preprocessing_length.png",
        "fig_split.png",
        "fig_class_weights.png",
        "fig_token_length.png",
        "fig_training_curves.png",
        "fig_confusion_matrix.png",
        "fig_test_metrics.png",
        "fig_threshold_tuning.png",
        "fig_prediction_probs.png",
        "fig_baseline_compare.png",
    ]
    return names


if __name__ == "__main__":
    import json

    here = Path(__file__).resolve().parent
    data = json.loads((here / "report_data.json").read_text(encoding="utf-8"))
    names = generate_all(data, here / "assets")
    print("Charts generated:", ", ".join(names))
