#!/usr/bin/env python3
"""BAB II bagian B: evaluasi, threshold tuning, baseline, aplikasi web, prediksi live."""

from __future__ import annotations

import json

from reportlab.platypus import PageBreak


def _n(v):
    return f"{int(v):,}".replace(",", ".")


def _d(v, dec=2):
    return f"{v:.{dec}f}".replace(".", ",")


def build_bab2b(L, story) -> None:
    data = L.data
    art = data["artifacts"]
    tm = art["test_metrics"]
    cm = art["confusion_matrix"]
    rows_cr = art["classification_report"]
    tt = art["threshold_tuning"]
    base = data.get("baseline_eval") or {}
    preds = data["predictions"]

    # 2.4 -------------------------------------------------------------------
    L.h2(story, "2.4 Evaluasi Model dan Threshold Tuning")
    L.h3(story, "2.4.1 Metrik Evaluasi pada Data Test")
    L.p(
        story,
        "Evaluasi akhir dilakukan pada data test sebanyak 3.421 sampel yang tidak pernah "
        "digunakan selama training maupun pemilihan checkpoint. Metrik yang digunakan adalah "
        "accuracy, precision, recall, dan F1-score untuk kelas Judol, serta F1-macro yang "
        "merupakan rata-rata F1 kedua kelas dengan bobot sama. Untuk kelas positif Judol (1), "
        "metrik didefinisikan sebagai berikut:",
    )
    L.p(
        story,
        "<b>Accuracy</b> = (TP + TN) / (TP + TN + FP + FN) &nbsp;&nbsp;·&nbsp;&nbsp; "
        "<b>Precision</b> = TP / (TP + FP) &nbsp;&nbsp;·&nbsp;&nbsp; "
        "<b>Recall</b> = TP / (TP + FN)",
        style="BodyNoIndent",
        raw=True,
    )
    L.p(
        story,
        "<b>F1-score</b> = 2 × Precision × Recall / (Precision + Recall) &nbsp;&nbsp;·&nbsp;&nbsp; "
        "<b>F1-macro</b> = (F1<sub>Normal</sub> + F1<sub>Judol</sub>) / 2",
        style="BodyNoIndent",
        raw=True,
    )
    L.p(
        story,
        "Ringkasan metrik pada data test ditunjukkan pada Tabel 2.11 dan Gambar 2.13. Model "
        f"memperoleh akurasi {_d(tm['accuracy'] * 100)}%, precision kelas Judol "
        f"{_d(tm['precision_1'] * 100)}%, recall kelas Judol {_d(tm['recall_1'] * 100)}%, "
        f"F1 kelas Judol {_d(tm['f1_1'] * 100)}%, dan F1-macro {_d(tm['f1_macro'] * 100)}%.",
    )
    L.table(
        story,
        "Metrik evaluasi model IndoBERT pada data test",
        ["Metrik", "Nilai", "Interpretasi singkat"],
        [
            ["Test loss", _d(tm["loss"], 4), "Cross-entropy berbobot pada data test"],
            ["Accuracy", _d(tm["accuracy"] * 100) + "%", f"{_n(cm['tp'] + cm['tn'])} dari 3.421 prediksi benar"],
            ["Precision Judol (1)", _d(tm["precision_1"] * 100) + "%", f"{_n(cm['tp'])} TP dari {_n(cm['tp'] + cm['fp'])} prediksi Judol"],
            ["Recall Judol (1)", _d(tm["recall_1"] * 100) + "%", f"{_n(cm['tp'])} TP dari {_n(cm['tp'] + cm['fn'])} aktual Judol"],
            ["F1 Judol (1)", _d(tm["f1_1"] * 100) + "%", "Keseimbangan precision dan recall Judol"],
            ["F1-macro", _d(tm["f1_macro"] * 100) + "%", "Rata-rata F1 Normal dan Judol"],
        ],
        widths=[4.0, 2.4, 9.6],
        align=["LEFT", "RIGHT", "LEFT"],
        font_size=8.2,
    )
    L.figure(story, "fig_test_metrics.png", "Perbandingan precision, recall, dan F1-score per kelas serta rata-rata makro", 15.8)
    L.p(
        story,
        "Confusion matrix pada Gambar 2.14 menunjukkan bahwa dari 3.099 komentar Normal, "
        f"{_n(cm['tn'])} diprediksi Normal dengan benar dan hanya {_n(cm['fp'])} yang keliru "
        f"ditandai Judol. Dari {_n(cm['tp'] + cm['fn'])} komentar Judol, {_n(cm['tp'])} berhasil "
        f"terdeteksi dan {_n(cm['fn'])} lolos (false negative). Total kesalahan klasifikasi hanya "
        f"{_n(cm['fp'] + cm['fn'])} dari 3.421 data test atau sekitar "
        f"{_d((cm['fp'] + cm['fn']) / 3421 * 100)}%.",
    )
    L.figure(story, "fig_confusion_matrix.png", "Confusion matrix model IndoBERT pada data test (n = 3.421)", 11.2)
    cr_rows = []
    for r in rows_cr:
        cr_rows.append([
            r["label"],
            "-" if r["precision"] is None else _d(r["precision"] * 100),
            "-" if r["recall"] is None else _d(r["recall"] * 100),
            _d(r["f1_score"] * 100),
            _n(r["support"]),
        ])
    L.table(
        story,
        "Classification report data test (nilai dalam persen)",
        ["Kelas", "Precision", "Recall", "F1-score", "Support"],
        cr_rows,
        widths=[4.2, 3.0, 3.0, 3.0, 2.8],
        align=["LEFT", "RIGHT", "RIGHT", "RIGHT", "RIGHT"],
        font_size=8.2,
    )
    L.p(
        story,
        f"Kelas Judol memiliki recall {_d(tm['recall_1'] * 100)}% sehingga {_n(cm['fn'])} komentar "
        f"judol masih lolos dari deteksi, sementara precision {_d(tm['precision_1'] * 100)}% berarti "
        f"{_n(cm['fp'])} komentar normal ikut tertandai judol. Dengan mempertimbangkan bahwa kelas "
        "Judol hanya 9,41% dari data, keberhasilan mendeteksi 96,89% kelas minoritas sekaligus "
        "menjaga precision di atas 98% merupakan hasil yang baik.",
    )

    L.h3(story, "2.4.2 Threshold Tuning pada Data Validasi")
    L.p(
        story,
        "Output model berupa probabilitas P(Judol) hasil softmax. Secara default komentar "
        "diklasifikasikan Judol jika P(Judol) ≥ 0,50. Threshold dapat digeser untuk mencari "
        "kompromi antara precision dan recall. Threshold tuning dilakukan pada data validasi "
        "(bukan data test) agar data test tetap bersih untuk evaluasi akhir. Rentang threshold "
        "yang diuji adalah 0,20 hingga 0,80 dengan kenaikan 0,05. Hasilnya, threshold terbaik "
        f"adalah {_d(tt['best_threshold'])} dengan F1 kelas Judol {_d(tt['best_f1'] * 100)}% "
        "pada data validasi.",
    )
    sel = [r for r in tt["rows"] if round(r["threshold"], 2) in (0.2, 0.5, 0.6, 0.7, 0.8)]
    L.table(
        story,
        "Ringkasan threshold tuning pada data validasi (metrik kelas Judol)",
        ["Threshold (τ)", "Precision", "Recall", "F1", "Keterangan"],
        [
            [
                _d(r["threshold"]),
                _d(r["precision_1"] * 100),
                _d(r["recall_1"] * 100),
                _d(r["f1_1"] * 100),
                "Terbaik (validasi)" if abs(r["threshold"] - tt["best_threshold"]) < 1e-9
                else ("Default" if abs(r["threshold"] - 0.5) < 1e-9 else ""),
            ]
            for r in sel
        ],
        widths=[2.6, 2.5, 2.5, 2.5, 5.9],
        align=["CENTER", "RIGHT", "RIGHT", "RIGHT", "LEFT"],
        font_size=8.0,
    )
    L.figure(story, "fig_threshold_tuning.png", "Kurva precision, recall, dan F1 kelas Judol terhadap threshold pada data validasi", 15.6)
    L.p(
        story,
        "Gambar 2.15 memperlihatkan bahwa precision cenderung meningkat seiring naiknya threshold, "
        "sedangkan recall relatif stabil pada rentang 0,20–0,80 karena model umumnya sangat yakin "
        "terhadap prediksinya. Threshold 0,70 menaikkan precision validasi dari 98,42% (τ = 0,50) "
        "menjadi 99,04% tanpa menurunkan recall. Meskipun demikian, evaluasi pada Tabel 2.11 tetap "
        "menggunakan threshold default 0,50 agar konsisten dengan laporan training, dan aplikasi "
        "web menyediakan slider threshold 0,05–0,95 agar pengguna dapat memilih trade-off sendiri.",
    )

    L.h3(story, "2.4.3 Perbandingan dengan Baseline TF-IDF + Logistic Regression")
    if base and "error" not in base:
        L.p(
            story,
            "Sebagai pembanding, model baseline TF-IDF + Logistic Regression dimuat dari "
            "model/model_deteksi_judol.pkl dan dievaluasi ulang pada split test yang identik "
            f"(n = {_n(base['test_size'])}, stratified, random_state = 42). Baseline menggunakan "
            f"TF-IDF dengan {_n(base['vocab_size'])} fitur dan Logistic Regression dengan "
            "class_weight = balanced. Perbandingan kedua model ditunjukkan pada Tabel 2.14 dan "
            "Gambar 2.16.",
        )
        pairs = [
            ("Accuracy", tm["accuracy"], base["accuracy"]),
            ("F1-macro", tm["f1_macro"], base["f1_macro"]),
            ("F1 Judol", tm["f1_1"], base["f1_1"]),
            ("Recall Judol", tm["recall_1"], base["recall_1"]),
            ("Precision Judol", tm["precision_1"], base["precision_1"]),
        ]
        cmp_rows = []
        for name, bv, lv in pairs:
            delta = (bv - lv) * 100
            cmp_rows.append([
                name, _d(bv * 100) + "%", _d(lv * 100) + "%",
                ("+" if delta >= 0 else "") + _d(delta) + " poin",
            ])
        cmp_rows.append(["False negative Judol", _n(cm["fn"]), _n(base["fn"]), f"−{_n(base['fn'] - cm['fn'])} kasus"])
        cmp_rows.append(["False positive Normal", _n(cm["fp"]), _n(base["fp"]), f"−{_n(base['fp'] - cm['fp'])} kasus"])
        L.table(
            story,
            "Perbandingan IndoBERT fine-tuned dan baseline pada data test yang sama",
            ["Metrik", "IndoBERT", "Baseline TF-IDF+LR", "Selisih"],
            cmp_rows,
            widths=[4.6, 3.2, 4.2, 3.2],
            align=["LEFT", "RIGHT", "RIGHT", "RIGHT"],
            font_size=8.0,
        )
        L.figure(story, "fig_baseline_compare.png", "Perbandingan metrik IndoBERT fine-tuned dan baseline TF-IDF + Logistic Regression", 15.8)
        L.p(
            story,
            "Baseline sudah cukup kuat pada data test dengan akurasi 98,60%, tetapi recall kelas "
            "Judol hanya 88,82% (36 judol lolos) karena representasi bag-of-words kurang menangkap "
            "pola obfuskasi dan konteks. IndoBERT meningkatkan recall Judol menjadi 96,89% "
            "(false negative turun dari 36 menjadi 10 kasus) dan precision Judol dari 95,97% "
            "menjadi 98,42%. Peningkatan F1-macro sebesar "
            f"{_d((tm['f1_macro'] - base['f1_macro']) * 100)} poin menunjukkan keunggulan "
            "representasi kontekstual Transformer untuk tugas ini.",
        )
    else:  # pragma: no cover
        L.p(story, "Baseline tidak tersedia untuk dievaluasi ulang pada lingkungan ini.")

    # 2.5 -------------------------------------------------------------------
    L.h2(story, "2.5 Perancangan Aplikasi Web")
    L.h3(story, "2.5.1 Arsitektur Aplikasi dan Tumpukan Teknologi")
    L.p(
        story,
        "Aplikasi dirancang sebagai monolith di dalam folder frontend/: Flask melayani API "
        "sekaligus berkas hasil build statis Next.js. Pada mode pengembangan, Next.js berjalan "
        "di port 3000 dan melakukan proxy /api/* ke Flask di port 5000. Pada mode produksi, "
        "frontend diekspor statis ke folder frontend/out/ dan Flask menyajikan seluruh halaman "
        "serta API dari satu port (default 8000). Model dimuat secara lazy dengan penguncian "
        "thread dan dapat dipanaskan saat startup melalui PRELOAD_MODEL=1.",
    )
    L.table(
        story,
        "Tumpukan teknologi aplikasi",
        ["Lapisan", "Teknologi", "Peran"],
        [
            ["Frontend", "Next.js 16 (App Router), TypeScript, CSS kustom", "Dashboard, eksplorasi dataset, dokumentasi pipeline, evaluasi, prediksi"],
            ["Backend", "Python 3.12, Flask 3", "API JSON, penyajian berkas statis hasil ekspor Next.js"],
            ["Model NLP", "Transformers, PyTorch, IndoBERT fine-tuned", "Inference klasifikasi teks (CPU/GPU)"],
            ["Baseline", "scikit-learn TF-IDF + Logistic Regression (joblib)", "Pembanding prediksi pada setiap request"],
            ["Data", "pandas, dataset/dataset.csv", "Statistik dataset live dan halaman eksplorasi"],
            ["Dev container", "Dockerfile + devcontainer.json + post-create.sh", "Lingkungan pengembangan konsisten (Python + Node)"],
        ],
        widths=[2.4, 6.0, 7.6],
        align=["LEFT", "LEFT", "LEFT"],
        font_size=7.9,
    )
    L.p(
        story,
        "Endpoint API yang disediakan Flask dirangkum pada Tabel 2.16. Semua respons berformat "
        "JSON dan tidak memerlukan autentikasi karena aplikasi ini ditujukan untuk demonstrasi "
        "dan analisis lokal.",
    )
    L.table(
        story,
        "Daftar endpoint API Flask",
        ["Endpoint", "Metode", "Fungsi utama"],
        [
            ["/api/health", "GET", "Status model, tokenizer, baseline, dataset, versi torch, dan device"],
            ["/api/overview", "GET", "Ringkasan statistik dataset, metrik test, dan status artefak"],
            ["/api/dataset", "GET", "Statistik EDA lengkap, funnel cleaning, split, manifest artefak"],
            ["/api/dataset/samples", "GET", "Daftar komentar unik dengan filter label, pencarian, dan paginasi"],
            ["/api/pipeline", "GET", "Dua belas tahap pipeline, konfigurasi, riwayat training, dan threshold"],
            ["/api/preprocess", "POST", "Menjalankan lima langkah preprocessing dan tokenisasi pada teks"],
            ["/api/predict", "POST", "Prediksi IndoBERT + baseline dengan threshold opsional"],
        ],
        widths=[3.8, 1.8, 10.4],
        align=["LEFT", "CENTER", "LEFT"],
        font_size=7.9,
    )

    L.h3(story, "2.5.2 Halaman Antarmuka Pengguna")
    L.p(
        story,
        "Antarmuka terdiri atas lima halaman utama dengan navigasi sidebar yang dapat "
        "diciutkan pada layar kecil. Seluruh teks antarmuka menggunakan bahasa Indonesia. "
        "Ringkasan fungsi setiap halaman ditunjukkan pada Tabel 2.17, diikuti tangkapan layar "
        "pada Gambar 2.17 sampai Gambar 2.21.",
    )
    L.table(
        story,
        "Halaman antarmuka aplikasi web",
        ["Halaman", "Isi utama"],
        [
            ["Dashboard (/)", "Kartu ringkasan dataset, akurasi, F1-macro, arsitektur, metrik utama, dan tautan cepat"],
            ["Dataset (/dataset)", "Distribusi label, funnel cleaning, histogram panjang teks, top token, dan tabel eksplorasi dengan pencarian"],
            ["Pipeline (/pipeline)", "Timeline 12 tahap, konfigurasi training, lab preprocessing interaktif, grafik loss, dan artefak"],
            ["Evaluasi (/evaluasi)", "Metrik test, classification report, confusion matrix, kurva threshold, dan perbandingan baseline"],
            ["Prediksi (/prediksi)", "Input teks, slider threshold, contoh cepat, hasil verdict, probabilitas, token, dan baseline"],
        ],
        widths=[3.2, 12.8],
        align=["LEFT", "LEFT"],
        font_size=7.9,
        keep=False,
    )
    L.figure(story, "ui_dashboard.png", "Halaman Dashboard aplikasi web", 14.6)
    L.figure(story, "ui_dataset.png", "Halaman Dataset dengan eksplorasi data dan tabel pencarian", 14.6)
    L.figure(story, "ui_pipeline.png", "Halaman Pipeline yang menampilkan dua belas tahap dan lab preprocessing", 14.6)
    L.figure(story, "ui_evaluasi.png", "Halaman Evaluasi berisi metrik, confusion matrix, dan perbandingan model", 14.6)
    L.figure(story, "ui_prediksi.png", "Halaman Prediksi menampilkan verdict, probabilitas, token, dan perbandingan baseline", 14.6)

    L.h3(story, "2.5.3 Alur Prediksi Live")
    L.p(
        story,
        "Saat pengguna menekan tombol Prediksi pada halaman /prediksi, browser mengirim POST "
        "berisi teks dan threshold ke /api/predict. Server menjalankan urutan berikut: "
        "(1) normalisasi teks dengan normalize_text(); (2) tokenisasi WordPiece dengan "
        "max_length 128; (3) forward pass IndoBERT dan softmax sehingga diperoleh P(Normal) dan "
        "P(Judol); (4) keputusan label Judol jika P(Judol) ≥ τ; dan (5) prediksi baseline "
        "TF-IDF + Logistic Regression sebagai pembanding. Selain itu, server mengembalikan teks "
        "ternormalisasi, daftar token, jumlah token, status truncation, dan latensi pemrosesan.",
    )
    L.p(
        story,
        "Contoh respons JSON untuk salah satu komentar judol ditunjukkan pada blok berikut "
        "(sebagian field dipangkas agar ringkas).",
    )
    p_judol = next((p for p in preds if p["pred_label"] == 1), preds[0])
    sample_json = {
        "text": p_judol["text"],
        "normalized_text": p_judol["normalized_text"],
        "token_count": p_judol["token_count"],
        "threshold": 0.5,
        "prediction": {
            "label": p_judol["pred_label"],
            "label_name": p_judol["pred_name"],
            "prob_judol": p_judol["prob_judol"],
            "prob_normal": p_judol["prob_normal"],
            "confidence": p_judol["confidence"],
        },
        "baseline": {
            "model": "TF-IDF + Logistic Regression",
            "prob_judol": p_judol["baseline_prob_judol"],
            "label_name": "Judol" if (p_judol["baseline_label"] or 0) == 1 else "Normal",
        },
        "latency_ms": p_judol["latency_ms"],
        "model": {"name": "IndoBERT Fine-tuned (indobert-base-p1)", "device": "cpu", "max_length": 128},
    }
    L.code(story, json.dumps(sample_json, ensure_ascii=False, indent=2))

    L.p(
        story,
        "Tabel 2.18 merangkum hasil prediksi live terhadap delapan contoh komentar dari "
        "artefak notebook. Seluruh contoh berhasil diklasifikasikan sesuai label yang diharapkan. "
        "Lima komentar judol memperoleh P(Judol) di atas 99,98%, sedangkan tiga komentar normal "
        "memperoleh P(Judol) di bawah 0,03%. Terdapat dua kasus ketika baseline berbeda pendapat "
        "dengan IndoBERT, yaitu komentar “ihuy profit nih aku , langsung cuan” (baseline "
        "memperkirakan Judol 69,46%, IndoBERT Normal 0,01%) dan “A L E X I S 1 7 …” (baseline "
        "memperkirakan Normal 38,33%, IndoBERT Judol 99,995%).",
    )
    pr_rows = []
    for p in preds:
        pr_rows.append([
            p["text"],
            _d(p["prob_judol"] * 100, 3) + "%",
            p["pred_name"],
            (_d(p["baseline_prob_judol"] * 100, 2) + "%") if p["baseline_prob_judol"] is not None else "-",
            f"{p['latency_ms']:.0f}",
        ])
    L.table(
        story,
        "Hasil prediksi live delapan contoh komentar (threshold 0,50)",
        ["Teks komentar", "P(Judol)", "Prediksi", "Baseline P(Judol)", "Latensi (ms)"],
        pr_rows,
        widths=[6.3, 2.1, 1.8, 2.6, 1.8],
        align=["LEFT", "RIGHT", "CENTER", "RIGHT", "RIGHT"],
        font_size=7.3,
        keep=False,
    )
    L.figure(story, "fig_prediction_probs.png", "Probabilitas Judol dari model untuk delapan contoh komentar beserta threshold 0,50", 15.8)
    lat = [p["latency_ms"] for p in preds]
    L.p(
        story,
        f"Rata-rata latensi inference pada CPU adalah {_d(sum(lat) / len(lat), 1)} ms dengan "
        f"rentang {_d(min(lat), 1)}–{_d(max(lat), 1)} ms per komentar. Latensi tersebut mencakup "
        "preprocessing, tokenisasi, forward pass IndoBERT, softmax, dan prediksi baseline, "
        "sehingga aplikasi cukup responsif untuk penggunaan interaktif tanpa GPU.",
    )
    story.append(PageBreak())
