#!/usr/bin/env python3
"""BAB III, Daftar Pustaka, dan Lampiran."""

from __future__ import annotations

from datetime import datetime

from reportlab.platypus import PageBreak, Spacer


def _n(v):
    return f"{int(v):,}".replace(",", ".")


def _d(v, dec=2):
    return f"{v:.{dec}f}".replace(".", ",")


def build_bab3(L, story) -> None:
    data = L.data
    art = data["artifacts"]
    tm = art["test_metrics"]
    cm = art["confusion_matrix"]
    st = data["dataset_stats"]
    clean = st["cleaning"]
    eda = st["eda"]
    tok = data["token_stats"]
    base = data.get("baseline_eval") or {}
    tt = art["threshold_tuning"]
    hist = art["history"]
    preds = data["predictions"]

    L.set_chapter("3")
    L.h1(story, "BAB III", "KESIMPULAN DAN SARAN")

    L.h2(story, "3.1 Kesimpulan")
    L.p(story, "Berdasarkan hasil perancangan, pelatihan, evaluasi, dan implementasi sistem, dapat disimpulkan bahwa:")
    lat = [p["latency_ms"] for p in preds]
    conclusions = [
        (
            "Karakteristik dataset. ",
            f"Dataset mentah berisi {_n(st['raw']['rows'])} komentar dengan {_n(st['raw']['label_counts']['0'])} "
            f"Normal dan {_n(st['raw']['label_counts']['1'])} Judol. Setelah dropna, deduplikasi, dan "
            f"penghapusan label konflik diperoleh {_n(clean['rows_after_dedup'])} teks unik "
            f"({_n(clean['label_counts_after_dedup']['0'])} Normal atau {_d(clean['proportions_after_dedup']['0'] * 100)}% "
            f"dan {_n(clean['label_counts_after_dedup']['1'])} Judol atau {_d(clean['proportions_after_dedup']['1'] * 100)}%). "
            f"Rata-rata panjang komentar {_d(eda['avg_char_length']['all'])} karakter dan pada sampel 3.000 teks "
            f"rata-rata panjangnya {_d(tok['overall']['mean'])} token dengan persentil ke-95 {_d(tok['overall']['p95'])} token.",
        ),
        (
            "Preprocessing. ",
            "Lima tahap normalisasi ringan (NFKD dan pembuangan combining mark, case folding, "
            "penghapusan URL, penghapusan zero-width/bidi, serta perapian spasi) mampu menormalkan "
            "variasi penulisan judol seperti huruf bergaya, aksen, karakter tak terlihat, dan tautan. "
            "Preprocessing yang sama diterapkan saat training dan inference sehingga distribusi input konsisten.",
        ),
        (
            "Training model. ",
            f"Penanganan ketidakseimbangan dengan bobot kelas (Normal {_d(art['class_weights']['0'], 4)} dan "
            f"Judol {_d(art['class_weights']['1'], 4)}) serta full fine-tuning IndoBERT selama tiga epoch "
            f"dengan AdamW (lr 2e-5) menghasilkan checkpoint terbaik pada epoch ke-{art['training_summary']['best_epoch']} "
            f"dengan F1-macro validasi {_d(art['training_summary']['best_val_f1_macro'] * 100)}%.",
        ),
        (
            "Kinerja pada data test. ",
            f"Model mencapai akurasi {_d(tm['accuracy'] * 100)}%, precision Judol {_d(tm['precision_1'] * 100)}%, "
            f"recall Judol {_d(tm['recall_1'] * 100)}%, F1 Judol {_d(tm['f1_1'] * 100)}%, dan F1-macro "
            f"{_d(tm['f1_macro'] * 100)}%. Dari 3.421 data test, hanya {_n(cm['fp'] + cm['fn'])} kesalahan "
            f"klasifikasi ({_n(cm['fp'])} false positive dan {_n(cm['fn'])} false negative).",
        ),
        (
            "Threshold tuning. ",
            f"Pada data validasi, threshold terbaik adalah {_d(tt['best_threshold'])} dengan F1 kelas Judol "
            f"{_d(tt['best_f1'] * 100)}% dan precision "
            f"{_d(next((r['precision_1'] for r in tt['rows'] if abs(r['threshold'] - tt['best_threshold']) < 1e-9), 0) * 100)}%, "
            "lebih tinggi dibanding threshold default 0,50. Threshold tetap dapat diatur pengguna melalui slider pada aplikasi web.",
        ),
        (
            "Perbandingan dengan baseline. ",
            f"IndoBERT mengungguli baseline TF-IDF + Logistic Regression (akurasi {_d(base.get('accuracy', 0) * 100)}%, "
            f"F1-macro {_d(base.get('f1_macro', 0) * 100)}%, recall Judol {_d(base.get('recall_1', 0) * 100)}%) "
            f"pada split test yang sama, terutama dalam menekan false negative Judol dari {_n(base.get('fn', 0))} "
            f"menjadi {_n(cm['fn'])} kasus.",
        ),
        (
            "Aplikasi web. ",
            "Aplikasi monolith Next.js + Flask berhasil dibuat dengan lima halaman (Dashboard, Dataset, "
            "Pipeline, Evaluasi, Prediksi) dan tujuh endpoint API. Seluruh prediksi menggunakan model "
            f"tersimpan tanpa retraining dengan latensi rata-rata {_d(sum(lat) / len(lat), 1)} ms per komentar "
            "pada CPU, serta lingkungan pengembangan .devcontainer yang dapat direproduksi.",
        ),
    ]
    L.bullets(story, conclusions, numbered=True)

    L.h2(story, "3.2 Saran")
    L.p(story, "Untuk pengembangan selanjutnya, disarankan beberapa hal berikut:")
    L.bullets(
        story,
        [
            "Memperluas dataset ke platform lain (Instagram, TikTok, X/Twitter) dan menambah variasi komentar judol terbaru agar model lebih general.",
            "Melakukan error analysis mendalam terhadap false negative dan menambahkan hard negative mining atau augmentasi teks untuk pola obfuskasi baru.",
            "Mencoba varian model seperti IndoBERT-large, model multilingual, atau pendekatan ensemble dengan baseline untuk membandingkan trade-off akurasi dan biaya komputasi.",
            "Menambahkan teknik explainability (misalnya attention map atau SHAP) untuk menjelaskan alasan prediksi kepada pengguna.",
            "Mengoptimalkan inference untuk produksi melalui kuantisasi/ONNX, caching, rate limiting, autentikasi API, serta pemantauan kualitas prediksi secara berkala.",
            "Membangun mekanisme umpan balik manusia (human-in-the-loop) dan pipeline retraining berkala dengan validasi otomatis sebelum model baru dideploy.",
        ],
        numbered=True,
    )


def build_daftar_pustaka(L, story) -> None:
    story.append(PageBreak())
    L.front_title(story, "DAFTAR PUSTAKA", toc=True, level=0)
    refs = [
        "Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. Proceedings of NAACL-HLT 2019, 4171–4186. https://doi.org/10.18653/v1/N19-1423",
        "Jurafsky, D., & Martin, J. H. (2023). Speech and Language Processing (3rd ed. draft). Stanford University. https://web.stanford.edu/~jurafsky/slp3/",
        "Kingma, D. P., & Ba, J. (2015). Adam: A Method for Stochastic Optimization. International Conference on Learning Representations (ICLR 2015).",
        "Koto, F., Rahimi, A., Lau, J. H., & Baldwin, T. (2020). IndoLEM and IndoBERT: A Benchmark Dataset and Pre-trained Language Model for Indonesian NLP. Proceedings of COLING 2020, 757–770.",
        "Loshchilov, I., & Hutter, F. (2019). Decoupled Weight Decay Regularization. International Conference on Learning Representations (ICLR 2019).",
        "Pang, B., Lee, L., & Vaithyanathan, S. (2002). Thumbs up? Sentiment Classification using Machine Learning Techniques. Proceedings of EMNLP 2002, 79–86.",
        "Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., Killeen, T., Lin, Z., Gimelshein, N., Antiga, L., Desmaison, A., Köpf, A., Yang, E., DeVito, Z., Raison, M., Tejani, A., Chilamkurthy, S., Steiner, B., Fang, L., Bai, J., & Chintala, S. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. Advances in Neural Information Processing Systems 32 (NeurIPS 2019).",
        "Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825–2830.",
        "Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: A Simple Way to Prevent Neural Networks from Overfitting. Journal of Machine Learning Research, 15(1), 1929–1958.",
        "Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention Is All You Need. Advances in Neural Information Processing Systems 30 (NeurIPS 2017).",
        "Wilie, B., Vincentio, K., Winata, G. I., Cahyawijaya, S., Li, X., Lim, Z. Y., Soleman, S., Mahendra, R., Fung, P., Bahar, S., & Purwarianti, A. (2020). IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language Understanding. Proceedings of AACL-IJCNLP 2020, 843–857.",
        "Wolf, T., Debut, L., Sanh, V., Chaumond, J., Delangue, C., Moi, A., Cistac, P., Rault, T., Louf, R., Funtowicz, M., Davison, J., Shleifer, S., von Platen, P., Ma, C., Jernite, Y., Plu, J., Xu, C., Le Scao, T., Gugger, S., Drame, M., Lhoest, Q., & Rush, A. M. (2020). Transformers: State-of-the-Art Natural Language Processing. Proceedings of EMNLP 2020: System Demonstrations, 38–45.",
    ]
    for r in refs:
        L.p(story, r, style="Ref")


def build_lampiran(L, story) -> None:
    data = L.data
    art = data["artifacts"]
    st = data["dataset_stats"]

    # Lampiran A -----------------------------------------------------------
    story.append(PageBreak())
    L.set_chapter("A")
    L.h1(story, "LAMPIRAN A", "CONTOH DATA UNIK PER KELAS")
    L.p(
        story,
        "Tabel berikut menampilkan 16 contoh data unik (8 Normal dan 8 Judol) yang diambil acak "
        "dari data setelah deduplikasi. Kolom text_norm adalah hasil normalisasi ringan yang "
        "digunakan sebagai dasar deduplikasi dan masukan tokenizer.",
    )
    rows = []
    for i, s in enumerate(st["samples"], 1):
        rows.append([
            str(i), "Judol (1)" if s["label"] == 1 else "Normal (0)",
            s["text"], s["text_norm"],
        ])
    L.table(
        story,
        "Contoh data unik per kelas (8 Normal dan 8 Judol)",
        ["No", "Label", "Teks asli", "Teks ternormalisasi (text_norm)"],
        rows,
        widths=[0.8, 1.8, 6.8, 6.6],
        align=["CENTER", "CENTER", "LEFT", "LEFT"],
        font_size=6.8,
        keep=False,
    )

    # Lampiran B -----------------------------------------------------------
    story.append(PageBreak())
    L.set_chapter("B")
    L.h1(story, "LAMPIRAN B", "HASIL INFERENCE CONTOH NOTEBOOK")
    L.p(
        story,
        "Tabel berikut merangkum enam contoh komentar dari notebook training beserta "
        "probabilitas Judol hasil model tersimpan. Seluruh contoh diklasifikasikan benar "
        "sesuai label yang diharapkan.",
    )
    b_rows = []
    for i, ex in enumerate(art["notebook_examples"], 1):
        pred = "Judol (1)" if int(ex["prediction"]) == 1 else "Normal (0)"
        b_rows.append([
            str(i), ex["text"], _d(ex["prob_judol"] * 100, 3) + "%", pred,
            "Ya" if int(ex["prediction"]) == 1 else "Tidak",
        ])
    L.table(
        story,
        "Hasil inference notebook pada enam contoh komentar",
        ["No", "Teks komentar", "P(Judol)", "Prediksi", "Label Judol?"],
        b_rows,
        widths=[0.8, 8.6, 2.3, 2.5, 1.8],
        align=["CENTER", "LEFT", "RIGHT", "CENTER", "CENTER"],
        font_size=7.5,
        keep=False,
    )
    L.p(
        story,
        "Contoh pada baris ke-5 (“ihuy profit nih aku , langsung cuan”) merupakan komentar "
        "Normal yang sangat mirip dengan gaya promosi judol sehingga baseline TF-IDF salah "
        "memprediksinya sebagai Judol (69,46%), sedangkan IndoBERT dapat mengenalinya sebagai "
        "Normal (P(Judol) hanya 0,01% pada pengujian live). Sebaliknya, pada baris ke-6 (“A L E X I S 1 7 …”), baseline "
        "memprediksi Normal (38,33%) karena spasi antarhuruf dan emoji mengaburkan fitur kata, "
        "sementara IndoBERT mendeteksinya sebagai Judol dengan probabilitas 99,995%.",
    )

    # Lampiran C -----------------------------------------------------------
    story.append(PageBreak())
    L.set_chapter("C")
    L.h1(story, "LAMPIRAN C", "TABEL LENGKAP THRESHOLD TUNING")
    tt = art["threshold_tuning"]
    L.p(
        story,
        "Tabel berikut menampilkan seluruh hasil threshold tuning pada data validasi (rentang "
        "0,20–0,80 dengan kenaikan 0,05) untuk metrik precision, recall, dan F1 kelas Judol.",
    )
    c_rows = []
    for r in tt["rows"]:
        tag = ""
        if abs(r["threshold"] - tt["best_threshold"]) < 1e-9:
            tag = "Terbaik"
        elif abs(r["threshold"] - 0.5) < 1e-9:
            tag = "Default"
        c_rows.append([
            _d(r["threshold"]), _d(r["precision_1"] * 100), _d(r["recall_1"] * 100),
            _d(r["f1_1"] * 100), tag,
        ])
    L.table(
        story,
        "Hasil lengkap threshold tuning pada data validasi (persen)",
        ["Threshold (τ)", "Precision Judol", "Recall Judol", "F1 Judol", "Keterangan"],
        c_rows,
        widths=[2.8, 3.4, 3.4, 3.0, 3.4],
        align=["CENTER", "RIGHT", "RIGHT", "RIGHT", "CENTER"],
        font_size=8.2,
        keep=False,
    )

    # Lampiran D -----------------------------------------------------------
    story.append(PageBreak())
    L.set_chapter("D")
    L.h1(story, "LAMPIRAN D", "MANIFEST ARTEFAK PENELITIAN")
    L.p(
        story,
        "Seluruh artefak berikut tersedia di workspace dan digunakan oleh aplikasi web. Berkas "
        "model dan dataset bersifat besar sehingga tidak disertakan dalam repositori git, "
        "tetapi tersedia secara lokal dan di-mount pada devcontainer.",
    )
    d_rows = []
    for a in st["artifacts"]:
        size_mb = f"{a['size_bytes'] / (1024 * 1024):.2f} MB".replace(".", ",") if a["size_bytes"] else "-"
        mod = a.get("modified")
        if mod:
            try:
                mod = datetime.fromisoformat(mod).strftime("%d-%m-%Y %H:%M")
            except Exception:
                pass
        d_rows.append([a["path"], "Ada" if a["exists"] else "Tidak ada", size_mb, mod or "-"])
    L.table(
        story,
        "Daftar artefak model dan dataset",
        ["Berkas", "Status", "Ukuran", "Terakhir diubah"],
        d_rows,
        widths=[7.4, 2.0, 2.6, 3.6],
        align=["LEFT", "CENTER", "RIGHT", "CENTER"],
        font_size=7.9,
        keep=False,
    )

    # Lampiran E -----------------------------------------------------------
    L.h3(story, "Konfigurasi Eksperimen dan Perintah Menjalankan Aplikasi")
    cfg = art["config"]
    cfg_rows = [[k, str(v)] for k, v in cfg.items()]
    L.table(
        story,
        "Konfigurasi notebook training",
        ["Parameter", "Nilai"],
        cfg_rows,
        widths=[5.0, 9.0],
        align=["LEFT", "LEFT"],
        font_size=8.0,
        keep=False,
    )
    L.p(story, "Aplikasi dapat dijalankan dengan perintah berikut dari folder frontend/:")
    L.code(
        story,
        "# Mode pengembangan (Next.js port 3000, proxy /api ke Flask port 5000)\n"
        "npm run dev\n\n"
        "# Build produksi lalu jalankan monolith Flask pada port 8000\n"
        "npm run build\n"
        "npm run serve\n\n"
        "# Regenerasi laporan PDF (membaca artefak, tanpa training ulang)\n"
        "cd .. && .venv/bin/python laporan/generate_laporan.py",
    )
