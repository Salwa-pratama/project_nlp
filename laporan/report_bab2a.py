#!/usr/bin/env python3
"""BAB II bagian A: gambaran sistem, dataset, preprocessing, tokenisasi, model, training."""

from __future__ import annotations

from reportlab.platypus import PageBreak, Spacer


def _n(v):
    return f"{int(v):,}".replace(",", ".")


def _d(v, dec=2):
    return f"{v:.{dec}f}".replace(".", ",")


def build_bab2a(L, story) -> None:
    data = L.data
    art = data["artifacts"]
    st = data["dataset_stats"]
    raw = st["raw"]
    clean = st["cleaning"]
    eda = st["eda"]
    split = art["split"]
    tok = data["token_stats"]

    L.set_chapter("2")
    L.h1(story, "BAB II", "PERANCANGAN SISTEM")

    # 2.1 -------------------------------------------------------------------
    L.h2(story, "2.1 Gambaran Umum Sistem")
    L.p(
        story,
        "Sistem yang dibangun terdiri atas dua jalur yang saling terhubung, yaitu pipeline "
        "offline untuk training model dan pipeline online untuk inference pada aplikasi web. "
        "Pipeline offline dijalankan satu kali di notebook training dan menghasilkan artefak "
        "berupa bobot model IndoBERT, tokenizer, serta model baseline TF-IDF + Logistic "
        "Regression yang disimpan di folder model/. Pipeline online memuat artefak tersebut "
        "ke memori lalu melayani permintaan prediksi dari antarmuka web tanpa melakukan "
        "training ulang.",
    )
    L.figure(story, "fig_architecture.png", "Arsitektur sistem: pipeline offline training (kiri) dan pipeline online inference (kanan)", 16.2)
    L.p(
        story,
        "Pada jalur offline, dataset mentah dibaca dari dataset/dataset.csv, dibersihkan, "
        "diduplikasi, dibagi menjadi train/validasi/test secara stratified, ditokenisasi "
        "dengan WordPiece, lalu digunakan untuk fine-tuning IndoBERT. Pada jalur online, "
        "pengguna mengetik komentar di halaman Prediksi; browser mengirim permintaan ke "
        "endpoint Flask /api/predict. Server melakukan normalisasi teks yang identik dengan "
        "tahap training, tokenisasi, inference IndoBERT, softmax, dan pembandingan terhadap "
        "threshold untuk menentukan label. Sebagai pembanding, server juga menjalankan "
        "baseline TF-IDF + Logistic Regression pada teks yang sama.",
    )

    # 2.2 -------------------------------------------------------------------
    L.h2(story, "2.2 Dataset dan Eksplorasi Data")
    L.p(
        story,
        f"Dataset tersimpan pada berkas dataset/dataset.csv dan berisi {_n(raw['rows'])} baris "
        f"dengan kolom {', '.join(raw['columns'])}. Kolom text memuat komentar YouTube "
        "berbahasa Indonesia, kolom label memuat label biner (0 = Normal, 1 = Judol), dan "
        "kolom text_preprocessed merupakan hasil preprocessing awal yang sebagian kosong. "
        "Ringkasan kondisi dataset ditunjukkan pada Tabel 2.1.",
    )
    L.table(
        story,
        "Ringkasan dataset mentah dan hasil pembersihan",
        ["Aspek", "Nilai", "Keterangan"],
        [
            ["Jumlah baris mentah", _n(raw["rows"]), "Seluruh baris pada dataset.csv"],
            ["Kolom", ", ".join(raw["columns"]), "3 kolom"],
            ["Label Normal (0) mentah", f"{_n(raw['label_counts']['0'])} ({_d(raw['label_counts']['0'] / raw['rows'] * 100)}%)", "Kelas mayoritas"],
            ["Label Judol (1) mentah", f"{_n(raw['label_counts']['1'])} ({_d(raw['label_counts']['1'] / raw['rows'] * 100)}%)", "Kelas minoritas"],
            ["Missing value text / label", f"{raw['missing']['text']} / {raw['missing']['label']}", "Tidak ada missing pada dua kolom utama"],
            ["Missing value text_preprocessed", _n(raw["missing"]["text_preprocessed"]), "Kolom turunan, tidak dipakai untuk split"],
            ["Teks duplikat (persis)", _n(raw["duplicate_texts"]), "Dihitung dari kolom text"],
            ["Setelah dropna text & label", _n(clean["rows_after_dropna"]), "21 baris dihapus"],
            ["Label konflik", _n(clean["conflicting_texts"]), "Teks sama dengan label berbeda"],
            ["Data unik siap split", _n(clean["rows_after_dedup"]), f"{_n(clean['removed_rows'])} baris dibuang ({_d(clean['duplicate_ratio'] * 100)}%)"],
            ["Komposisi data unik", f"{_n(clean['label_counts_after_dedup']['0'])} Normal : {_n(clean['label_counts_after_dedup']['1'])} Judol", f"{_d(clean['proportions_after_dedup']['0'] * 100)}\u2009% : {_d(clean['proportions_after_dedup']['1'] * 100)}\u2009%"],
        ],
        widths=[4.5, 5.0, 6.4],
        align=["LEFT", "LEFT", "LEFT"],
        font_size=7.9,
    )
    L.figure(story, "fig_dataset_labels.png", "Distribusi jumlah label sebelum dan sesudah pembersihan serta rasio kelas", 16.0)
    L.p(
        story,
        f"Dataset mentah didominasi kelas Normal sebanyak {_d(raw['label_counts']['0'] / raw['rows'] * 100)}% "
        f"berbanding {_d(raw['label_counts']['1'] / raw['rows'] * 100)}% Judol. Setelah deduplikasi, "
        f"rasio kelas Judol turun menjadi {_d(clean['proportions_after_dedup']['1'] * 100)}% karena banyak "
        "komentar promosi yang identik atau sangat mirip muncul berulang kali. Ketidakseimbangan "
        "ini menjadi salah satu tantangan utama karena model berisiko mengabaikan kelas Judol.",
    )
    L.figure(story, "fig_dataset_cleaning.png", "Funnel pembersihan data: dropna, deduplikasi, dan penghapusan label konflik", 15.6)
    L.p(
        story,
        "Pembersihan dilakukan dengan membuang baris yang kehilangan teks atau label, lalu "
        "menormalkan teks. Apabila teks yang sudah dinormalisasi memiliki label berbeda "
        f"(konflik), seluruh kemunculannya dibuang ({_n(clean['conflicting_texts'])} teks konflik). "
        "Setelah itu, duplikat berdasarkan teks ternormalisasi dipertahankan satu kali. "
        f"Langkah ini membuang {_n(clean['removed_rows'])} baris ({_d(clean['duplicate_ratio'] * 100)}% "
        "dari data setelah dropna) sehingga data yang tersisa benar-benar unik.",
    )
    L.figure(story, "fig_dataset_length.png", "Sebaran panjang karakter per kelas dan panjang kata pada data unik", 16.2)
    L.p(
        story,
        f"Rata-rata panjang komentar adalah {_d(eda['avg_char_length']['all'])} karakter "
        f"(Normal {_d(eda['avg_char_length']['normal'])}; Judol {_d(eda['avg_char_length']['judol'])}) "
        f"dengan median {eda['median_char_length']} karakter. Dalam satuan kata, rata-rata "
        f"{_d(eda['avg_word_length']['all'], 1)} kata dan median {eda['median_word_length']} kata. "
        "Sebagian besar komentar berukuran pendek (0–100 karakter), sehingga panjang maksimum "
        "128 token WordPiece sudah sangat mencukupi untuk hampir seluruh data.",
    )
    L.figure(story, "fig_dataset_tokens.png", "Token paling sering muncul pada komentar Normal dan Judol setelah stopword sederhana", 16.2)
    L.p(
        story,
        "Gambar 2.5 memperlihatkan kosakata pembeda yang khas. Komentar Judol didominasi "
        "istilah seperti bikin, main, dora77, google, probet855, pulauwin, dan video, yang "
        "mengindikasikan nama situs dan ajakan bermain. Sebaliknya, komentar Normal lebih "
        "banyak memuat kata umum seperti saya, ketua, dia, orang, pake, main, dan semoga. "
        "Perbedaan kosakata ini menjadi sinyal kuat bagi model klasifikasi.",
    )
    # Contoh data mentah
    rows = []
    for i, r in enumerate(raw["sample_rows"][:5], 1):
        pv = r["text_preprocessed"] if r["text_preprocessed"] else "(kosong)"
        rows.append([str(i), r["text"], "Judol (1)" if r["label"] == 1 else "Normal (0)", pv])
    L.table(
        story,
        "Contoh baris data mentah (5 baris pertama)",
        ["No", "Teks komentar (text)", "Label", "text_preprocessed"],
        rows,
        widths=[0.8, 7.6, 1.9, 5.6],
        align=["CENTER", "LEFT", "CENTER", "LEFT"],
        font_size=7.0,
        keep=False,
    )

    # 2.3 -------------------------------------------------------------------
    L.h2(story, "2.3 Tahapan Pipeline Preprocessing dan Pelatihan")
    L.p(
        story,
        "Pipeline training terdiri atas dua belas tahap yang dijalankan berurutan di notebook "
        "train/train_bert.ipynb. Ringkasan seluruh tahap ditunjukkan pada Gambar 2.6 dan "
        "Tabel 2.3, sedangkan penjelasan rinci setiap tahap diuraikan pada subbab berikutnya.",
    )
    L.figure(story, "fig_pipeline_overview.png", "Ringkasan dua belas tahap pipeline deteksi judol berbasis IndoBERT", 16.2)
    step_rows = [
        [str(s["id"]), s["title"], s["summary"]] for s in art["pipeline_steps"]
    ]
    L.table(
        story,
        "Dua belas tahap pipeline training dan inference",
        ["No", "Tahap", "Ringkasan proses"],
        step_rows,
        widths=[0.9, 4.3, 10.7],
        align=["CENTER", "LEFT", "LEFT"],
        font_size=7.5,
        keep=False,
    )

    # 2.3.1
    L.h3(story, "2.3.1 Load Dataset dan Eksplorasi Data Awal (EDA)")
    L.p(
        story,
        f"Tahap pertama memuat {_n(raw['rows'])} baris dari dataset/dataset.csv menggunakan "
        "pandas. EDA awal memeriksa jumlah baris, distribusi label, missing value, dan "
        f"duplikat. Hasilnya, terdapat {_n(raw['label_counts']['0'])} komentar Normal dan "
        f"{_n(raw['label_counts']['1'])} komentar Judol, {_n(raw['missing']['text_preprocessed'])} "
        f"nilai kosong pada text_preprocessed, serta {_n(raw['duplicate_texts'])} teks duplikat persis. "
        "Temuan ini menjadi dasar mengapa tahap deduplikasi dan penanganan label konflik diperlukan.",
    )

    # 2.3.2
    L.h3(story, "2.3.2 Normalisasi Teks Ringan (BERT-friendly)")
    L.p(
        story,
        "Normalisasi dirancang ringan agar sesuai karakteristik IndoBERT yang bersifat uncased "
        "dan telah dilatih pada teks beragam. Lima langkah dilakukan berurutan: (1) normalisasi "
        "Unicode NFKD lalu membuang combining mark sehingga huruf bergaya seperti huruf matematika tebal yang menyerupai GACOR, "
        "huruf lebar penuh, atau huruf beraksen kembali ke bentuk dasar; (2) case folding ke "
        "huruf kecil; (3) penghapusan URL dengan regex; (4) penghapusan karakter zero-width dan "
        "karakter arah teks (bidi) yang sering dipakai untuk obfuskasi; dan (5) perapian spasi "
        "menjadi satu spasi serta trim di awal dan akhir. Implementasi fungsi tersebut adalah "
        "sebagai berikut.",
    )
    L.code(
        story,
        "URL_RE = re.compile(r\"(https?://\\S+|www\\.\\S+)\")\n"
        "ZERO_WIDTH_RE = re.compile(r\"[\\u200b-\\u200f\\u202a-\\u202e\\u2060\\ufeff]\")\n\n"
        "def normalize_text(text: str) -> str:\n"
        "    text = unicodedata.normalize(\"NFKD\", str(text))\n"
        "    text = \"\".join(ch for ch in text if not unicodedata.combining(ch))\n"
        "    text = text.lower()\n"
        "    text = URL_RE.sub(\" \", text)\n"
        "    text = ZERO_WIDTH_RE.sub(\"\", text)\n"
        "    return re.sub(r\"\\s+\", \" \", text).strip()",
    )
    demo = data["preprocess_demo"]
    demo_rows = [
        ["0", "Teks asli", "(sebelum preprocessing)", demo["original"]],
    ]
    step_names = {
        "unicode": ("NFKD + buang combining mark", "Normalisasi Unicode, huruf bergaya dan aksen kembali ke huruf dasar"),
        "lowercase": ("Case folding", "Seluruh huruf diubah menjadi huruf kecil"),
        "url": ("Hapus URL", "Regex http(s):// dan www. dibuang"),
        "zero_width": ("Hapus zero-width/bidi", "Karakter tak terlihat dihapus"),
        "whitespace": ("Rapikan spasi", "Spasi beruntun dijadikan satu lalu di-trim"),
    }
    for idx, stp in enumerate(demo["steps"], 1):
        t, desc = step_names[stp["key"]]
        demo_rows.append([str(idx), t, desc, stp["result"]])
    L.p(
        story,
        "Contoh penerapan kelima langkah pada teks sintetis yang memuat huruf matematika tebal, "
        "huruf beraksen, emoji, karakter zero-width, dan URL ditunjukkan pada Tabel 2.4, "
        "Gambar 2.7, dan Gambar 2.8. Teks tersebut bukan bagian dari dataset, melainkan contoh "
        "ilustratif agar setiap langkah terlihat jelas.",
    )
    L.table(
        story,
        "Contoh hasil setiap tahap normalisasi teks (teks sintetis)",
        ["No", "Tahapan", "Operasi", "Hasil teks"],
        demo_rows,
        widths=[0.8, 3.3, 4.6, 7.2],
        align=["CENTER", "LEFT", "LEFT", "LEFT"],
        font_size=6.9,
        keep=True,
    )
    L.figure(story, "fig_preprocessing_steps.png", "Diagram alur preprocessing dari teks asli hingga siap ditokenisasi", 16.2)
    L.figure(story, "fig_preprocessing_length.png", "Perubahan jumlah karakter pada setiap tahap preprocessing", 14.2)
    L.p(
        story,
        "Perlu dicatat bahwa langkah NFKD dapat menambah karakter sementara karena dekomposisi, "
        "namun combining mark langsung dibuang pada langkah yang sama sehingga panjang akhir "
        "kembali setara. Penghapusan URL dan karakter zero-width memberikan pengurangan panjang "
        "paling signifikan. Normalisasi ini sengaja tidak melakukan stemming, penghapusan tanda "
        "baca secara agresif, atau normalisasi slang agar pola penulisan khas promosi judol tetap "
        "dapat dipelajari oleh IndoBERT. Sebagai pembanding, baseline TF-IDF menggunakan "
        "pembersihan lebih agresif (huruf kecil, URL dihapus, dan semua non-alfanumerik diganti spasi).",
    )

    # 2.3.3
    L.h3(story, "2.3.3 Deduplikasi dan Penanganan Label Konflik")
    L.p(
        story,
        "Setelah normalisasi, setiap komentar memiliki representasi text_norm. Komentar dengan "
        "text_norm identik namun label berbeda dianggap konflik dan seluruh barisnya dibuang "
        "agar model tidak menerima sinyal yang bertentangan. Sisanya diduplikasi dengan hanya "
        "mempertahankan satu baris per text_norm. Ringkasan hasil tahap ini ditunjukkan pada "
        "Tabel 2.5.",
    )
    L.table(
        story,
        "Ringkasan hasil deduplikasi dan penanganan label konflik",
        ["Ukuran", "Jumlah", "Persentase terhadap data bersih"],
        [
            ["Baris setelah dropna", _n(clean["rows_after_dropna"]), "100,00%"],
            ["Teks dengan label konflik (unik)", _n(clean["conflicting_texts"]), "Dibuang seluruhnya"],
            ["Baris duplikat dihapus", _n(clean["removed_rows"]), _d(clean["duplicate_ratio"] * 100) + "%"],
            ["Data unik siap split", _n(clean["rows_after_dedup"]), "Normal " + _n(clean["label_counts_after_dedup"]["0"]) + " · Judol " + _n(clean["label_counts_after_dedup"]["1"])],
        ],
        widths=[6.0, 3.0, 6.8],
        align=["LEFT", "LEFT", "LEFT"],
        font_size=8.0,
    )

    # 2.3.4
    L.h3(story, "2.3.4 Split Stratified 80% / 10% / 10%")
    L.p(
        story,
        "Data unik dibagi menjadi tiga bagian dengan proporsi 80% train, 10% validasi, dan 10% "
        "test. Fungsi train_test_split dipanggil dua kali dengan parameter stratify pada kolom "
        "label dan random_state=42 sehingga proporsi kelas terjaga di setiap subset. Pemeriksaan "
        "kebocoran data (leakage) antara train, validasi, dan test tidak menemukan teks yang "
        f"tumpang tindih (leakage_found = {split['leakage_found']}). Distribusi subset "
        "ditunjukkan pada Tabel 2.6 dan Gambar 2.9.",
    )
    sp_rows = []
    for name, key in (("Train (80%)", "train"), ("Validasi (10%)", "val"), ("Test (10%)", "test")):
        d = split[key]
        sp_rows.append([
            name, _n(d["total"]), _n(d["normal"]), _n(d["judol"]),
            _d(d["judol"] / d["total"] * 100) + "%",
        ])
    sp_rows.append(["Total", _n(split["train"]["total"] + split["val"]["total"] + split["test"]["total"]),
                    _n(split["train"]["normal"] + split["val"]["normal"] + split["test"]["normal"]),
                    _n(split["train"]["judol"] + split["val"]["judol"] + split["test"]["judol"]),
                    _d(clean["proportions_after_dedup"]["1"] * 100) + "%"])
    L.table(
        story,
        f"Distribusi subset data (random_state={split['random_state']}, stratified)",
        ["Subset", "Total", "Normal (0)", "Judol (1)", "Proporsi Judol"],
        sp_rows,
        widths=[3.4, 2.5, 2.8, 2.8, 3.2],
        align=["LEFT", "RIGHT", "RIGHT", "RIGHT", "RIGHT"],
        font_size=8.2,
    )
    L.figure(story, "fig_split.png", "Proporsi kelas Normal dan Judol pada subset train, validasi, dan test", 15.4)

    # 2.3.5
    L.h3(story, "2.3.5 Perhitungan Class Weight")
    L.p(
        story,
        "Ketidakseimbangan kelas ditangani dengan memberi bobot lebih besar pada kelas Judol. "
        "Bobot dihitung menggunakan sklearn.utils.class_weight.compute_class_weight dengan "
        "mode balanced:",
    )
    L.p(
        story,
        "<b>w<sub>c</sub> = N / (K × n<sub>c</sub>)</b>, dengan N = jumlah data train, "
        "K = jumlah kelas (2), dan n<sub>c</sub> = jumlah sampel kelas c. Bobot Normal (0) = "
        f"{_d(art['class_weights']['0'], 4)} dan bobot Judol (1) = {_d(art['class_weights']['1'], 4)}. "
        "Dengan demikian, setiap kesalahan pada komentar Judol dikenakan penalti sekitar 9,6 kali "
        "lebih besar dibandingkan kesalahan pada komentar Normal. Bobot ini digunakan sebagai "
        "argumen weight pada CrossEntropyLoss sehingga gradien tetap fokus pada kelas minoritas.",
        style="Body",
        raw=True,
    )
    L.figure(story, "fig_class_weights.png", "Perbandingan bobot kelas Normal dan Judol hasil compute_class_weight(balanced)", 12.6)

    # 2.3.6
    L.h3(story, "2.3.6 Tokenisasi WordPiece dan Pembentukan Dataset PyTorch")
    L.p(
        story,
        "Tokenisasi menggunakan tokenizer IndoBERT berbasis WordPiece. Setiap teks dinormalisasi "
        "kembali menggunakan fungsi yang sama, lalu dipecah menjadi subword, ditambahkan token "
        "khusus [CLS] di awal dan [SEP] di akhir, serta dipotong atau dipad hingga panjang "
        "maksimum 128 token. Pada implementasi training, seluruh sequence dipad ke max_length "
        "sehingga jumlah batch dapat dihitung pasti seperti pada Tabel 2.7.",
    )
    L.table(
        story,
        "Konfigurasi tokenisasi dan jumlah batch",
        ["Parameter", "Nilai", "Keterangan"],
        [
            ["Kelas tokenizer", "BertTokenizer (WordPiece)", "indobenchmark/indobert-base-p1"],
            ["max_length", "128 token", "Termasuk [CLS] dan [SEP]"],
            ["Padding", "max_length", "Untuk training dan evaluasi batch"],
            ["Truncation", "Ya", "Token berlebih dipotong"],
            ["Batch size", "16", "Train, validasi, dan test"],
            ["Batch train", f"{art['tokenization']['train_batches']} batch", f"Total {_n(split['train']['total'])} sampel"],
            ["Batch validasi", f"{art['tokenization']['val_batches']} batch", f"Total {_n(split['val']['total'])} sampel"],
            ["Batch test", f"{art['tokenization']['test_batches']} batch", f"Total {_n(split['test']['total'])} sampel"],
        ],
        widths=[3.8, 4.4, 7.6],
        align=["LEFT", "LEFT", "LEFT"],
        font_size=8.0,
    )
    L.p(
        story,
        "Untuk memeriksa kecukupan max_length, dilakukan analisis panjang token pada sampel "
        "3.000 teks unik (1.500 Normal dan 1.500 Judol) menggunakan tokenizer yang sama tanpa "
        "truncation. Hasil yang ditunjukkan pada Tabel 2.8 dan Gambar 2.11 memperlihatkan "
        f"rata-rata {_d(tok['overall']['mean'])} token, median {tok['overall']['median']:.0f} token, "
        f"persentil ke-95 sebesar {_d(tok['overall']['p95'])} token, dan nilai maksimum {tok['overall']['max']} token. "
        f"Hanya {tok['overall']['truncated_128']} dari {_n(tok['sample_size'])} teks ({_d(tok['overall']['truncated_rate'] * 100)}%) "
        "yang melebihi 128 token sehingga dampak truncation sangat kecil.",
    )
    L.table(
        story,
        "Statistik panjang token WordPiece (sampel 3.000 teks unik)",
        ["Kelompok", "Sampel", "Rata-rata", "Median", "P95", "Maks", "> 128 token"],
        [
            ["Normal (0)", _n(tok["sample_normal"]), _d(tok["normal"]["mean"]), f"{tok['normal']['median']:.0f}",
             _d(tok["normal"]["p95"]), str(tok["normal"]["max"]), _n(tok["normal"]["truncated_128"])],
            ["Judol (1)", _n(tok["sample_judol"]), _d(tok["judol"]["mean"]), f"{tok['judol']['median']:.0f}",
             _d(tok["judol"]["p95"]), str(tok["judol"]["max"]), _n(tok["judol"]["truncated_128"])],
            ["Gabungan", _n(tok["sample_size"]), _d(tok["overall"]["mean"]), f"{tok['overall']['median']:.0f}",
             _d(tok["overall"]["p95"]), str(tok["overall"]["max"]), _n(tok["overall"]["truncated_128"])],
        ],
        widths=[2.4, 1.9, 2.2, 1.9, 1.9, 1.8, 2.3],
        align=["LEFT", "RIGHT", "RIGHT", "RIGHT", "RIGHT", "RIGHT", "RIGHT"],
        font_size=7.8,
    )
    L.figure(story, "fig_token_length.png", "Distribusi panjang token per kelas dan kurva kumulatif efek truncation 128 token", 16.0)

    # 2.3.7
    L.h3(story, "2.3.7 Model IndoBERT dan Konfigurasi Optimasi")
    L.p(
        story,
        f"Model utama adalah {art['meta']['base_model']} dengan arsitektur "
        f"{art['model']['architecture']}. Model memiliki {art['model']['num_hidden_layers']} lapisan "
        f"Transformer encoder, hidden size {art['model']['hidden_size']}, {art['model']['num_attention_heads']} "
        f"attention head, vocab {_n(art['model']['vocab_size'])}, dan posisi maksimum "
        f"{art['model']['max_position_embeddings']} token. Classification head terdiri atas "
        "lapisan dropout dan linear menuju dua label (Normal dan Judol). Seluruh parameter "
        f"sebanyak {_n(art['model']['total_parameters'])} di-fine-tune (full fine-tuning) dengan "
        "konfigurasi pada Tabel 2.9.",
    )
    opt = art["optimization"]
    L.table(
        story,
        "Konfigurasi model dan optimasi training",
        ["Komponen", "Pengaturan", "Keterangan"],
        [
            ["Arsitektur", art["model"]["architecture"], "Dua label: 0 Normal, 1 Judol"],
            ["Base model", art["meta"]["base_model"], "IndoBERT base, uncased"],
            ["Jumlah parameter", _n(art["model"]["total_parameters"]), "Full fine-tuning"],
            ["Optimizer", opt["optimizer"], "AdamW"],
            ["Learning rate", f"{opt['learning_rate']:.0e}".replace("e-05", "e-5"), "Untuk semua parameter"],
            ["Weight decay", _d(opt["weight_decay"], 2), "Regularisasi L2"],
            ["Scheduler", opt["scheduler"], f"warmup_ratio = {art['config']['WARMUP_RATIO']}"],
            ["Warmup steps", _n(opt["warmup_steps"]), f"Total {_n(opt['total_steps'])} langkah"],
            ["Gradient clipping", _d(opt["grad_clip"], 1), "Mencegah exploding gradient"],
            ["Loss", "CrossEntropyLoss berbobot", "Menggunakan class weight 0,5519 : 5,3153"],
            ["Epoch", str(art["config"]["EPOCHS"]), f"Batch size {art['config']['BATCH_SIZE']}, seed {art['config']['SEED']}"],
            ["Seleksi checkpoint", opt["checkpoint_selection"], "Checkpoint terbaik disimpan"],
        ],
        widths=[3.6, 5.2, 7.0],
        align=["LEFT", "LEFT", "LEFT"],
        font_size=7.9,
    )

    # 2.3.8
    L.h3(story, "2.3.8 Training dan Seleksi Checkpoint")
    L.p(
        story,
        "Training dijalankan selama tiga epoch pada GPU. Pada akhir setiap epoch dihitung loss "
        "validasi serta metrik precision, recall, F1 kelas Judol, dan F1-macro. Checkpoint "
        "yang disimpan adalah checkpoint dengan F1-macro validasi tertinggi. Karena metrik "
        "validasi meningkat pada setiap epoch, checkpoint terbaik berasal dari epoch ke-3 dengan "
        f"F1-macro validasi {_d(art['training_summary']['best_val_f1_macro'] * 100)}%. Kurva loss "
        "dan metrik validasi ditunjukkan pada Gambar 2.12, sedangkan nilai lengkapnya pada Tabel 2.10.",
    )
    hist_rows = []
    for h in art["history"]:
        hist_rows.append([
            str(h["epoch"]), _d(h["train_loss"], 4), _d(h["val_loss"], 4),
            _d(h["val_accuracy"] * 100), _d(h["val_precision_1"] * 100), _d(h["val_recall_1"] * 100),
            _d(h["val_f1_1"] * 100), _d(h["val_f1_macro"] * 100),
            "Terbaik" if h["best_checkpoint"] else "-",
        ])
    L.table(
        story,
        "Riwayat training dan metrik validasi per epoch (dalam persen untuk metrik)",
        ["Epoch", "Train loss", "Val loss", "Val acc", "Prec. 1", "Recall 1", "F1 1", "F1 macro", "Checkpoint"],
        hist_rows,
        widths=[1.1, 1.8, 1.7, 1.7, 1.7, 1.8, 1.6, 1.8, 1.9],
        align=["CENTER", "RIGHT", "RIGHT", "RIGHT", "RIGHT", "RIGHT", "RIGHT", "RIGHT", "CENTER"],
        font_size=7.4,
    )
    L.figure(story, "fig_training_curves.png", "Kurva loss training–validasi dan perkembangan metrik validasi per epoch", 16.0)
    L.p(
        story,
        f"Loss training turun tajam dari {_d(art['history'][0]['train_loss'], 4)} menjadi "
        f"{_d(art['history'][-1]['train_loss'], 4)} sementara loss validasi turun dari "
        f"{_d(art['history'][0]['val_loss'], 4)} menjadi {_d(art['history'][-1]['val_loss'], 4)}. "
        "Tidak terlihat indikasi overfitting berat karena loss validasi tetap menurun dan "
        "metrik validasi terus membaik hingga epoch terakhir.",
    )
    story.append(PageBreak())
