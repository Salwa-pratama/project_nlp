#!/usr/bin/env python3
"""Isi BAB I Pendahuluan + Abstrak."""

from __future__ import annotations

from reportlab.platypus import PageBreak, Spacer
from reportlab.lib.units import cm


def _n(v):
    return f"{int(v):,}".replace(",", ".")


def _d(v, dec=2):
    return f"{v:.{dec}f}".replace(".", ",")


def build_abstrak(L, story) -> None:
    data = L.data
    art = data["artifacts"]
    tm = art["test_metrics"]
    st = data["dataset_stats"]
    clean = st["cleaning"]
    base = data.get("baseline_eval") or {}

    L.front_title(story, "ABSTRAK", toc=True, level=0)
    L.p(
        story,
        "Promosi judi online (judol) di kolom komentar YouTube semakin masif dan sering "
        "disamarkan melalui variasi penulisan, karakter Unicode bergaya, spasi antarhuruf, "
        "emoji, tautan, serta karakter tak terlihat (zero-width). Penelitian ini membangun "
        "pipeline Natural Language Processing (NLP) end-to-end untuk mengklasifikasikan "
        "komentar berbahasa Indonesia ke dalam dua kelas, yaitu Normal (0) dan Judol (1), "
        "menggunakan model pra-latih IndoBERT (indobenchmark/indobert-base-p1) yang di-fine-tune. "
        f"Dataset awal berisi {_n(st['raw']['rows'])} baris komentar; setelah pembersihan, "
        f"deduplikasi, dan penghapusan label konflik diperoleh {_n(clean['rows_after_dedup'])} teks unik "
        f"({_n(clean['label_counts_after_dedup']['0'])} Normal dan {_n(clean['label_counts_after_dedup']['1'])} Judol) "
        "yang dibagi secara stratified menjadi 80% train, 10% validasi, dan 10% test.",
    )
    L.p(
        story,
        "Preprocessing dirancang ringan dan ramah BERT: normalisasi NFKD dan pembuangan "
        "combining mark, case folding, penghapusan URL, penghapusan karakter zero-width/bidi, "
        "serta perapian spasi. Ketidakseimbangan kelas ditangani dengan bobot kelas seimbang "
        "(balanced class weight) pada fungsi Cross-Entropy. Model di-fine-tune penuh (full "
        "fine-tuning) selama tiga epoch dengan AdamW, learning rate 2e-5, warmup linear 10%, "
        "dan pemilihan checkpoint berdasarkan F1-macro validasi. Pada data test (3.421 sampel), "
        f"model mencapai akurasi {_d(tm['accuracy'] * 100)}%, precision kelas Judol {_d(tm['precision_1'] * 100)}%, "
        f"recall kelas Judol {_d(tm['recall_1'] * 100)}%, F1 kelas Judol {_d(tm['f1_1'] * 100)}%, dan "
        f"F1-macro {_d(tm['f1_macro'] * 100)}%.",
    )
    L.p(
        story,
        "Model dibandingkan dengan baseline TF-IDF + Logistic Regression yang dievaluasi ulang "
        f"pada split test yang sama (akurasi {_d(base.get('accuracy', 0) * 100)}%, F1-macro "
        f"{_d(base.get('f1_macro', 0) * 100)}%), serta diuji threshold tuning pada data validasi "
        f"(threshold terbaik {_d(art['threshold_tuning']['best_threshold'])} dengan F1 {_d(art['threshold_tuning']['best_f1'] * 100)}%). "
        "Seluruh artefak training disajikan dalam aplikasi web monolith Next.js + Flask yang "
        "menampilkan dashboard, eksplorasi dataset, dokumentasi pipeline, evaluasi, dan prediksi "
        "teks secara live menggunakan model tersimpan tanpa retraining. Hasil pengujian "
        f"menunjukkan inference berjalan pada CPU dengan latensi sekitar {min(p['latency_ms'] for p in data['predictions']):.0f}–"
        f"{max(p['latency_ms'] for p in data['predictions']):.0f} ms per komentar.",
    )
    L.p(
        story,
        "Kata kunci: deteksi judi online, IndoBERT, fine-tuning, klasifikasi teks, "
        "preprocessing, threshold tuning, Flask, Next.js",
        style="BodyNoIndent",
    )
    story.append(PageBreak())


def build_bab1(L, story) -> None:
    L.set_chapter("1")
    L.h1(story, "BAB I", "PENDAHULUAN")

    L.h2(story, "1.1 Latar Belakang")
    L.p(
        story,
        "Perkembangan internet di Indonesia turut membuka ruang baru bagi praktik perjudian "
        "online (judol). Situs-situs judol memanfaatkan platform media sosial, khususnya kolom "
        "komentar YouTube, untuk menjangkau calon pemain melalui komentar promosi yang masif. "
        "Promosi tersebut umumnya memuat nama merek situs, ajakan mendaftar, nominal deposit, "
        "klaim kemenangan (maxwin), tautan, hingga ajakan menghubungi kontak tertentu. Karena "
        "komentar YouTube dapat ditulis oleh siapa saja dan dalam jumlah besar, moderasi manual "
        "tidak lagi memadai.",
    )
    L.p(
        story,
        "Pelaku promosi judol terus melakukan obfuskasi agar kontennya tidak mudah dikenali "
        "oleh filter kata kunci. Mereka menyisipkan spasi antarhuruf, memakai huruf Unicode "
        "bergaya (misalnya huruf matematika tebal), mengganti huruf dengan angka atau simbol, "
        "menambahkan emoji dan karakter zero-width, serta menuliskan tautan yang berubah-ubah. "
        "Variasi ejaan tidak baku dan singkatan khas media sosial juga lazim ditemukan. "
        "Akibatnya, pendekatan berbasis pencocokan kata kunci atau aturan sederhana mudah "
        "dilewati oleh pelaku, sementara pendekatan statistis klasik seperti TF-IDF dengan "
        "pengklasifikasi linear masih terbatas dalam menangkap konteks dan pola karakter yang "
        "tidak lazim.",
    )
    L.p(
        story,
        "Model bahasa pra-latih berbasis Transformer, khususnya BERT (Bidirectional Encoder "
        "Representations from Transformers), menawarkan representasi kontekstual dua arah yang "
        "kuat untuk tugas klasifikasi teks. IndoBERT merupakan adaptasi BERT untuk bahasa "
        "Indonesia yang dilatih pada korpus berbahasa Indonesia berskala besar. Dengan "
        "melakukan fine-tuning pada data komentar yang berlabel, IndoBERT dapat mempelajari "
        "pola promosi judol, termasuk kosakata khusus (misalnya nama situs dan istilah perjudian) "
        "yang tidak umum ditemukan pada korpus umum.",
    )
    L.p(
        story,
        f"Dataset yang digunakan dalam penelitian ini berisi {_n(L.data['dataset_stats']['raw']['rows'])} komentar "
        "berbahasa Indonesia dengan label biner. Setelah pembersihan dan deduplikasi, tersisa "
        f"{_n(L.data['dataset_stats']['cleaning']['rows_after_dedup'])} teks unik dengan rasio kelas yang tidak "
        "seimbang: kelas Normal sekitar 90,59% dan kelas Judol sekitar 9,41%. Kondisi ini "
        "menuntut penanganan khusus agar model tidak bias ke kelas mayoritas, terutama karena "
        "kesalahan meloloskan promosi judol (false negative) berdampak lebih besar daripada "
        "kesalahan menandai komentar normal (false positive).",
    )
    L.p(
        story,
        "Selain pemodelan, penelitian ini merancang pipeline lengkap yang dapat direproduksi "
        "dan dipresentasikan melalui aplikasi web. Pipeline mencakup eksplorasi data, "
        "preprocessing yang disesuaikan dengan tokenizer BERT, pemisahan data yang bebas "
        "kebocoran (leakage), perhitungan bobot kelas, tokenisasi WordPiece, fine-tuning, "
        "evaluasi pada data test, threshold tuning pada data validasi, serta inference pada "
        "komentar baru. Aplikasi web monolith menampilkan seluruh artefak tersebut dan "
        "memungkinkan pengguna menguji model secara langsung menggunakan model yang sudah "
        "tersimpan, tanpa melakukan training ulang.",
    )

    L.h2(story, "1.2 Rumusan Masalah")
    L.p(story, "Berdasarkan latar belakang di atas, rumusan masalah penelitian ini adalah:")
    L.bullets(
        story,
        [
            "Bagaimana karakteristik dataset komentar YouTube berbahasa Indonesia yang mengandung promosi judol, termasuk distribusi kelas, duplikasi, dan panjang teks?",
            "Bagaimana merancang tahapan preprocessing yang ramah tokenizer BERT untuk menormalkan variasi penulisan judol tanpa menghilangkan informasi penting?",
            "Bagaimana kinerja model IndoBERT yang di-fine-tune dengan bobot kelas seimbang dalam mengklasifikasikan komentar Normal dan Judol dibandingkan baseline TF-IDF + Logistic Regression?",
            "Bagaimana merancang aplikasi web yang menyajikan seluruh pipeline, evaluasi, dan prediksi live menggunakan model tersimpan?",
        ],
        numbered=True,
    )

    L.h2(story, "1.3 Tujuan Penelitian")
    L.p(story, "Tujuan yang ingin dicapai dalam penelitian ini adalah:")
    L.bullets(
        story,
        [
            "Menganalisis dataset komentar YouTube berbahasa Indonesia, mulai dari distribusi label, missing value, duplikasi, hingga karakteristik panjang teks dan token.",
            "Membangun pipeline preprocessing dan tokenisasi yang konsisten antara tahap training dan inference.",
            "Melatih dan mengevaluasi model IndoBERT untuk deteksi promosi judol, serta membandingkannya dengan baseline sederhana dan menganalisis threshold keputusan.",
            "Mengimplementasikan aplikasi web monolith Next.js dan Flask yang menampilkan dokumentasi pipeline, visualisasi dataset, evaluasi model, serta prediksi komentar secara live.",
        ],
        numbered=True,
    )

    L.h2(story, "1.4 Batasan Masalah")
    L.bullets(
        story,
        [
            "Data yang digunakan adalah dataset/dataset.csv berisi komentar YouTube berbahasa Indonesia dengan dua label: 0 (Normal) dan 1 (Judol).",
            "Model utama adalah indobenchmark/indobert-base-p1 yang di-fine-tune penuh untuk klasifikasi dua kelas dengan panjang maksimum 128 token.",
            "Preprocessing dibatasi pada normalisasi Unicode/NFKD, case folding, penghapusan URL, penghapusan karakter zero-width/bidi, dan perapian spasi; tidak dilakukan stemming atau normalisasi slang.",
            "Evaluasi utama dihitung pada data test yang tidak pernah digunakan saat training maupun pemilihan threshold.",
            "Aplikasi web hanya melakukan inference dari model tersimpan (tidak menjalankan training ulang) dan berjalan pada CPU tanpa ketergantungan layanan eksternal.",
        ],
    )

    L.h2(story, "1.5 Manfaat Penelitian")
    L.h3(story, "1.5.1 Manfaat Teoretis")
    L.p(
        story,
        "Penelitian ini memberikan gambaran empiris mengenai penerapan transfer learning IndoBERT "
        "pada tugas deteksi promosi judi online di teks media sosial berbahasa Indonesia, "
        "termasuk pengaruh bobot kelas, pemilihan checkpoint, dan threshold tuning terhadap "
        "keseimbangan precision–recall kelas minoritas.",
    )
    L.h3(story, "1.5.2 Manfaat Praktis")
    L.bullets(
        story,
        [
            "Menyediakan pipeline yang dapat direproduksi untuk membangun model deteksi judol berbasis IndoBERT.",
            "Menyediakan aplikasi web yang memudahkan pemangku kepentingan memahami data, proses preprocessing, hasil evaluasi, dan mencoba prediksi teks baru secara langsung.",
            "Menjadi acuan bagi pengembangan sistem moderasi konten otomatis di platform media sosial atau komunitas daring.",
        ],
    )

    L.h2(story, "1.6 Sistematika Laporan")
    L.p(
        story,
        "Laporan ini disusun dalam tiga bab utama. Bab I memuat pendahuluan yang mencakup latar "
        "belakang, rumusan masalah, tujuan, batasan, manfaat, dan sistematika laporan. Bab II "
        "memaparkan perancangan sistem secara rinci mulai dari arsitektur, dataset, setiap tahap "
        "preprocessing, tokenisasi, pelatihan model, evaluasi, threshold tuning, hingga rancangan "
        "aplikasi web dan alur prediksi live. Bab III berisi kesimpulan dan saran pengembangan. "
        "Daftar pustaka dan lampiran ditempatkan di bagian akhir laporan.",
    )
    story.append(PageBreak())
