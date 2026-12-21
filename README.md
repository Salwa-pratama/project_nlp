# JudolGuard — Deteksi Promosi Judi Online (IndoBERT)

Aplikasi web **monolit** untuk mendeteksi promosi judi online (judol) pada komentar berbahasa Indonesia.
Model **IndoBERT (`indobenchmark/indobert-base-p1`) fine-tuned** sudah tersimpan — aplikasi **tidak melakukan training ulang**, hanya memuat model untuk inference.

- **Frontend:** Next.js 16 (App Router, TypeScript, static export) di folder `frontend/`
- **Backend:** Flask (Python) di `frontend/server/` — API + menyajikan hasil build Next.js sekaligus (satu server monolit)
- **Dev container:** `.devcontainer/` (Python 3.12 + Node 22, torch CPU-only)
- **Dataset:** `dataset/dataset.csv` (45.592 baris komentar YouTube; 0 = Normal, 1 = Judol)
- **Model tersimpan:** `model/model_indobert_judol/` (IndoBERT) dan `model/model_deteksi_judol.pkl` (baseline TF-IDF + Logistic Regression)

## Fitur Aplikasi

| Halaman | Isi |
|---|---|
| `/` Dashboard | Ringkasan proyek, metrik test, arsitektur model, distribusi kelas, split, threshold tuning, 12 tahap pipeline, contoh inference notebook |
| `/dataset` | Info dataset detail & EDA live dari CSV: missing value, duplikat, alur pembersihan, distribusi label sebelum/sesudah dedup, split stratified, histogram panjang teks, token terbanyak per kelas, explorer data (cari + filter + paginasi) |
| `/pipeline` | Konfigurasi training (hyperparameter, class weight), 12 tahap pipeline lengkap, **lab preprocessing interaktif** (normalisasi + tokenisasi WordPiece live), kurva loss, riwayat evaluasi tiap epoch, manifest artefak tersimpan |
| `/evaluasi` | Metrik test (accuracy, precision, recall, F1), confusion matrix, classification report, kurva validasi, threshold tuning |
| `/prediksi` | Prediksi teks judol live via IndoBERT (probabilitas, threshold 0.05–0.95, token WordPiece, latensi) + perbandingan baseline TF-IDF |

## Arsitektur Monolit

```
frontend/
├── app/                    # Halaman Next.js (static export -> frontend/out)
├── components/             # AppShell, chart SVG, komponen UI
├── lib/                    # API client, tipe, formatter
├── scripts/
│   ├── run_api.sh          # Jalankan Flask API (mode dev)
│   └── start_monolith.sh   # Jalankan Flask monolit (API + frontend out/)
├── server/
│   ├── app.py              # Flask: REST API + static serving frontend/out
│   ├── model_service.py    # Load IndoBERT + baseline, preprocessing, inference
│   ├── dataset_store.py    # Statistik & explorer dataset (cache in-memory)
│   ├── artifacts.py        # Load artefak pipeline
│   └── pipeline_artifacts.json  # Hasil training dari notebook (metrik, config, dll)
├── next.config.mjs
└── package.json
```

- **Mode produksi / monolit:** `npm run build` menghasilkan `frontend/out`; Flask menyajikan `/` (frontend) dan `/api/*` dari satu port **8000**.
- **Mode dev:** `next dev` di port **3000** mem-proxy `/api/*` ke Flask di port **5000** (lihat `rewrites` pada `next.config.mjs`).

### REST API (Flask)

| Method | Endpoint | Fungsi |
|---|---|---|
| GET | `/api/health` | Status server, model, device, versi |
| GET | `/api/overview` | Ringkasan lengkap untuk dashboard |
| GET | `/api/dataset` | Statistik dataset, EDA, split, sampel |
| GET | `/api/dataset/samples?label=&q=&offset=&limit=` | Explorer data unik |
| GET | `/api/pipeline` | Artefak pipeline training + metrik |
| POST | `/api/preprocess` | `{ "text": "..." }` → langkah normalisasi, hasil, token WordPiece |
| POST | `/api/predict` | `{ "text": "...", "threshold": 0.5 }` → probabilitas, label, baseline |

## Menjalankan Lokal (tanpa Docker)

Prasyarat: Python 3.12 + dependency (`requirements.txt`, termasuk Flask) dan Node.js ≥ 20.

```bash
# 1) Dependency Python (jika belum; .venv sudah ada di workspace ini)
.venv/bin/pip install -r requirements.txt

# 2) Dependency frontend
cd frontend
npm install

# 3A) Mode dev (hot reload) -> http://localhost:3000
npm run dev
#    (menjalankan Next.js :3000 + Flask :5000 sekaligus via concurrently)

# 3B) Mode monolit produksi -> http://localhost:8000
npm run start:monolith     # build Next.js lalu jalankan Flask monolit
#    atau jika sudah pernah build:
npm run serve
```

Catatan:
- Script `run_api.sh` / `start_monolith.sh` otomatis memilih `.venv/bin/python` (jika ada dan lengkap) atau `python3`.
- Port bisa diubah: `PORT=9000 npm run serve`.
- Model dimuat saat startup (`PRELOAD_MODEL=1` default) sehingga prediksi pertama langsung cepat (~100 ms di CPU).

## Menjalankan dengan Dev Container

1. Buka folder proyek di VS Code → **Dev Containers: Reopen in Container** (butuh Docker Desktop / Engine + ekstensi Dev Containers).
2. Container akan:
   - memasang Python 3.12 + Flask + PyTorch CPU + transformers (`/opt/venv`),
   - memasang Node 22,
   - menjalankan `npm install` dan `npm run build` otomatis (`postCreateCommand`).
3. Setelah selesai, dari terminal container:

```bash
cd frontend
npm run serve        # monolit: http://localhost:8000 (port sudah di-forward)
# atau
npm run dev          # dev: http://localhost:3000
```

> Folder `dataset/` dan `model/` ada di `.gitignore` repo, tetapi tetap terbaca di dalam devcontainer karena workspace di-bind mount. Pastikan ketiga artefak berikut ada di workspace:
> - `dataset/dataset.csv`
> - `model/model_indobert_judol/` (config.json, model.safetensors, tokenizer.json, tokenizer_config.json)
> - `model/model_deteksi_judol.pkl`

## Catatan Model & Pipeline

- **Model IndoBERT:** `BertForSequenceClassification`, 124.442.882 parameter, max token 128, 2 label (`Normal` / `Judol`).
- **Training:** 3 epoch, AdamW, lr 2e-5, weight decay 0.01, warmup 10%, CrossEntropy dengan class weight (0.5519 vs 5.3153), checkpoint terbaik berdasarkan val F1-macro (0.9870).
- **Evaluasi test:** accuracy 99.56%, precision Judol 98.42%, recall Judol 96.89%, F1 Judol 97.65%, F1-macro 98.71%.
- **Threshold:** 0.50 default (dipakai evaluasi test); 0.70 terbaik di validasi (bisa diatur di halaman Prediksi).
- Metrik training/evaluasi dibaca dari `frontend/server/pipeline_artifacts.json` (direkam dari `train/train_bert.ipynb`). Statistik dataset dan prediksi dihitung **live** oleh Flask.
