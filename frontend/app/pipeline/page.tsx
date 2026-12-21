"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { LineChart } from "@/components/Charts";
import { IconArrowRight, IconSpark } from "@/components/Icons";
import { ErrorBlock, LoadingBlock, PageHeader, SectionCard } from "@/components/ui";
import { apiGet, apiPost } from "@/lib/api";
import { formatBytes, formatDateTime, formatMetric, formatNumber, formatPercent } from "@/lib/format";
import type { PipelineResponse, PreprocessResponse } from "@/lib/types";

const LAB_DEFAULT =
  "Baru aja daftar di ✅ 𝗕𝗔𝗥𝗗𝗜𝟰𝗗 ✅. spin 10k dapet 5 scatter! Langsung ajak temen daftar.. https://link-gacor.xyz\u200b";

const LAB_PRESETS = [
  { name: "Font unicode + URL", text: LAB_DEFAULT },
  {
    name: "Komentar normal",
    text: "rrq the real badut njirr mainnya suram bgt, besok live jam berapa?",
  },
  {
    name: "Promosi judol",
    text: "Info link gacor hari ini bang, modal receh langsung wd maxwin!",
  },
];

export default function PipelinePage() {
  const [data, setData] = useState<PipelineResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  const load = useCallback(() => {
    setLoading(true);
    setError(null);
    apiGet<PipelineResponse>("/api/pipeline")
      .then(setData)
      .catch((e: Error) => setError(e.message))
      .finally(() => setLoading(false));
  }, []);

  useEffect(load, [load]);

  if (loading) return <LoadingBlock label="Memuat artefak pipeline training..." />;
  if (error || !data) return <ErrorBlock message={error || "Data tidak tersedia"} onRetry={load} />;

  const { config, raw_dataset, cleaning, split, class_weights, model, optimization, history } = data;

  return (
    <>
      <PageHeader
        eyebrow="Pipeline NLP • Train/train_bert.ipynb"
        title="Pipeline Training IndoBERT"
        description={
          <>
            Seluruh 12 tahap pemrosesan training dari dataset mentah hingga inference. Nilai metrik
            direkam dari notebook training (GPU) dan model akhir sudah tersimpan — aplikasi tidak
            menjalankan training ulang.
          </>
        }
        actions={
          <a href="#lab-preprocessing" className="btn btn-primary">
            <IconSpark width={17} height={17} /> Coba Lab Preprocessing
          </a>
        }
      />

      <div className="callout callout-info">
        <span className="callout-icon">
          <IconSpark width={17} height={17} />
        </span>
        <div>
          <strong>Artefak tersimpan:</strong> {data.meta.model_dir}{" "}
          • {model.model_loaded ? "sudah dimuat di memori" : "dimuat saat inference"} • device{" "}
          {(model.device || "cpu").toUpperCase()}. Data live dari CSV:{" "}
          {formatNumber(data.live.rows_loaded)} baris termuat → {formatNumber(data.live.rows_after_dedup)}{" "}
          unik.
        </div>
      </div>

      <SectionCard
        title="Konfigurasi Training"
        subtitle="Hyperparameter yang dipakai pada fine-tuning IndoBERT"
      >
        <div className="config-grid">
          <ConfigItem label="Base Model" value={String(config.MODEL_NAME)} wide />
          <ConfigItem label="SEED" value={String(config.SEED)} />
          <ConfigItem label="MAX_LEN" value={`${config.MAX_LEN} token`} />
          <ConfigItem label="BATCH_SIZE" value={String(config.BATCH_SIZE)} />
          <ConfigItem label="EPOCHS" value={String(config.EPOCHS)} />
          <ConfigItem label="Learning Rate" value={String(config.LR)} />
          <ConfigItem label="Weight Decay" value={String(config.WEIGHT_DECAY)} />
          <ConfigItem label="Warmup Ratio" value={formatPercent(Number(config.WARMUP_RATIO), 0)} />
          <ConfigItem label="Optimizer" value={String(optimization.optimizer)} />
          <ConfigItem label="Scheduler" value={String(optimization.scheduler)} />
          <ConfigItem label="Loss" value={String(optimization.loss)} wide />
          <ConfigItem label="Grad Clip" value={String(optimization.grad_clip)} />
          <ConfigItem label="Total Steps" value={formatNumber(Number(optimization.total_steps))} />
          <ConfigItem label="Warmup Steps" value={formatNumber(Number(optimization.warmup_steps))} />
        </div>

        <div className="weights-block">
          <h4 className="mini-heading">Class Weight (menangani imbalance)</h4>
          <div className="weights-row">
            <div className="weight-card normal">
              <span>Kelas 0 — Normal</span>
              <strong>{Number(class_weights["0"]).toFixed(4)}</strong>
              <div className="weight-track">
                <span style={{ width: `${(Number(class_weights["0"]) / Number(class_weights["1"])) * 100}%` }} />
              </div>
            </div>
            <div className="weight-card judol">
              <span>Kelas 1 — Judol</span>
              <strong>{Number(class_weights["1"]).toFixed(4)}</strong>
              <div className="weight-track">
                <span style={{ width: "100%" }} />
              </div>
            </div>
            <div className="weight-note">
              <strong>±{(Number(class_weights["1"]) / Number(class_weights["0"])).toFixed(1)}×</strong>
              <span>bobot loss lebih besar untuk kelas minoritas Judol</span>
            </div>
          </div>
        </div>
      </SectionCard>

      <SectionCard
        title="12 Tahap Pipeline End-to-End"
        subtitle="Urutan proses sesuai notebook training — termasuk deduplikasi anti-leakage"
      >
        <ol className="timeline">
          {data.pipeline_steps.map((step) => (
            <li key={step.id} className="timeline-item">
              <div className="timeline-marker">{String(step.id).padStart(2, "0")}</div>
              <div className="timeline-body">
                <div className="timeline-head">
                  <h3>{step.title}</h3>
                  <span className="badge badge-muted">{step.notebook_section}</span>
                </div>
                <p className="timeline-summary">{step.summary}</p>
                <p className="timeline-detail">{step.detail}</p>
              </div>
            </li>
          ))}
        </ol>
      </SectionCard>

      <PreprocessLab />

      <div className="grid-2">
        <SectionCard
          title="Kurva Loss Training"
          subtitle="Train loss vs validation loss selama 3 epoch"
        >
          <LineChart
            labels={history.map((h) => `Epoch ${h.epoch}`)}
            series={[
              {
                name: "Train loss",
                color: "#22d3a6",
                values: history.map((h) => h.train_loss),
              },
              {
                name: "Val loss",
                color: "#fbbf24",
                values: history.map((h) => h.val_loss),
              },
            ]}
            yMin={0}
            valueFormatter={(v) => v.toFixed(3)}
          />
          <p className="muted-text">
            Checkpoint terbaik dipilih dari <strong>val F1-macro</strong> tertinggi (epoch{" "}
            {data.training_summary.best_epoch}, F1-macro{" "}
            {formatMetric(data.training_summary.best_val_f1_macro)}).
          </p>
        </SectionCard>

        <SectionCard
          title="Riwayat Evaluasi per Epoch"
          subtitle="Metrik pada data validasi (3.420 baris)"
          right={
            <a href="/evaluasi/" className="link-more">
              Detail evaluasi <IconArrowRight width={14} height={14} />
            </a>
          }
        >
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Epoch</th>
                  <th>Train Loss</th>
                  <th>Val Loss</th>
                  <th>Val Acc</th>
                  <th>Prec Judol</th>
                  <th>Recall Judol</th>
                  <th>F1 Judol</th>
                  <th>F1 Macro</th>
                </tr>
              </thead>
              <tbody>
                {history.map((h) => (
                  <tr key={h.epoch} className={h.best_checkpoint ? "row-best" : ""}>
                    <td>
                      <strong>{h.epoch}</strong> {h.best_checkpoint ? "★" : ""}
                    </td>
                    <td>{formatMetric(h.train_loss)}</td>
                    <td>{formatMetric(h.val_loss)}</td>
                    <td>{formatMetric(h.val_accuracy)}</td>
                    <td>{formatMetric(h.val_precision_1)}</td>
                    <td>{formatMetric(h.val_recall_1)}</td>
                    <td>{formatMetric(h.val_f1_1)}</td>
                    <td>
                      <strong>{formatMetric(h.val_f1_macro)}</strong>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </SectionCard>
      </div>

      <SectionCard
        title="Artefak Tersimpan di Disk"
        subtitle="Model & tokenizer hasil training tidak diubah — hanya dimuat untuk inference"
      >
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>File</th>
                <th>Ukuran</th>
                <th>Status</th>
                <th>Terakhir diubah</th>
              </tr>
            </thead>
            <tbody>
              {data.artifacts.map((a) => (
                <tr key={a.path}>
                  <td>
                    <code>{a.path}</code>
                  </td>
                  <td>{formatBytes(a.size_bytes)}</td>
                  <td>
                    {a.exists ? (
                      <span className="badge badge-ok">Tersedia</span>
                    ) : (
                      <span className="badge badge-danger">Hilang</span>
                    )}
                  </td>
                  <td className="muted">{formatDateTime(a.modified)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="meta-row">
          <span>
            <strong>Dataset mentah:</strong> {formatNumber(raw_dataset.rows)} baris •{" "}
            {raw_dataset.columns.length} kolom • {formatNumber(raw_dataset.duplicate_texts)} duplikat
          </span>
          <span>
            <strong>Setelah dedup:</strong> {formatNumber(cleaning.rows_after_dedup)} unik •{" "}
            {formatNumber(cleaning.conflicting_texts)} label konflik •{" "}
            {formatPercent(cleaning.proportions_after_dedup["1"], 2)} judol
          </span>
          <span>
            <strong>Split:</strong> Train {formatNumber(split.train.total)} • Val{" "}
            {formatNumber(split.val.total)} • Test {formatNumber(split.test.total)}
          </span>
        </div>
      </SectionCard>
    </>
  );
}

function ConfigItem({ label, value, wide = false }: { label: string; value: string; wide?: boolean }) {
  return (
    <div className={`config-item ${wide ? "wide" : ""}`}>
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function PreprocessLab() {
  const [text, setText] = useState(LAB_DEFAULT);
  const [result, setResult] = useState<PreprocessResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const didInit = useRef(false);

  const run = useCallback(async (value: string) => {
    if (!value.trim()) {
      setError("Masukkan teks terlebih dahulu.");
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const res = await apiPost<PreprocessResponse>("/api/preprocess", { text: value });
      setResult(res);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!didInit.current) {
      didInit.current = true;
      void run(LAB_DEFAULT);
    }
  }, [run]);

  return (
    <SectionCard
      id="lab-preprocessing"
      title="Lab Preprocessing Interaktif"
      subtitle="Lihat langkah normalisasi teks & tokenisasi WordPiece IndoBERT secara live"
      className="lab-card"
    >
      <div className="lab-grid">
        <div>
          <div className="preset-row">
            {LAB_PRESETS.map((p) => (
              <button
                key={p.name}
                type="button"
                className="preset-btn"
                onClick={() => {
                  setText(p.text);
                  void run(p.text);
                }}
              >
                {p.name}
              </button>
            ))}
          </div>
          <textarea
            className="text-area"
            rows={6}
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="Tempel komentar untuk dilihat proses normalisasi & tokenisasinya..."
            maxLength={5000}
          />
          <div className="text-area-foot">
            <span>{formatNumber(text.length)} / 5.000 karakter</span>
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => void run(text)}
              disabled={loading || !text.trim()}
            >
              {loading ? "Memproses..." : "Proses Teks"}
            </button>
          </div>
          {error ? <p className="inline-error">{error}</p> : null}
        </div>

        <div className="lab-output">
          {result ? (
            <>
              <div className="lab-result-main">
                <span className="mini-caption">Hasil normalisasi (dipakai IndoBERT)</span>
                <p className="mono result-text">{result.normalized_text || "—"}</p>
                <div className="lab-lengths">
                  <span>{result.original_length} karakter asli</span>
                  <IconArrowRight width={13} height={13} />
                  <span>{result.normalized_length} karakter</span>
                </div>
              </div>
              <div className="lab-result-main">
                <span className="mini-caption">
                  Preprocessing baseline TF-IDF (pembanding)
                </span>
                <p className="mono result-text">{result.baseline_clean_text || "—"}</p>
              </div>
              <div>
                <span className="mini-caption">
                  Token WordPiece IndoBERT
                  {result.tokenization ? ` (${result.tokenization.token_count} token)` : ""}
                </span>
                {result.tokenization ? (
                  <div className="token-box">
                    {result.tokenization.tokens.length === 0 ? (
                      <span className="muted">Tidak ada token.</span>
                    ) : (
                      result.tokenization.tokens.map((tok, i) => (
                        <span key={`${tok}-${i}`} className="token-pill">
                          {tok}
                        </span>
                      ))
                    )}
                  </div>
                ) : (
                  <p className="muted">Tokenisasi tidak tersedia.</p>
                )}
                {result.tokenization?.truncated ? (
                  <p className="inline-warn">
                    Teks melebihi 126 token — akan dipotong pada max_length 128 saat inference.
                  </p>
                ) : null}
              </div>
            </>
          ) : (
            <p className="muted">Menjalankan contoh preprocessing...</p>
          )}
        </div>
      </div>

      {result ? (
        <div className="preprocess-steps">
          {result.steps.map((step) => (
            <div key={step.key} className="preprocess-step">
              <div className="preprocess-step-head">
                <span className="step-pip" />
                <strong>{step.title}</strong>
              </div>
              <small>{step.description}</small>
              <code>{step.result || "(kosong)"}</code>
            </div>
          ))}
        </div>
      ) : null}
    </SectionCard>
  );
}
