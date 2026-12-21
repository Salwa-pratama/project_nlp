"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { IconAlert, IconCheck, IconRefresh, IconShield, IconSpark } from "@/components/Icons";
import { PageHeader, LabelChip, SectionCard } from "@/components/ui";
import { apiGet, apiPost } from "@/lib/api";
import { formatNumber, formatPercent } from "@/lib/format";
import type { PipelineResponse, PredictResponse } from "@/lib/types";

const FALLBACK_EXAMPLES = [
  "rrq the real badut njirr mainnya suram bgt",
  "Baru aja daftar di BARDI4D spin 10k dapet 5 scater gacor parah",
  "Info link gacor hari ini bang, modal receh langsung wd",
  "Bang besok live jam berapa lagi?",
  "ihuy profit nih aku ,  langsung cuan",
  "⭐ A L E X I S 1 7 ⭐ solusi paling pas buat yang galau!",
  "mau maxwin hari ini? deposit 20rb aja di situs slot gacor terpercaya",
  "keren bang penjelasannya, makasih ya",
];

export default function PrediksiPage() {
  const [examples, setExamples] = useState<string[]>(FALLBACK_EXAMPLES);
  const [text, setText] = useState("");
  const [threshold, setThreshold] = useState(0.5);
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const initRef = useRef(false);

  const runPredict = useCallback(async (value: string, thr: number) => {
    if (!value.trim()) {
      setError("Teks tidak boleh kosong. Masukkan komentar terlebih dahulu.");
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const res = await apiPost<PredictResponse>("/api/predict", {
        text: value,
        threshold: thr,
      });
      setResult(res);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (initRef.current) return;
    initRef.current = true;

    apiGet<PipelineResponse>("/api/pipeline")
      .then((res) => {
        if (res.prediction_examples?.length) setExamples(res.prediction_examples);
      })
      .catch(() => {
        /* pakai fallback contoh */
      });

    const params = new URLSearchParams(window.location.search);
    const prefill = params.get("text");
    if (prefill) {
      setText(prefill);
      void runPredict(prefill, 0.5);
    }
  }, [runPredict]);

  const thresholdChanged = result !== null && Math.abs(result.threshold - threshold) > 0.001;

  return (
    <>
      <PageHeader
        eyebrow="Inference Live • Model Tersimpan"
        title="Prediksi Teks Judol"
        description={
          <>
            Tempel komentar apa pun untuk dideteksi sebagai <strong>Promosi Judol</strong> atau{" "}
            <strong>Normal</strong>. Backend Flask melakukan normalisasi teks, tokenisasi WordPiece,
            lalu inference IndoBERT dari artefak tersimpan — <strong>tanpa training ulang</strong>.
          </>
        }
      />

      <div className="predict-grid">
        <SectionCard
          title="Masukkan Teks Komentar"
          subtitle="Bahasa Indonesia • maksimal 5.000 karakter • Ctrl+Enter untuk prediksi"
        >
          <textarea
            className="text-area predict-area"
            rows={7}
            value={text}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => {
              if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
                e.preventDefault();
                void runPredict(text, threshold);
              }
            }}
            placeholder="Contoh: Baru aja daftar di BARDI4D spin 10k dapet 5 scatter! Langsung ajak temen daftar.."
            maxLength={5000}
            aria-label="Teks komentar yang akan diprediksi"
          />
          <div className="text-area-foot">
            <span>{formatNumber(text.length)} / 5.000 karakter</span>
            <div className="text-area-actions">
              {text ? (
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  onClick={() => {
                    setText("");
                    setResult(null);
                    setError(null);
                  }}
                >
                  Bersihkan
                </button>
              ) : null}
              <button
                type="button"
                className="btn btn-primary"
                onClick={() => void runPredict(text, threshold)}
                disabled={loading || !text.trim()}
              >
                {loading ? (
                  <>
                    <span className="btn-spinner" /> Menganalisis...
                  </>
                ) : (
                  <>
                    <IconSpark width={17} height={17} /> Deteksi Sekarang
                  </>
                )}
              </button>
            </div>
          </div>

          <div className="threshold-box">
            <div className="threshold-head">
              <div>
                <strong>Threshold probabilitas Judol</strong>
                <p>
                  Teks dianggap Judol jika probabilitas ≥ threshold. Default 0.50; threshold 0.70
                  memberi F1 kelas Judol tertinggi di data validasi.
                </p>
              </div>
              <span className="threshold-value">{threshold.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0.05}
              max={0.95}
              step={0.05}
              value={threshold}
              onChange={(e) => setThreshold(Number(e.target.value))}
              className="range-input"
              aria-label="Threshold probabilitas Judol"
            />
            <div className="threshold-presets">
              <button
                type="button"
                className={`preset-btn ${threshold === 0.5 ? "active" : ""}`}
                onClick={() => setThreshold(0.5)}
              >
                0.50 — Default test
              </button>
              <button
                type="button"
                className={`preset-btn ${threshold === 0.7 ? "active" : ""}`}
                onClick={() => setThreshold(0.7)}
              >
                0.70 — Terbaik validasi
              </button>
              <span className="range-bounds">rentang 0.05 – 0.95</span>
            </div>
            {thresholdChanged ? (
              <p className="inline-warn">
                Threshold berubah ke {threshold.toFixed(2)}. Klik <strong>Deteksi Sekarang</strong>{" "}
                untuk menerapkan pada hasil prediksi.
              </p>
            ) : null}
          </div>

          <div className="examples-block">
            <span className="mini-caption">Contoh cepat — klik untuk mengisi & memprediksi</span>
            <div className="example-chips">
              {examples.map((ex) => (
                <button
                  key={ex}
                  type="button"
                  className="example-chip"
                  onClick={() => {
                    setText(ex);
                    setThreshold(0.5);
                    void runPredict(ex, 0.5);
                  }}
                >
                  {ex}
                </button>
              ))}
            </div>
          </div>

          {error ? (
            <div className="inline-error-box" role="alert">
              <IconAlert width={18} height={18} />
              <div>
                <strong>Gagal memproses permintaan</strong>
                <p>{error}</p>
              </div>
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={() => void runPredict(text, threshold)}
              >
                <IconRefresh width={14} height={14} /> Coba lagi
              </button>
            </div>
          ) : null}
        </SectionCard>

        <div className="result-col" aria-live="polite">
          {loading && !result ? (
            <div className="card result-empty">
              <div className="spinner" />
              <h3>Menjalankan inference...</h3>
              <p>Model IndoBERT sedang menganalisis teks Anda di backend Flask.</p>
            </div>
          ) : !result ? (
            <div className="card result-empty">
              <span className="empty-icon">
                <IconShield width={34} height={34} />
              </span>
              <h3>Hasil prediksi akan muncul di sini</h3>
              <p>
                Tulis komentar di sebelah kiri lalu tekan <strong>Deteksi Sekarang</strong>. Anda juga
                bisa memilih contoh cepat untuk melihat probabilitas Judol, token WordPiece, dan
                perbandingan dengan baseline TF-IDF.
              </p>
              <div className="empty-points">
                <span>
                  <IconCheck width={15} height={15} /> Normalisasi NFKD + hapus URL/zero-width
                </span>
                <span>
                  <IconCheck width={15} height={15} /> Tokenisasi WordPiece max 128 token
                </span>
                <span>
                  <IconCheck width={15} height={15} /> Softmax 2 kelas: Normal vs Judol
                </span>
              </div>
            </div>
          ) : (
            <div className={`result-stack ${loading ? "is-loading" : ""}`}>
              <section className={`verdict-card ${result.prediction.is_judol ? "judol" : "normal"}`}>
                <div className="verdict-main">
                  <span className="verdict-icon">
                    {result.prediction.is_judol ? (
                      <IconAlert width={30} height={30} />
                    ) : (
                      <IconShield width={30} height={30} />
                    )}
                  </span>
                  <div>
                    <span className="verdict-eyebrow">Hasil Prediksi IndoBERT</span>
                    <h2>{result.prediction.is_judol ? "Terindikasi Promosi Judol" : "Teks Normal"}</h2>
                    <p>
                      {result.prediction.is_judol
                        ? "Model mendeteksi pola promosi judi online pada teks ini."
                        : "Model tidak menemukan pola promosi judi online yang signifikan."}
                    </p>
                    <div className="verdict-tags">
                      <LabelChip label={result.prediction.label} />
                      <span className="verdict-tag">
                        Keyakinan {formatPercent(result.prediction.confidence)}
                      </span>
                      <span className="verdict-tag">threshold {result.threshold.toFixed(2)}</span>
                    </div>
                  </div>
                </div>
                <div
                  className="prob-ring"
                  style={
                    {
                      "--p": `${(result.prediction.prob_judol * 100).toFixed(2)}%`,
                    } as React.CSSProperties
                  }
                >
                  <div className="prob-ring-inner">
                    <strong>{formatPercent(result.prediction.prob_judol, 1)}</strong>
                    <span>prob. judol</span>
                  </div>
                </div>
              </section>

              <SectionCard
                title="Probabilitas Kelas"
                subtitle="Output softmax layer klasifikasi (2 label)"
                right={<span className="badge badge-muted">Δt {result.threshold.toFixed(2)}</span>}
              >
                <ProbBar
                  label="Normal (0)"
                  value={result.prediction.prob_normal}
                  color="#60a5fa"
                  predicted={result.prediction.label === 0}
                />
                <ProbBar
                  label="Judol (1)"
                  value={result.prediction.prob_judol}
                  color="#ff5c7a"
                  predicted={result.prediction.label === 1}
                  threshold={result.threshold}
                />
                <div className="meta-row result-meta">
                  <span>
                    <strong>Model:</strong> {result.model.name}
                  </span>
                  <span>
                    <strong>Device:</strong> {result.model.device.toUpperCase()}
                  </span>
                  <span>
                    <strong>Token:</strong> {result.token_count}
                    {result.truncated ? ` (dipotong ke ${result.max_length})` : ""}
                  </span>
                  <span>
                    <strong>Latensi:</strong> {result.latency_ms.toFixed(0)} ms
                  </span>
                </div>
              </SectionCard>

              <SectionCard
                title="Teks Ternormalisasi & Token"
                subtitle="Teks yang benar-benar masuk ke IndoBERT setelah preprocessing"
              >
                <p className="mono result-normalized">{result.normalized_text}</p>
                <div className="token-box">
                  {result.tokens.length === 0 ? (
                    <span className="muted">Tidak ada token.</span>
                  ) : (
                    result.tokens.map((tok, i) => (
                      <span
                        key={`${tok}-${i}`}
                        className={`token-pill ${tok.startsWith("##") ? "subword" : ""}`}
                      >
                        {tok}
                      </span>
                    ))
                  )}
                </div>
                <p className="muted-text">
                  Token berawalan <code>##</code> adalah subword WordPiece. Teks asli (sebelum
                  normalisasi) tetap ditampilkan di kolom input.
                </p>
              </SectionCard>

              <SectionCard
                title="Perbandingan Baseline"
                subtitle="Model TF-IDF + Logistic Regression (model/model_deteksi_judol.pkl)"
                right={
                  result.baseline.available && result.baseline.agrees_with_bert !== undefined ? (
                    <span
                      className={`badge ${
                        result.baseline.agrees_with_bert ? "badge-ok" : "badge-warn"
                      }`}
                    >
                      {result.baseline.agrees_with_bert
                        ? "Sepakat dengan IndoBERT"
                        : "Berbeda dengan IndoBERT"}
                    </span>
                  ) : undefined
                }
              >
                {result.baseline.available ? (
                  <div className="baseline-box">
                    <div className="baseline-head">
                      <div>
                        <span className="mini-caption">{result.baseline.model}</span>
                        <div className="baseline-verdict">
                          <LabelChip label={result.baseline.label ?? 0} small />
                          <strong>p(judol) = {formatPercent(result.baseline.prob_judol)}</strong>
                        </div>
                      </div>
                      <div className="baseline-bars">
                        <div>
                          <span>Normal</span>
                          <div className="bar-track">
                            <span
                              style={{
                                width: `${(result.baseline.prob_normal ?? 0) * 100}%`,
                                background: "#60a5fa",
                              }}
                            />
                          </div>
                        </div>
                        <div>
                          <span>Judol</span>
                          <div className="bar-track">
                            <span
                              style={{
                                width: `${(result.baseline.prob_judol ?? 0) * 100}%`,
                                background: "#ff5c7a",
                              }}
                            />
                          </div>
                        </div>
                      </div>
                    </div>
                    <p className="muted-text" style={{ marginTop: 12, marginBottom: 0 }}>
                      <strong>Input baseline:</strong>{" "}
                      <span className="mono">{result.baseline.cleaned_text || "—"}</span>
                    </p>
                  </div>
                ) : (
                  <p className="muted-text">
                    Baseline tidak tersedia{result.baseline.error ? `: ${result.baseline.error}` : "."}
                  </p>
                )}
              </SectionCard>

              <p className="predict-footnote">
                Inference memakai model tersimpan <code>model/model_indobert_judol</code> — tidak ada
                proses training ulang. Hasil prediksi bersifat probabilistik dan sebaiknya dipakai
                sebagai alat bantu moderasi.
              </p>
            </div>
          )}
        </div>
      </div>
    </>
  );
}

function ProbBar({
  label,
  value,
  color,
  predicted,
  threshold,
}: {
  label: string;
  value: number;
  color: string;
  predicted: boolean;
  threshold?: number;
}) {
  return (
    <div className={`prob-row ${predicted ? "predicted" : ""}`}>
      <div className="prob-row-head">
        <span>
          {label} {predicted ? <em className="pred-tag">prediksi</em> : null}
        </span>
        <strong>{formatPercent(value)}</strong>
      </div>
      <div className="prob-track">
        <span className="prob-fill" style={{ width: `${value * 100}%`, background: color }} />
        {threshold !== undefined ? (
          <span
            className="prob-threshold"
            style={{ left: `${threshold * 100}%` }}
            title={`Threshold ${threshold.toFixed(2)}`}
          />
        ) : null}
      </div>
    </div>
  );
}
