"use client";

import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import { LineChart } from "@/components/Charts";
import { IconArrowRight, IconSpark } from "@/components/Icons";
import { ErrorBlock, LabelChip, LoadingBlock, PageHeader, SectionCard, StatCard } from "@/components/ui";
import { apiGet } from "@/lib/api";
import { formatMetric, formatNumber, formatPercent } from "@/lib/format";
import type { PipelineResponse } from "@/lib/types";

export default function EvaluasiPage() {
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

  if (loading) return <LoadingBlock label="Memuat hasil evaluasi model..." />;
  if (error || !data) return <ErrorBlock message={error || "Data tidak tersedia"} onRetry={load} />;

  const { test_metrics: m, confusion_matrix: cm, classification_report: report, threshold_tuning: tuning } = data;
  const history = data.history;
  const bestRow = tuning.rows.find((r) => r.threshold === tuning.best_threshold);

  return (
    <>
      <PageHeader
        eyebrow="Hasil Evaluasi • Data Test"
        title="Evaluasi Model IndoBERT"
        description={
          <>
            Evaluasi final pada <strong>{formatNumber(cm.tn + cm.fp + cm.fn + cm.tp)} data test</strong>{" "}
            yang tidak pernah dilihat model (stratified split, bebas duplikat). Threshold default 0.50.
          </>
        }
        actions={
          <Link href="/prediksi/" className="btn btn-primary">
            <IconSpark width={17} height={17} /> Coba Prediksi
          </Link>
        }
      />

      <div className="stats-grid stats-grid-3">
        <StatCard label="Accuracy" value={formatPercent(m.accuracy)} accent="accent" hint={`Test loss ${formatMetric(m.loss)}`} />
        <StatCard label="Precision Judol" value={formatPercent(m.precision_1)} accent="danger" hint="Dari yang diprediksi Judol, benar Judol" />
        <StatCard label="Recall Judol" value={formatPercent(m.recall_1)} accent="blue" hint="Dari Judol aktual, berhasil tertangkap" />
        <StatCard label="F1 Judol" value={formatPercent(m.f1_1)} accent="violet" hint="Harmonic mean precision & recall kelas 1" />
        <StatCard label="F1 Macro" value={formatPercent(m.f1_macro)} accent="accent" hint="Rata-rata F1 kelas Normal & Judol" />
        <StatCard label="Val F1 Macro Terbaik" value={formatPercent(data.training_summary.best_val_f1_macro)} accent="amber" hint={`Epoch ${data.training_summary.best_epoch} (checkpoint dipilih)`} />
      </div>

      <div className="grid-2">
        <SectionCard
          title="Confusion Matrix — Data Test"
          subtitle="Baris = label aktual, kolom = prediksi model"
          right={<span className="badge badge-ok">Akurasi {formatPercent(m.accuracy)}</span>}
        >
          <div className="cm-wrap">
            <div className="cm-axis-top">
              <span />
              <span>Prediksi Normal</span>
              <span>Prediksi Judol</span>
            </div>
            <div className="cm-axis-row">
              <span>Normal</span>
              <div className="cm-box ok">
                <small>TN</small>
                <strong>{formatNumber(cm.tn)}</strong>
                <em>{formatPercent(cm.tn / (cm.tn + cm.fp), 2)}</em>
              </div>
              <div className="cm-box warn">
                <small>FP</small>
                <strong>{formatNumber(cm.fp)}</strong>
                <em>False Positive</em>
              </div>
            </div>
            <div className="cm-axis-row">
              <span>Judol</span>
              <div className="cm-box danger">
                <small>FN</small>
                <strong>{formatNumber(cm.fn)}</strong>
                <em>False Negative</em>
              </div>
              <div className="cm-box ok">
                <small>TP</small>
                <strong>{formatNumber(cm.tp)}</strong>
                <em>{formatPercent(cm.tp / (cm.tp + cm.fn), 2)}</em>
              </div>
            </div>
          </div>
          <p className="muted-text">
            Hanya {formatNumber(cm.fp + cm.fn)} dari {formatNumber(cm.tn + cm.fp + cm.fn + cm.tp)} data
            test yang salah klasifikasi. False Negative ({cm.fn}) lebih kecil dari True Positive ({cm.tp}).
          </p>
        </SectionCard>

        <SectionCard
          title="Classification Report"
          subtitle="Precision, recall, F1-score per kelas pada data test"
        >
          <div className="table-wrap">
            <table className="data-table report-table">
              <thead>
                <tr>
                  <th>Kelas</th>
                  <th>Precision</th>
                  <th>Recall</th>
                  <th>F1-Score</th>
                  <th>Support</th>
                </tr>
              </thead>
              <tbody>
                {report.map((row) => {
                  const isAvg = ["accuracy", "macro avg", "weighted avg"].includes(row.label);
                  return (
                    <tr key={row.label} className={isAvg ? "row-avg" : ""}>
                      <td>
                        {row.label === "Normal (0)" ? (
                          <LabelChip label={0} small />
                        ) : row.label === "Judol (1)" ? (
                          <LabelChip label={1} small />
                        ) : (
                          <strong>{row.label}</strong>
                        )}
                      </td>
                      <td>{row.precision === null ? "—" : formatMetric(row.precision)}</td>
                      <td>{row.recall === null ? "—" : formatMetric(row.recall)}</td>
                      <td>
                        <strong>{formatMetric(row.f1_score)}</strong>
                      </td>
                      <td>{formatNumber(row.support)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <p className="muted-text">
            Support Normal {formatNumber(report[0]?.support)} dan Judol {formatNumber(report[1]?.support)}{" "}
            sesuai split test stratified (90,59% : 9,41%).
          </p>
        </SectionCard>
      </div>

      <div className="grid-2">
        <SectionCard
          title="Perkembangan Metrik Validasi"
          subtitle="F1-macro, accuracy, dan F1 Judol tiap epoch pada data validasi"
        >
          <LineChart
            labels={history.map((h) => `Epoch ${h.epoch}`)}
            series={[
              {
                name: "Val F1-macro",
                color: "#22d3a6",
                values: history.map((h) => h.val_f1_macro),
              },
              {
                name: "Val Accuracy",
                color: "#60a5fa",
                values: history.map((h) => h.val_accuracy),
              },
              {
                name: "Val F1 Judol",
                color: "#ff5c7a",
                values: history.map((h) => h.val_f1_1),
              },
            ]}
            valueFormatter={(v) => v.toFixed(3)}
          />
          <p className="muted-text">
            Epoch {data.training_summary.best_epoch} dipilih sebagai checkpoint terbaik berdasarkan
            F1-macro validasi tertinggi ({formatMetric(data.training_summary.best_val_f1_macro)}).
          </p>
        </SectionCard>

        <SectionCard
          title="Loss Training vs Validasi"
          subtitle="Loss validasi terendah menjadi indikator generalisasi"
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
                name: "Validation loss",
                color: "#fbbf24",
                values: history.map((h) => h.val_loss),
              },
            ]}
            yMin={0}
            valueFormatter={(v) => v.toFixed(3)}
          />
          <div className="mini-stats-row">
            {history.map((h) => (
              <div key={h.epoch}>
                <span>Epoch {h.epoch} train loss</span>
                <strong>{formatMetric(h.train_loss)}</strong>
              </div>
            ))}
          </div>
        </SectionCard>
      </div>

      <SectionCard
        title="Threshold Tuning pada Data Validasi"
        subtitle={tuning.metric}
        right={<span className="badge badge-warn">Threshold terbaik = {tuning.best_threshold.toFixed(2)}</span>}
      >
        <div className="grid-2 grid-tight">
          <div>
            <LineChart
              labels={tuning.rows.map((r) => r.threshold.toFixed(2))}
              series={[
                {
                  name: "Precision Judol",
                  color: "#60a5fa",
                  values: tuning.rows.map((r) => r.precision_1),
                },
                {
                  name: "Recall Judol",
                  color: "#ff5c7a",
                  values: tuning.rows.map((r) => r.recall_1),
                },
                {
                  name: "F1 Judol",
                  color: "#22d3a6",
                  values: tuning.rows.map((r) => r.f1_1),
                },
              ]}
              yMin={0.94}
              yMax={1}
              valueFormatter={(v) => v.toFixed(3)}
            />
          </div>
          <div>
            <div className="threshold-highlight compact">
              <div>
                <span>Threshold terbaik (val)</span>
                <strong>{tuning.best_threshold.toFixed(2)}</strong>
              </div>
              <div>
                <span>Precision Judol</span>
                <strong>{formatPercent(bestRow?.precision_1)}</strong>
              </div>
              <div>
                <span>Recall Judol</span>
                <strong>{formatPercent(bestRow?.recall_1)}</strong>
              </div>
              <div>
                <span>F1 Judol</span>
                <strong>{formatPercent(bestRow?.f1_1)}</strong>
              </div>
            </div>
            <p className="muted-text">
              Threshold dicari hanya pada data <strong>validasi</strong> (bukan test) untuk menghindari
              bias evaluasi. Pada halaman Prediksi, threshold dapat diatur 0.05–0.95; default 0.50.
            </p>
            <div className="table-wrap">
              <table className="data-table compact-table">
                <thead>
                  <tr>
                    <th>Threshold</th>
                    <th>Precision</th>
                    <th>Recall</th>
                    <th>F1 Judol</th>
                  </tr>
                </thead>
                <tbody>
                  {tuning.rows.map((r) => (
                    <tr key={r.threshold} className={r.threshold === tuning.best_threshold ? "row-best" : ""}>
                      <td>{r.threshold.toFixed(2)}</td>
                      <td>{r.precision_1.toFixed(4)}</td>
                      <td>{r.recall_1.toFixed(4)}</td>
                      <td>
                        <strong>{r.f1_1.toFixed(4)}</strong>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </SectionCard>

      <SectionCard
        title="Contoh Prediksi dari Notebook"
        subtitle="Komentar uji yang dijalankan pada sel terakhir train_bert.ipynb"
        right={
          <Link href="/prediksi/" className="link-more">
            Uji teks baru <IconArrowRight width={14} height={14} />
          </Link>
        }
      >
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Komentar uji</th>
                <th>Prob. Judol</th>
                <th>Prediksi</th>
              </tr>
            </thead>
            <tbody>
              {data.notebook_examples.map((ex) => (
                <tr key={ex.text}>
                  <td>{ex.text}</td>
                  <td className="mono">{ex.prob_judol.toFixed(3)}</td>
                  <td>
                    <LabelChip label={ex.prediction} small />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </SectionCard>
    </>
  );
}
