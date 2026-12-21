"use client";

import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import { DonutChart, Legend } from "@/components/Charts";
import { IconAlert, IconArrowRight, IconCheck, IconSpark } from "@/components/Icons";
import { ErrorBlock, LabelChip, LoadingBlock, PageHeader, SectionCard, StatCard } from "@/components/ui";
import { apiGet } from "@/lib/api";
import { formatBytes, formatMetric, formatNumber, formatPercent } from "@/lib/format";
import type { OverviewResponse } from "@/lib/types";

const COLORS = { normal: "#60a5fa", judol: "#ff5c7a", accent: "#22d3a6" };

export default function DashboardPage() {
  const [data, setData] = useState<OverviewResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  const load = useCallback(() => {
    setLoading(true);
    setError(null);
    apiGet<OverviewResponse>("/api/overview")
      .then(setData)
      .catch((e: Error) => setError(e.message))
      .finally(() => setLoading(false));
  }, []);

  useEffect(load, [load]);

  if (loading) return <LoadingBlock label="Memuat ringkasan proyek..." />;
  if (error || !data) return <ErrorBlock message={error || "Data tidak tersedia"} onRetry={load} />;

  const { meta, model, dataset, test_metrics: test, training_summary, threshold_tuning, history } = data;
  const rawAfter = dataset.cleaning.label_counts_after_dedup;
  const rawSegments = [
    { label: "Normal (0)", value: data.dataset.raw.label_counts["0"], color: COLORS.normal },
    { label: "Judol (1)", value: data.dataset.raw.label_counts["1"], color: COLORS.judol },
  ];
  const cleanSegments = [
    { label: "Normal (0)", value: rawAfter["0"], color: COLORS.normal },
    { label: "Judol (1)", value: rawAfter["1"], color: COLORS.judol },
  ];
  const bestVal = training_summary.best_val_f1_macro;

  return (
    <>
      <PageHeader
        eyebrow="NLP Ujian • IndoBERT Fine-Tuning"
        title="Deteksi Promosi Judi Online"
        description={
          <>
            {meta.subtitle}. Model <strong>{meta.base_model}</strong> sudah ditraining dan tersimpan —
            aplikasi ini menyajikan seluruh pipeline, informasi dataset, evaluasi, hingga prediksi teks
            secara live tanpa training ulang.
          </>
        }
        actions={
          <>
            <Link href="/prediksi/" className="btn btn-primary">
              <IconSpark width={17} height={17} /> Coba Prediksi Teks
            </Link>
            <Link href="/pipeline/" className="btn btn-ghost">
              Lihat Pipeline <IconArrowRight width={16} height={16} />
            </Link>
          </>
        }
      />

      <div className="callout callout-ok">
        <span className="callout-icon">
          <IconCheck width={17} height={17} />
        </span>
        <div>
          <strong>Model siap dipakai — tidak perlu training ulang.</strong>{" "}
          Inference live memakai artefak tersimpan
          <code> model/model_indobert_judol</code> ({model.model_loaded ? "sudah dimuat" : "dimuat on-demand"}
          , device {model.device?.toUpperCase()}). Baseline TF-IDF + Logistic Regression juga tersedia
          sebagai pembanding.
        </div>
      </div>

      <div className="stats-grid">
        <StatCard
          label="Test Accuracy"
          value={formatPercent(test.accuracy)}
          accent="accent"
          hint={`${formatNumber(dataset.split.test.total)} data test • ${formatNumber(dataset.split.test.judol)} judol`}
        />
        <StatCard
          label="F1 Macro"
          value={formatPercent(test.f1_macro)}
          accent="blue"
          hint={`Val terbaik ${formatPercent(bestVal)} (epoch ${training_summary.best_epoch})`}
        />
        <StatCard
          label="F1 Kelas Judol"
          value={formatPercent(test.f1_1)}
          accent="danger"
          hint={`Precision ${formatPercent(test.precision_1)} • Recall ${formatPercent(test.recall_1)}`}
        />
        <StatCard
          label="Dataset Unik"
          value={formatNumber(dataset.cleaning.rows_after_dedup)}
          accent="violet"
          hint={`Dari ${formatNumber(dataset.raw.rows)} baris mentah • ${formatNumber(dataset.cleaning.removed_rows)} duplikat/konflik dibuang`}
        />
      </div>

      <div className="grid-2">
        <SectionCard
          title="Arsitektur & Model Tersimpan"
          subtitle="BertForSequenceClassification — full fine-tuning 3 epoch"
          right={<span className="badge badge-ok">Tersimpan</span>}
        >
          <div className="spec-grid">
            <Spec label="Base model" value={meta.base_model} />
            <Spec label="Arsitektur" value={model.architecture || "BertForSequenceClassification"} />
            <Spec label="Total parameter" value={`${formatNumber((model.total_parameters || 124442882) / 1_000_000, 1)} Jt`} />
            <Spec label="Hidden size" value={formatNumber(model.hidden_size ?? 768)} />
            <Spec label="Lapisan Transformer" value={`${model.num_hidden_layers ?? 12} layer`} />
            <Spec label="Attention heads" value={`${model.num_attention_heads ?? 12} head`} />
            <Spec label="Vocab size" value={formatNumber(model.vocab_size ?? 50000)} />
            <Spec label="Max token" value={`${data.config.MAX_LEN} token`} />
            <Spec label="Kelas" value="2 — Normal (0) / Judol (1)" />
            <Spec label="Device inference" value={(model.device || "cpu").toUpperCase()} />
          </div>
          <div className="artifact-mini">
            {data.artifacts.slice(0, 4).map((a) => (
              <div key={a.path} className="artifact-mini-row">
                <code>{a.path}</code>
                <span>{a.exists ? formatBytes(a.size_bytes) : "tidak ada"}</span>
              </div>
            ))}
          </div>
        </SectionCard>

        <SectionCard
          title="Distribusi Kelas Dataset"
          subtitle="Deduplikasi krusial: kelas Judol punya banyak teks duplikat"
        >
          <div className="donuts-row">
            <div className="donut-col">
              <span className="mini-caption">Sebelum dedup</span>
              <DonutChart
                segments={rawSegments}
                size={150}
                thickness={20}
                centerTitle="baris"
                centerValue={formatNumber(dataset.raw.rows)}
              />
              <span className="mini-caption">
                {formatPercent(dataset.raw.label_counts["1"] / dataset.raw.rows, 1)} judol
              </span>
            </div>
            <div className="donut-col">
              <span className="mini-caption">Setelah dedup</span>
              <DonutChart
                segments={cleanSegments}
                size={150}
                thickness={20}
                centerTitle="unik"
                centerValue={formatNumber(dataset.cleaning.rows_after_dedup)}
              />
              <span className="mini-caption">
                {formatPercent(cleanSegments[1].value / dataset.cleaning.rows_after_dedup, 1)} judol
              </span>
            </div>
          </div>
          <Legend
            segments={[
              { label: "Normal unik", value: rawAfter["0"], color: COLORS.normal },
              { label: "Judol unik", value: rawAfter["1"], color: COLORS.judol },
            ]}
          />
          <div className="note-inline">
            <IconAlert width={15} height={15} />
            11.000 teks duplikat & {dataset.cleaning.conflicting_texts} label konflik dibersihkan —
            mencegah data leakage antar split.
          </div>
        </SectionCard>
      </div>

      <div className="grid-2">
        <SectionCard
          title="Ringkasan Split & Training"
          subtitle={`${dataset.split.strategy} • ${data.optimization.optimizer}, lr ${data.config.LR}, ${data.config.EPOCHS} epoch`}
          right={
            <Link href="/evaluasi/" className="link-more">
              Evaluasi lengkap <IconArrowRight width={14} height={14} />
            </Link>
          }
        >
          <div className="split-bars">
            {(
              [
                ["Train", dataset.split.train, "#22d3a6"],
                ["Validasi", dataset.split.val, "#60a5fa"],
                ["Test", dataset.split.test, "#a78bfa"],
              ] as const
            ).map(([name, part, color]) => (
              <div key={name} className="split-row">
                <div className="split-top">
                  <strong>{name}</strong>
                  <span>{formatNumber(part.total)} data</span>
                </div>
                <div className="split-track">
                  <span
                    style={{
                      width: `${(part.judol / part.total) * 100}%`,
                      background: COLORS.judol,
                    }}
                    title={`Judol: ${part.judol}`}
                  />
                  <span
                    style={{
                      width: `${(part.normal / part.total) * 100}%`,
                      background: color,
                    }}
                    title={`Normal: ${part.normal}`}
                  />
                </div>
                <div className="split-meta">
                  <span>Normal {formatNumber(part.normal)}</span>
                  <span>Judol {formatNumber(part.judol)}</span>
                </div>
              </div>
            ))}
          </div>
          <div className="epoch-mini-grid">
            {history.map((h) => (
              <div key={h.epoch} className={`epoch-mini ${h.best_checkpoint ? "best" : ""}`}>
                <span>Epoch {h.epoch}</span>
                <strong>F1 macro {formatMetric(h.val_f1_macro)}</strong>
                <small>train loss {formatMetric(h.train_loss)}</small>
                {h.best_checkpoint ? <em>★ checkpoint terbaik</em> : null}
              </div>
            ))}
          </div>
        </SectionCard>

        <SectionCard
          title="Threshold Tuning (Validasi)"
          subtitle={threshold_tuning.metric}
          right={<span className="badge badge-warn">Best t = {threshold_tuning.best_threshold}</span>}
        >
          <div className="threshold-highlight">
            <div>
              <span>Threshold default aplikasi</span>
              <strong>0.50</strong>
            </div>
            <div>
              <span>Threshold terbaik (val)</span>
              <strong>{threshold_tuning.best_threshold.toFixed(2)}</strong>
            </div>
            <div>
              <span>F1 Judol terbaik (val)</span>
              <strong>{formatPercent(threshold_tuning.best_f1)}</strong>
            </div>
          </div>
          <p className="muted-text">
            Pada data test dengan threshold 0.50: precision {formatPercent(test.precision_1)}, recall{" "}
            {formatPercent(test.recall_1)}, F1 {formatPercent(test.f1_1)}. Threshold dapat diubah di
            halaman Prediksi untuk menaikkan precision/recall kelas Judol.
          </p>
          <div className="confusion-mini">
            <div className="cm-cell ok">
              <span>TN</span>
              <strong>{formatNumber(data.confusion_matrix.tn)}</strong>
              <small>Normal → Normal</small>
            </div>
            <div className="cm-cell warn">
              <span>FP</span>
              <strong>{formatNumber(data.confusion_matrix.fp)}</strong>
              <small>Normal → Judol</small>
            </div>
            <div className="cm-cell danger">
              <span>FN</span>
              <strong>{formatNumber(data.confusion_matrix.fn)}</strong>
              <small>Judol → Normal</small>
            </div>
            <div className="cm-cell ok">
              <span>TP</span>
              <strong>{formatNumber(data.confusion_matrix.tp)}</strong>
              <small>Judol → Judol</small>
            </div>
          </div>
        </SectionCard>
      </div>

      <SectionCard
        title="12 Tahap Pipeline Training"
        subtitle="Dari load dataset hingga inference komentar baru"
        right={
          <Link href="/pipeline/" className="link-more">
            Buka detail pipeline <IconArrowRight width={14} height={14} />
          </Link>
        }
      >
        <div className="steps-grid">
          {data.pipeline_steps.map((step) => (
            <Link href="/pipeline/" key={step.id} className="step-card">
              <span className="step-num">{String(step.id).padStart(2, "0")}</span>
              <div>
                <h3>{step.title}</h3>
                <p>{step.summary}</p>
              </div>
            </Link>
          ))}
        </div>
      </SectionCard>

      <SectionCard
        title="Contoh Hasil Inference Notebook"
        subtitle="6 komentar uji dari train_bert.ipynb — coba teks Anda sendiri di halaman Prediksi"
        right={
          <Link href="/prediksi/" className="btn btn-primary btn-sm">
            <IconSpark width={15} height={15} /> Prediksi Sekarang
          </Link>
        }
      >
        <div className="notebook-examples">
          {data.notebook_examples.map((item) => (
            <Link
              key={item.text}
              href={`/prediksi/?text=${encodeURIComponent(item.text)}`}
              className="notebook-ex"
            >
              <span className="notebook-ex-top">
                <LabelChip label={item.prediction} small />
                <span className="notebook-prob">
                  p(judol) = {item.prob_judol.toFixed(3)}
                </span>
                <IconArrowRight width={14} height={14} />
              </span>
              <span className="notebook-text">{item.text}</span>
            </Link>
          ))}
        </div>
      </SectionCard>
    </>
  );
}

function Spec({ label, value }: { label: string; value: string }) {
  return (
    <div className="spec">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}
