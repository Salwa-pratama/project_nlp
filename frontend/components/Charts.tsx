"use client";

export type DonutSegment = { label: string; value: number; color: string };

export function DonutChart({
  segments,
  size = 190,
  thickness = 24,
  centerTitle,
  centerValue,
}: {
  segments: DonutSegment[];
  size?: number;
  thickness?: number;
  centerTitle?: string;
  centerValue?: string;
}) {
  const total = segments.reduce((acc, s) => acc + s.value, 0) || 1;
  const radius = (size - thickness) / 2;
  const circumference = 2 * Math.PI * radius;
  let offset = 0;

  return (
    <div className="donut-wrap">
      <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} role="img">
        <circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          fill="none"
          stroke="rgba(148,163,184,0.12)"
          strokeWidth={thickness}
        />
        {segments.map((seg) => {
          const fraction = seg.value / total;
          const dash = fraction * circumference;
          const dashOffset = -offset * circumference;
          offset += fraction;
          return (
            <circle
              key={seg.label}
              cx={size / 2}
              cy={size / 2}
              r={radius}
              fill="none"
              stroke={seg.color}
              strokeWidth={thickness}
              strokeDasharray={`${Math.max(dash - 2, 0)} ${circumference}`}
              strokeDashoffset={dashOffset}
              strokeLinecap="round"
              transform={`rotate(-90 ${size / 2} ${size / 2})`}
              style={{ transition: "stroke-dasharray .6s ease" }}
            >
              <title>{`${seg.label}: ${seg.value.toLocaleString("id-ID")} (${(fraction * 100).toFixed(1)}%)`}</title>
            </circle>
          );
        })}
      </svg>
      {(centerValue || centerTitle) && (
        <div className="donut-center">
          {centerValue ? <strong>{centerValue}</strong> : null}
          {centerTitle ? <span>{centerTitle}</span> : null}
        </div>
      )}
    </div>
  );
}

export function Legend({ segments }: { segments: DonutSegment[] }) {
  const total = segments.reduce((acc, s) => acc + s.value, 0) || 1;
  return (
    <ul className="legend">
      {segments.map((s) => (
        <li key={s.label}>
          <span className="legend-dot" style={{ background: s.color }} />
          <span className="legend-label">{s.label}</span>
          <span className="legend-value">
            {s.value.toLocaleString("id-ID")}{" "}
            <em>({((s.value / total) * 100).toFixed(2)}%)</em>
          </span>
        </li>
      ))}
    </ul>
  );
}

export function HBarList({
  items,
  accent = "#22d3a6",
}: {
  items: { label: string; value: number; hint?: string }[];
  accent?: string;
}) {
  const max = Math.max(...items.map((i) => i.value), 1);
  return (
    <ul className="hbar-list">
      {items.map((item, idx) => (
        <li key={item.label + idx}>
          <span className="hbar-rank">{idx + 1}</span>
          <span className="hbar-main">
            <span className="hbar-label">{item.label}</span>
            <span className="hbar-track">
              <span
                className="hbar-fill"
                style={{ width: `${Math.max((item.value / max) * 100, 2)}%`, background: accent }}
              />
            </span>
          </span>
          <span className="hbar-value">{item.hint ?? item.value.toLocaleString("id-ID")}</span>
        </li>
      ))}
    </ul>
  );
}

export function GroupedBarChart({
  groups,
  series,
  height = 220,
  valueFormatter = (v: number) => v.toLocaleString("id-ID"),
}: {
  groups: { label: string; values: number[] }[];
  series: { name: string; color: string }[];
  height?: number;
  valueFormatter?: (v: number) => string;
}) {
  const max = Math.max(...groups.flatMap((g) => g.values), 1);
  return (
    <div className="grouped-chart">
      <div className="grouped-legend">
        {series.map((s) => (
          <span key={s.name}>
            <i style={{ background: s.color }} /> {s.name}
          </span>
        ))}
      </div>
      <div className="grouped-plot" style={{ height }}>
        {[1, 0.75, 0.5, 0.25, 0].map((t) => (
          <div key={t} className="grouped-gridline" style={{ bottom: `${t * 100}%` }}>
            <span>{valueFormatter(Math.round(max * t))}</span>
          </div>
        ))}
        <div className="grouped-groups">
          {groups.map((g) => (
            <div key={g.label} className="grouped-group">
              <div className="grouped-bars">
                {g.values.map((v, i) => (
                  <div
                    key={i}
                    className="grouped-bar"
                    style={{
                      height: `${Math.max((v / max) * 100, 0.8)}%`,
                      background: series[i]?.color || "#22d3a6",
                    }}
                    title={`${g.label} • ${series[i]?.name}: ${valueFormatter(v)}`}
                  />
                ))}
              </div>
              <span className="grouped-xlabel">{g.label}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

export function LineChart({
  labels,
  series,
  height = 240,
  yMin,
  yMax,
  valueFormatter = (v: number) => v.toFixed(2),
  showLegend = true,
}: {
  labels: string[];
  series: { name: string; color: string; values: number[] }[];
  height?: number;
  yMin?: number;
  yMax?: number;
  valueFormatter?: (v: number) => string;
  showLegend?: boolean;
}) {
  const width = 640;
  const pad = { top: 18, right: 18, bottom: 36, left: 52 };
  const allValues = series.flatMap((s) => s.values).filter((v) => Number.isFinite(v));
  let min = yMin !== undefined ? yMin : Math.min(...allValues);
  let max = yMax !== undefined ? yMax : Math.max(...allValues);
  if (yMin === undefined) {
    const span = max - min || 1;
    min = Math.max(0, min - span * 0.12);
  }
  if (yMax === undefined) {
    const span = max - min || 1;
    max = max + span * 0.12;
  }
  if (max === min) max = min + 1;
  const innerW = width - pad.left - pad.right;
  const innerH = height - pad.top - pad.bottom;
  const xAt = (idx: number) =>
    labels.length <= 1 ? pad.left + innerW / 2 : pad.left + (idx / (labels.length - 1)) * innerW;
  const yAt = (v: number) => pad.top + innerH - ((v - min) / (max - min)) * innerH;
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((t) => min + (max - min) * t);

  return (
    <div className="line-chart">
      {showLegend ? (
        <div className="grouped-legend">
          {series.map((s) => (
            <span key={s.name}>
              <i style={{ background: s.color }} /> {s.name}
            </span>
          ))}
        </div>
      ) : null}
      <svg viewBox={`0 0 ${width} ${height}`} width="100%" role="img" aria-label="Grafik garis">
        {ticks.map((tick) => (
          <g key={tick}>
            <line
              x1={pad.left}
              x2={width - pad.right}
              y1={yAt(tick)}
              y2={yAt(tick)}
              stroke="rgba(148,163,184,0.13)"
              strokeDasharray="4 5"
            />
            <text
              x={pad.left - 10}
              y={yAt(tick) + 4}
              textAnchor="end"
              fontSize="11"
              fill="#7f92ac"
            >
              {valueFormatter(tick)}
            </text>
          </g>
        ))}
        {labels.map((label, idx) => (
          <text
            key={label + idx}
            x={xAt(idx)}
            y={height - 12}
            textAnchor="middle"
            fontSize="11"
            fill="#8fa0b8"
          >
            {label}
          </text>
        ))}
        {series.map((s) => (
          <g key={s.name}>
            <polyline
              fill="none"
              stroke={s.color}
              strokeWidth={2.6}
              strokeLinejoin="round"
              strokeLinecap="round"
              points={s.values.map((v, idx) => `${xAt(idx)},${yAt(v)}`).join(" ")}
            />
            {s.values.map((v, idx) => (
              <g key={idx}>
                <circle cx={xAt(idx)} cy={yAt(v)} r={4.5} fill="#0b1220" stroke={s.color} strokeWidth={2.4} />
                <title>{`${s.name} • ${labels[idx]}: ${valueFormatter(v)}`}</title>
              </g>
            ))}
          </g>
        ))}
      </svg>
    </div>
  );
}

export function FunnelFlow({
  steps,
  accent = "#22d3a6",
}: {
  steps: { label: string; value: number; sub?: string }[];
  accent?: string;
}) {
  const max = Math.max(...steps.map((s) => s.value), 1);
  return (
    <ol className="funnel">
      {steps.map((step, idx) => (
        <li key={step.label}>
          <div className="funnel-head">
            <span className="funnel-index">{idx + 1}</span>
            <span className="funnel-label">{step.label}</span>
            <strong className="funnel-value">{step.value.toLocaleString("id-ID")}</strong>
          </div>
          <div className="funnel-track">
            <div
              className="funnel-fill"
              style={{
                width: `${(step.value / max) * 100}%`,
                background: `linear-gradient(90deg, ${accent}, rgba(96,165,250,.85))`,
              }}
            />
          </div>
          {step.sub ? <span className="funnel-sub">{step.sub}</span> : null}
        </li>
      ))}
    </ol>
  );
}
