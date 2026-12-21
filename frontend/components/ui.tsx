import type { ReactNode } from "react";
import { IconAlert, IconRefresh } from "./Icons";

export function PageHeader({
  eyebrow,
  title,
  description,
  actions,
}: {
  eyebrow: string;
  title: string;
  description?: ReactNode;
  actions?: ReactNode;
}) {
  return (
    <header className="page-header">
      <div>
        <div className="eyebrow">{eyebrow}</div>
        <h1>{title}</h1>
        {description ? <p className="page-desc">{description}</p> : null}
      </div>
      {actions ? <div className="page-actions">{actions}</div> : null}
    </header>
  );
}

export function LoadingBlock({ label = "Memuat data..." }: { label?: string }) {
  return (
    <div className="state-block">
      <div className="spinner" aria-hidden />
      <p>{label}</p>
    </div>
  );
}

export function ErrorBlock({
  message,
  onRetry,
}: {
  message: string;
  onRetry?: () => void;
}) {
  return (
    <div className="state-block error">
      <IconAlert width={28} height={28} />
      <p>{message}</p>
      {onRetry ? (
        <button type="button" className="btn btn-ghost" onClick={onRetry}>
          <IconRefresh width={16} height={16} /> Coba lagi
        </button>
      ) : null}
    </div>
  );
}

export function LabelChip({ label, small = false }: { label: number | string; small?: boolean }) {
  const isJudol = label === 1 || label === "1" || label === "Judol";
  return (
    <span className={`chip ${isJudol ? "chip-danger" : "chip-ok"} ${small ? "chip-sm" : ""}`}>
      <span className="chip-dot" />
      {isJudol ? "Judol" : "Normal"}
    </span>
  );
}

export function StatCard({
  label,
  value,
  hint,
  accent = "accent",
  icon,
}: {
  label: string;
  value: ReactNode;
  hint?: ReactNode;
  accent?: "accent" | "danger" | "blue" | "violet" | "amber";
  icon?: ReactNode;
}) {
  return (
    <div className={`stat-card accent-${accent}`}>
      <div className="stat-top">
        <span className="stat-label">{label}</span>
        {icon ? <span className="stat-icon">{icon}</span> : null}
      </div>
      <div className="stat-value">{value}</div>
      {hint ? <div className="stat-hint">{hint}</div> : null}
    </div>
  );
}

export function SectionCard({
  id,
  title,
  subtitle,
  right,
  children,
  className = "",
}: {
  id?: string;
  title?: ReactNode;
  subtitle?: ReactNode;
  right?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section id={id} className={`card ${className}`}>
      {title || right ? (
        <div className="card-head">
          <div>
            {title ? <h2 className="card-title">{title}</h2> : null}
            {subtitle ? <p className="card-subtitle">{subtitle}</p> : null}
          </div>
          {right}
        </div>
      ) : null}
      {children}
    </section>
  );
}
