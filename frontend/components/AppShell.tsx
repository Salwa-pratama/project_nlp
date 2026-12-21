"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import {
  IconChart,
  IconDashboard,
  IconDatabase,
  IconPipeline,
  IconShield,
  IconSpark,
} from "./Icons";

type HealthResponse = {
  ok: boolean;
  status: string;
  model: {
    model_loaded: boolean;
    device: string;
    cuda_available: boolean;
    load_error?: string | null;
  };
};

const NAV = [
  { href: "/", label: "Dashboard", icon: IconDashboard, desc: "Ringkasan proyek" },
  { href: "/dataset/", label: "Dataset", icon: IconDatabase, desc: "Informasi & EDA" },
  { href: "/pipeline/", label: "Pipeline Training", icon: IconPipeline, desc: "12 tahap + lab" },
  { href: "/evaluasi/", label: "Evaluasi Model", icon: IconChart, desc: "Metrik & matrix" },
  { href: "/prediksi/", label: "Prediksi Teks", icon: IconSpark, desc: "Inference live" },
];

export default function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const [open, setOpen] = useState(false);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState(false);

  useEffect(() => {
    let active = true;
    fetch("/api/health", { cache: "no-store" })
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error("bad"))))
      .then((data: HealthResponse) => {
        if (active) setHealth(data);
      })
      .catch(() => {
        if (active) setHealthError(true);
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    setOpen(false);
  }, [pathname]);

  const normalizedPath = pathname.endsWith("/") && pathname !== "/" ? pathname.slice(0, -1) : pathname;
  const isOnline = Boolean(health?.ok) && !healthError;
  const statusText = healthError
    ? "Backend offline"
    : isOnline
      ? health?.model.model_loaded
        ? `Model siap • ${health.model.device.toUpperCase()}`
        : "Server siap • model on-demand"
      : "Menghubungkan...";

  return (
    <div className="app-frame">
      <div className="bg-glow bg-glow-a" aria-hidden />
      <div className="bg-glow bg-glow-b" aria-hidden />

      <aside className={`sidebar ${open ? "sidebar-open" : ""}`}>
        <Link href="/" className="brand">
          <span className="brand-logo">
            <IconShield width={24} height={24} />
          </span>
          <span className="brand-text">
            <strong>JudolGuard</strong>
            <small>IndoBERT NLP Lab</small>
          </span>
        </Link>

        <nav className="nav" aria-label="Navigasi utama">
          <div className="nav-caption">Menu</div>
          {NAV.map((item) => {
            const Icon = item.icon;
            const active =
              item.href === "/" ? normalizedPath === "/" : normalizedPath.startsWith(item.href.replace(/\/$/, ""));
            return (
              <Link
                key={item.href}
                href={item.href}
                className={`nav-item ${active ? "active" : ""}`}
              >
                <span className="nav-icon">
                  <Icon width={19} height={19} />
                </span>
                <span className="nav-text">
                  <span>{item.label}</span>
                  <small>{item.desc}</small>
                </span>
              </Link>
            );
          })}
        </nav>

        <div className="sidebar-foot">
          <div className={`status-pill ${isOnline ? "online" : healthError ? "offline" : ""}`}>
            <span className="status-dot" />
            <div>
              <strong>{statusText}</strong>
              <small>Inference only • tanpa training ulang</small>
            </div>
          </div>
          <p className="sidebar-note">
            IndoBERT fine-tuned • 124,4M parameter • 3 epoch
          </p>
        </div>
      </aside>

      {open ? <button className="sidebar-scrim" aria-label="Tutup menu" onClick={() => setOpen(false)} /> : null}

      <div className="main-col">
        <header className="topbar">
          <button
            type="button"
            className="menu-btn"
            aria-label="Buka menu"
            onClick={() => setOpen((v) => !v)}
          >
            <span />
            <span />
            <span />
          </button>
          <div className="topbar-title">
            <span className="topbar-dot" />
            NLP Ujian • Deteksi Promosi Judi Online
          </div>
          <div className="topbar-right">
            <span className="topbar-chip">IndoBERT Base P1</span>
            <span className="topbar-chip muted">Next.js + Flask</span>
          </div>
        </header>
        <main className="main-content">{children}</main>
        <footer className="app-footer">
          <span>
            Pipeline NLP: <strong>IndoBERT Fine-Tuning</strong> — data komentar YouTube Bahasa Indonesia
          </span>
          <span>Model tersimpan di folder model/ • Flask monolith menyajikan Next.js</span>
        </footer>
      </div>
    </div>
  );
}
