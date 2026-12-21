import type { Metadata, Viewport } from "next";
import "./globals.css";
import AppShell from "@/components/AppShell";

export const metadata: Metadata = {
  title: "JudolGuard — Deteksi Promosi Judi Online (IndoBERT)",
  description:
    "Aplikasi NLP untuk deteksi promosi judi online berbahasa Indonesia menggunakan IndoBERT fine-tuned. Menampilkan pipeline training, dataset, evaluasi, dan prediksi teks.",
};

export const viewport: Viewport = {
  themeColor: "#070b12",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="id">
      <body>
        <AppShell>{children}</AppShell>
      </body>
    </html>
  );
}
