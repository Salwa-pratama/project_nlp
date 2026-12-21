export type ApiEnvelope = { ok: boolean; error?: string };

export async function apiGet<T>(path: string): Promise<T> {
  const base = process.env.NEXT_PUBLIC_API_BASE || "";
  let res: Response;
  try {
    res = await fetch(`${base}${path}`, { cache: "no-store" });
  } catch {
    throw new Error(
      "Tidak dapat terhubung ke server API. Pastikan backend Flask berjalan (npm run dev atau npm run serve)."
    );
  }
  const data = await res.json().catch(() => null);
  if (!res.ok || !data) {
    throw new Error(data?.error || `Permintaan gagal (HTTP ${res.status})`);
  }
  return data as T;
}

export async function apiPost<T>(path: string, body: unknown): Promise<T> {
  const base = process.env.NEXT_PUBLIC_API_BASE || "";
  let res: Response;
  try {
    res = await fetch(`${base}${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      cache: "no-store",
    });
  } catch {
    throw new Error(
      "Tidak dapat terhubung ke server API. Pastikan backend Flask berjalan (npm run dev atau npm run serve)."
    );
  }
  const data = await res.json().catch(() => null);
  if (!res.ok || !data) {
    throw new Error(data?.error || `Permintaan gagal (HTTP ${res.status})`);
  }
  return data as T;
}
