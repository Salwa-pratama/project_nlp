/** @type {import('next').NextConfig} */
const isDev = process.env.NODE_ENV !== "production";
const apiTarget = process.env.API_PROXY_TARGET || "http://127.0.0.1:5000";

const nextConfig = {
  // trailingSlash hanya untuk export statis produksi (out/<route>/index.html).
  // Di mode dev dimatikan agar proxy /api/* tidak terkena redirect slash.
  trailingSlash: !isDev,
  reactStrictMode: true,
  images: { unoptimized: true },
  ...(isDev
    ? {
        // Mode dev: Next.js :3000 mem-proxy /api ke Flask :5000
        async rewrites() {
          return [
            {
              source: "/api/:path*",
              destination: `${apiTarget}/api/:path*`,
            },
          ];
        },
      }
    : {
        // Mode produksi: export statis ke frontend/out, disajikan oleh Flask (monolit)
        output: "export",
      }),
};

export default nextConfig;
