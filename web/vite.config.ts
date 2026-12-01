import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The API (`mpa serve`) runs on 127.0.0.1:8765; the dev server proxies /api to it.
export default defineConfig({
  plugins: [react()],
  server: { host: "127.0.0.1", port: 5173, proxy: { "/api": "http://127.0.0.1:8765" } },
});
