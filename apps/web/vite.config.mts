import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

// The web app has no dependencies of its own: it builds the desktop UI with the desktop toolchain.
const requireFromDesktop = createRequire(new URL("../desktop/package.json", import.meta.url));
const { default: react } = await import(requireFromDesktop.resolve("@vitejs/plugin-react"));
const { default: tailwindcss } = await import(requireFromDesktop.resolve("@tailwindcss/vite"));

const engineUrl = process.env.VOICE_STUDIO_ENGINE_URL ?? "http://127.0.0.1:6868";

// The engine rejects foreign Host and Origin headers, so dev requests must look local to it.
const engineProxy = { target: engineUrl, changeOrigin: true, headers: { origin: engineUrl } };

export default {
  root: fileURLToPath(new URL(".", import.meta.url)),
  publicDir: fileURLToPath(new URL("../desktop/public", import.meta.url)),
  plugins: [react(), tailwindcss()],
  clearScreen: false,
  define: { "import.meta.env.VITE_WEB_APP": JSON.stringify("true") },
  server: {
    port: 1421,
    strictPort: true,
    proxy: { "/api": engineProxy, "/v1": engineProxy, "/mcp": engineProxy, "/health": engineProxy },
  },
};
