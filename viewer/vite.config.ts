import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { svelte } from "@sveltejs/vite-plugin-svelte";
import type { Plugin } from "vite";
import { defineConfig } from "vitest/config";
import { themeCss, type Tokens } from "./src/theme/css.ts";

const TOKENS = fileURLToPath(new URL("./src/theme/tokens.json", import.meta.url));

// `import "virtual:tokens.css"` gives the theme's custom properties, built from tokens.json.
function tokens(): Plugin {
  const id = "virtual:tokens.css";
  const resolved = "\0" + id;
  return {
    name: "tunvord-tokens",
    resolveId: (source) => (source === id ? resolved : undefined),
    load(source) {
      if (source !== resolved) return undefined;
      this.addWatchFile(TOKENS);
      return themeCss(JSON.parse(readFileSync(TOKENS, "utf8")) as Tokens);
    },
  };
}

export default defineConfig({
  plugins: [tokens(), svelte()],
  build: {
    // Everything ships inside the engine binary: no CDN, no source maps, one file per kind.
    target: "es2022",
    sourcemap: false,
    assetsInlineLimit: 0,
    modulePreload: { polyfill: false },
  },
  server: {
    // During development, the engine's observe listener answers the API.
    proxy: { "/v1": "http://127.0.0.1:8090" },
  },
  test: { include: ["src/**/*.test.ts"] },
});
