import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";
import vue from "@vitejs/plugin-vue";

const frontendDirectory = fileURLToPath(new URL(".", import.meta.url));

export default defineConfig({
  plugins: [vue()],
  define: {
    "process.env.NODE_ENV": JSON.stringify("production"),
  },
  build: {
    // Flask/FastAPI static bundle consumed by src/soccer_homography/web/templates.
    outDir: "../../src/soccer_homography/web/static/frontend",
    emptyOutDir: true,
    sourcemap: false,
    lib: {
      entry: `${frontendDirectory}/src/main.ts`,
      formats: ["es"],
      fileName: () => "vue-app.js",
    },
  },
});
