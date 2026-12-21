import { createApp } from "vue";
import App from "./App.vue";
import LoginApp from "./components/LoginApp.vue";
import "./styles/base.css";
import { applyAppSnapshot, initializeFrontend, refreshClips } from "./state";
import type { AppSnapshot } from "./types";

interface FrontendBridge {
  ready: Promise<AppSnapshot>;
  refreshClips: typeof refreshClips;
}

declare global {
  interface Window {
    soccerHomographyFrontend?: FrontendBridge;
  }
}

window.addEventListener("soccer:app-state-updated", (event) => {
  const snapshot = (event as CustomEvent<AppSnapshot>).detail;
  if (snapshot && typeof snapshot === "object" && "video_info" in snapshot && "homography" in snapshot) {
    applyAppSnapshot(snapshot);
  }
});

async function main() {
  if (document.body?.dataset.page === "login") {
    // Login page: mount the standalone login form instead of the full app.
    createApp(LoginApp).mount("#vue-migration-root");
  } else {
    const ready = initializeFrontend();
    window.soccerHomographyFrontend = { ready, refreshClips };
    createApp(App).mount("#vue-migration-root");
  }

  // base.css is imported above and ships in the built stylesheet that the
  // template links statically; no runtime <link> injection is needed.
  window.dispatchEvent(new Event("soccer:frontend-ready"));
}

void main();
