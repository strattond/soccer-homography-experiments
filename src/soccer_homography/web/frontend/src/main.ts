import { createApp } from "vue";
import App from "./App.vue";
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

const ready = initializeFrontend();
window.soccerHomographyFrontend = { ready, refreshClips };

// base.css is imported above and ships in the built stylesheet that the
// template links statically; no runtime <link> injection is needed.
createApp(App).mount("#vue-migration-root");
window.dispatchEvent(new Event("soccer:frontend-ready"));
