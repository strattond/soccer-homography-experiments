import { createApp } from "vue";
import App from "./App.vue";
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

const frontendStyles = document.createElement("link");
frontendStyles.rel = "stylesheet";
frontendStyles.href = "/static/frontend/soccer-homography-web-frontend.css";
document.head.append(frontendStyles);

createApp(App).mount("#vue-migration-root");
window.dispatchEvent(new Event("soccer:frontend-ready"));
