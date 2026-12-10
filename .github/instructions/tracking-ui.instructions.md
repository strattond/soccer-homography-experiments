---
applyTo: "src/soccer_homography/**/*.py"
description: "Use when working on the tracking pipeline, Flask web UI flow, homography mapping, or frame-processing state changes in the soccer homography app."
---

# Tracking / UI workflow

Use this workflow when changing detection, tracking, homography, or UI behavior in the soccer analysis app.

## Start from the real app data flow

- [src/soccer_homography/appState.py](../../src/soccer_homography/appState.py) holds the long-lived application state, calibration data, and model configuration.
- [src/soccer_homography/web/](../../src/soccer_homography/web/) is the Flask web app, routes, templates, and browser assets.
- [src/soccer_homography/SportsTracker.py](../../src/soccer_homography/SportsTracker.py) contains the tracking pipeline and command loop.
- [src/soccer_homography/web/jobs.py](../../src/soccer_homography/web/jobs.py) runs long-running detection/tracking work in daemon threads with a queue-based contract against `SportsTracker`.
- [src/soccer_homography/workspace.py](../../src/soccer_homography/workspace.py) locks and owns shared application state (calibration, clips, tracks). All calibration, clip-loading, and track recomputation routes through it.
- [src/soccer_homography/web/frontend/src/](../../src/soccer_homography/web/frontend/src/) holds the Vue 3 SPA that renders all browser UI; components live under `components/`, app state in `state.ts`, API calls in `api.ts`.

## Preferred investigation order

1. Trace the state object and relevant frame data before changing logic, especially if a fix affects homography, track persistence, or UI refresh.
2. Check the web route or workspace method that triggers the behavior.
3. Follow the downstream model/tracking flow in [src/soccer_homography/SportsTracker.py](../../src/soccer_homography/SportsTracker.py); for rendering, inspect the relevant component under [src/soccer_homography/web/frontend/src/components/](../../src/soccer_homography/web/frontend/src/components/).
4. Keep edits small and explicit; do not rewrite the app around a new abstraction unless the task genuinely demands it.

## Safe editing patterns

- Prefer updating existing state fields and event callbacks instead of introducing a new app-wide pattern.
- Preserve the current threading and command flow around tracking jobs; UI and tracking state are tightly coupled.
- If a change modifies homography or track calculations, also inspect what redraws the map view in the Vue SPA.
- Avoid broad refactors in the same patch as a bug fix; isolate the behavior change.

## Validation

- Run the existing pytest suite for Python changes (`uv run pytest tests/test_web_app.py -k <keyword>` to narrow); use conftest fixtures rather than building DB records by hand.
- For compile-only checks, `uv run python -m compileall src`.
- Frontend (TS/Vue) changes: `npm ci && npm run typecheck` from [src/soccer_homography/web/frontend](../../src/soccer_homography/web/frontend); if the output changes, also run `npm run build`, which writes into `web/static/frontend` with `emptyOutDir: true` — commit rebuilt assets.
- For UI or tracking behavior, validate the user-visible path by running the app with the project entry point and confirming the affected interaction still works.

## Entry point

Use the project script from [pyproject.toml](../../pyproject.toml):

```pwsh
uv run soccer-homography
```
