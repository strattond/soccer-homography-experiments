# Copilot Instructions — soccer-homography-experiments

Python research app for soccer tracking, homography mapping, and player identification. Flask web UI serves a Vue 3 SPA; detection/tracking run in daemon threads with queue-based communication. Experimental project: no CI, no formal test discipline beyond minimal pytest coverage.

## Setup and Run

Windows/Linux only. Python 3.12+. Use `uv` exclusively.

```powershell
uv venv create .venv && .venv/Scripts/activate.ps1 && uv sync
```

**Entry point**: defined in [pyproject.toml](/C:/Personal/soccer-homography-experiments/pyproject.toml), not a standalone script. Requires `SOCCER_HOMOGRAPHY_WEB_PASSWORD` and `SOCCER_HOMOGRAPHY_WEB_SECRET_KEY`:

```powershell
uv run soccer-homography [--host HOST --port PORT]
```

Runs with `reloader=False, threaded=True`. Never add reload flags or debug mode in production contexts. Non-loopback binding requires TLS cert/key.

## Dependency Policy

Heavy ML deps are tightly pinned: torch/torchvision from a CUDA-specific index, boxmot/ultralytics/supervision/tensorrt/nvidia-modelopt on the same stack. Do not upgrade individually; use platform-specific extras when possible (`uv sync --extra cpu` if GPU unavailable). New capabilities should follow lazy-import patterns already used for `clip_model` and `vlm_model`. Frontend deps (Vue 3, Vite 8) match existing versions.

Import Squadi data via the `squadi_data` package — never add external repo source paths to `sys.path`.

## Test / Build / Lint

```powershell
uv run pytest                              # full suite with coverage output
uv run pytest tests/test_web_app.py -k csrf     # single test by file+keyword
uv run python -m compileall src               # syntax check after edits
```

Tests live in `tests/`, not top-level `test/`. Use conftest fixtures (`conn`, `video`, `match`) rather than building DB records manually. Coverage flags are hardcoded in [pytest.ini](/C:/Personal/soccer-homography-experiments/pytest.ini); every run writes `htmlcov/` — never commit artifacts. Formatting: yapf, 2-space indent, 192-col limit. Match surrounding style; don't reformat unrelated lines.

### Frontend (when changing Vue/TS)

From [src/soccer_homography/web/frontend](/C:/Personal/soccer-homography-experiments/src/soccer_homography/web/frontend):

```powershell
npm ci && npm run typecheck    # vue-tsc; no test runner exists
npm run build                  # outputs to ../static/frontend (emptyOutDir:true)
```

`vite build` wipes committed static assets — commit rebuilt files afterward. Flask serves from templates/index.html without Node at runtime. Never edit `web/static/frontend` manually. Adding Vitest is optional but currently absent; do not assume tests exist.

## Architecture

```text
web/app.py          create_app()/main() ← Flask factory + middleware
web/routes/         pages, tracking, workspace, maintenance
web/jobs.py         WebJobManager → daemon threads for long-running work
web/events.py       EventHub → bounded JSON frame queue for browser updates
web/frontend/src/   Vue SPA (state.ts, api.ts, components/*)
workspace.py        ApplicationWorkspace — single lock over shared state
appState.py         Dataclasses: ImageOptions, ModelOptions, …
SportsTracker.py    Worker thread + in/out queues for detection/tracking
inference/          Lazy model wrappers: clip_model, crop_inference, vlm_model
db/                 DuckDB metadata, records, upsert/read (persist.py, io.py)
data/               Domain classes: Track, BoundingBox, Point2D, Homography…
```

No Tk GUI remains — top-level `ui/` holds only orphaned `.pyc` files. Scratch data (`tracking/*.parquet`, `test/sample.json`) is not source code.

## Investigation Order

For any behavior change (homography, tracking, persistence, UI):

1. Read state first: [workspace.py](/C:/Personal/soccer-homography-experiments/src/soccer_homography/workspace.py) and [appState.py](/C:/Personal/soccer-homography-experiments/src/soccer_homography/appState.py).
2. Identify the triggering route or job manager method in [web/routes/](/C:/Personal/soccer-homography-experiments/src/soccer_homography/web/routes) or [web/jobs.py](/C:/Personal/soccer-homography-experiments/src/soccer_homography/web/jobs.py).
3. Follow downstream flow in [SportsTracker.py](/C:/Personal/soccer-homography-experiments/src/soccer_homography/SportsTracker.py); for rendering, inspect the relevant component under `web/frontend/src/components/`.

Validate smallest surface: import/smoke check or single test for Python-only changes; run app and interact with affected page for UI/tracking behavior.

## Core Conventions

**State ownership**: All calibration, clip loading, track recomputation route through [ApplicationWorkspace](/C:/Personal/soccer-homography-experiments/src/soccer_homography/workspace.py). Mutate only there or via route→job-manager path. Never mutate `appState` fields from worker threads.

**Single writer**: One long-running job touches workspace at a time. `WebJobManager._ensure_idle()` raises `ActiveJobError`; middleware returns 409 unless logout/cancel. Preserve both checks when adding behavior.

**Queue contract**: 
- Commands → `SportsTracker.in_queue`: `SET_CLIP_ID`, mode command, then `RESUME` (or `FEED_BBOX` before mode for external detections).
- Results ← tracker queue: `FRAME_BATCH`, `COMPLETED`.
- Crop extraction/inference have separate queues; cancel sets event + enqueues `STOP`.

Change job behavior → update both `_ensure_idle()`/cancel paths and queue message shapes. Prefer updating existing fields/callbacks over new app-wide patterns. If homography/tracking math changes, check what redraws the map view.

**Persistence split**: Parquet chunks are source of truth; DuckDB holds metadata + segment assignments. Boxes in source-frame coordinates. No migrations — schema change means DB recreation. Say so explicitly when touching records.

**Identity vs track**: `Track.id` is motion identity, not permanent person. Player assignment attaches at participant level via `PersonParticipation` and `TrackSegmentDB`. Saved segments override auto-derived ranges; splitting carries participant into both halves.

**Domain notes**:
- Homography defaults to RANSAC; least-squares-over-all-pairs is opt-in (`ImageOptions.fitAllHomographyPoints`). Don't make it default — bad correspondences distort field mapping.
- Smoothers pluggable (Kalman rejects >10 m/s implied speeds).
- Pitch dimensions in [pitch.py](/C:/Personal/soccer-homography-experiments/src/soccer_homography/pitch.py) use FIFA cm. Crop cache key: `{track_id}_{segment_start}_{frame}.png`.

**Doc drift**: Ignore stale references in [AGENTS.md](/C:/Personal/soccer-homography-experiments/AGENTS.md) and parts of README (removed modules, old entry points). Trust source tree, pyproject.toml, pytest.ini, and `src/soccer_homography/web/` as authoritative.

No secrets or build artifacts in commits. Keep unrelated changes out of single patches. Co-authored-by trailer added by tooling unless excluded.