# AGENTS.md

## Project overview

This repository is a Python research app for soccer homography and tracking experiments. The interactive UI is a FastAPI web app ([src/soccer_homography/web](src/soccer_homography/web)) served by Uvicorn that serves a Vue 3 SPA (built from [src/soccer_homography/frontend](src/soccer_homography/frontend)); detection and tracking run in daemon threads with queue-based communication, streamed to the browser over WebSockets. It's an experimental project: there's no CI, but real (minimal) pytest coverage exists under `tests/`.

Most of the project is in the package under [src/soccer_homography](src/soccer_homography):

- `web/` — FastAPI app factory and REST/WebSocket routes
- `core/` — `ApplicationWorkspace` lock-guarded shared state (`state.py`, `workspace.py`) plus job/event infrastructure (`jobs.py`, `events.py`)
- `pipeline/` — tracking pipeline (YOLO detection + ByteTrack) with threading and command queues (`tracking.py`, crop/detection/export workers, frame rendering)
- `field/` — pitch geometry, projection and line detection (`pitch.py`, `projection.py`, `line_detector.py`)
- `inference/` — lazy model wrappers (`clip_model`, `crop_inference`, `vlm_model`)
- `db/` — DuckDB metadata, records, upsert/read persistence
- `data/` — domain classes (Track, BoundingBox, Point2D, Homography, …)

Squadi cached season data is provided by the local editable `squadi-data-explorer` dependency. Import it through `squadi_data`, not by adding the other repository's `src` directory to `sys.path`:

```python
from pathlib import Path
from squadi_data import blend_season, load_season

season = load_season( Path( r"D:\Projects\github\squadi-data-explorer\output\8" ) )
blended_season = blend_season( season )
```

The Squadi package reads cached JSON; fetching is still run from the Squadi repository root using its CLI scripts and local `data/config.json`.

Project metadata lives in [pyproject.toml](pyproject.toml). **Note:** AGENTS.md previously contained stale references to a removed Tk `ui/` package and non-existent imports — trust the source tree, `pyproject.toml`, `pytest.ini`, and `web/` as authoritative. The top-level `ui/` directory contains only orphaned `.pyc` files; do not reference or revive it.

## Working conventions

- Use `uv` for environment creation and dependency installs; the repo expects Python 3.12+.
- Heavy ML deps (torch, torchvision, boxmot, ultralytics, supervision, tensorrt) are tightly pinned to a CUDA-specific build index. Don't upgrade them individually; use `uv sync --extra cpu` when GPU support isn't available. New optional-model capabilities should follow the existing lazy-import pattern used for `clip_model` and `vlm_model`.
- Keep changes scoped to real app modules rather than broad refactors unless the task clearly requires it.
- This codebase heavily uses OpenCV, FastAPI/Uvicorn, PyTorch (YOLO), ByteTrack, DuckDB, and prefers small, explicit updates around existing data flow.
- When investigating UI or tracking issues, start with [src/soccer_homography/web/app.py](src/soccer_homography/web/app.py) (FastAPI factory), then the relevant route in `web/routes/` or job manager method in `core/jobs.py`, then follow downstream into `pipeline/tracking.py`. Do not guess at a cross-cutting rewrite.
- Launch via the project script defined in [pyproject.toml](pyproject.toml): `uv run soccer-homography`. There is no standalone `gui.py`; README.md's `uv run python .\\gui.py` reference is outdated.

## Setup

```pwsh
uv venv create .venv
.venv\Scripts\activate.ps1
uv sync
```

## Run the app

```pwsh
uv run soccer-homography [--host HOST --port PORT]
```

Requires `SOCCER_HOMOGRAPHY_WEB_PASSWORD` and `SOCCER_HOMOGRAPHY_WEB_SECRET_KEY`. Runs with `reloader=False, threaded=True`; non-loopback binding requires TLS cert/key.

## Useful starting points

- [src/soccer_homography/web/app.py](src/soccer_homography/web/app.py) — FastAPI factory (`create_app()`/`main()`), auth, CSRF and job-blocking middleware
- [src/soccer_homography/core/workspace.py](src/soccer_homography/core/workspace.py) — single lock over shared application state
- [src/soccer_homography/core/state.py](src/soccer_homography/core/state.py) — application state and dataclasses
- [src/soccer_homography/core/jobs.py](src/soccer_homography/core/jobs.py) — `WebJobManager`, daemon threads, single-writer rule (`ActiveJobError` → HTTP 409)
- [src/soccer_homography/pipeline/tracking.py](src/soccer_homography/pipeline/tracking.py) — tracking pipeline and command loop
- [src/soccer_homography/frontend/src/](src/soccer_homography/frontend/src/) — Vue 3 SPA; rendering state, API client, components under `components/`
- [src/soccer_homography/db/](src/soccer_homography/db/) — DuckDB persistence

## Tracking and UI workflow

Use this workflow when changing detection, tracking, homography, or UI behavior in the soccer analysis app.

### Start from the real app data flow

1. Read state first: [src/soccer_homography/core/workspace.py](src/soccer_homography/core/workspace.py) and [src/soccer_homography/core/state.py](src/soccer_homography/core/state.py).
2. Identify the triggering route or job manager method in [src/soccer_homography/web/routes/](src/soccer_homography/web/routes/) or [src/soccer_homography/core/jobs.py](src/soccer_homography/core/jobs.py).
3. Follow downstream flow in [src/soccer_homography/pipeline/tracking.py](src/soccer_homography/pipeline/tracking.py); for rendering, inspect the relevant Vue component under [src/soccer_homography/frontend/src/components/](src/soccer_homography/frontend/src/components/).

### Preferred investigation order

1. Trace the state object and relevant frame data before changing logic, especially if a fix affects homography, track persistence, or UI refresh.
2. Identify the triggering route or job manager method.
3. Follow the downstream model/tracking flow in `pipeline/tracking.py` and any component-specific logic in the Vue SPA.
4. Keep edits small and explicit; do not rewrite the app around a new abstraction unless the task genuinely demands it.

### Safe editing patterns

- Prefer updating existing state fields and callbacks over introducing a new app-wide pattern. Mutate shared state only through `ApplicationWorkspace` or the route→job-manager path; never mutate state dataclasses from worker threads.
- Preserve both single-writer checks when adding job behavior: `WebJobManager._ensure_idle()` and the middleware that returns 409 during active jobs. UI and tracking state are tightly coupled via queues — keep the queue message shapes (`SET_CLIP_ID` → mode command → `RESUME`; results as `FRAME_BATCH`/`COMPLETED`).
- If a change modifies homography or track calculations, also inspect what redraws the map view in the Vue SPA.
- Avoid broad refactors in the same patch as a bug fix; isolate the behavior change.

### Validation

- Run existing pytest tests for Python changes (`uv run pytest`; narrow with e.g. `-k csrf`). Prefer conftest fixtures over building DB records manually.
- For compile-only checks, `uv run python -m compileall src`.
- Frontend changes: `npm ci && npm run typecheck` from [src/soccer_homography/frontend](src/soccer_homography/frontend); run `npm run build` too if outputs change and commit rebuilt static assets (`src/soccer_homography/web/static/frontend`). There is no frontend test runner.
- For UI or tracking behavior, validate the user-visible path by running the app with the project entry point and confirming the affected interaction still works.

### Entry point

Use the project script from [pyproject.toml](pyproject.toml):

```pwsh
uv run soccer-homography
```

## Notes for agents

- The project is experimental and not a production service; add tests only for behavior your change introduces or fixes rather than chasing coverage.
- If a fix touches model/tracking behavior, inspect the surrounding state and data flow before changing logic, because frame, calibration, and track state pass through many components.
- Parquet chunks are the source of truth; DuckDB holds metadata only. There are no migrations — schema changes mean DB recreation. Say so explicitly when touching records.
- `Track.id` is motion identity, not a permanent person; participant assignment lives at `PersonParticipation`/segment level.
- PowerShell scripts [autoannotate.ps1](autoannotate.ps1) and [exportannotate.ps1](exportannotate.ps1) are used for video annotation workflows (YOLO inference → COCO dataset conversion). These are separate from the main tracking app.