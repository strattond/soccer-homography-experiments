# soccer-homography-experiments

This is a project for tinkering with and playing with homography
in support of analysis, coaching, video presentations and so on
for soccer.

Ultimately, the plan is to build out some degree of automatic 
tracking and people classification to find key events and drive
other things.

The main image canvas can show the projected pitch overlay, including its center circle; toggle it with **Show Projected Field** in **Image Options**. Projected segments are clipped to the source image and segments crossing the projective horizon are omitted. Clipping only keeps the display tidy; distorted lines can still indicate inaccurate calibration. Drag the green calibration points on the image or pitch map to adjust the correspondences and recalculate the homography.

On the pitch map, predefined landmark candidates are shown in yellow and matched calibration pairs in green. Click a known field location to pair it with the next image point; clicks near existing markings snap to those lines, and clicks elsewhere inside the pitch create a free calibration point. The green points can be dragged anywhere within the pitch boundaries. By default, homography fitting uses RANSAC, which may reject inconsistent pairs. Enable **Fit all calibration points (no outlier rejection)** in **Image Options** to use a least-squares fit over every pair instead. This can pull the overall fit toward your selected points, but incorrect correspondences can then distort the entire field.

# Getting it setup

## Pre-requisites

* Python 3.12+
* [UV installed](https://docs.astral.sh/uv/getting-started/installation/#standalone-installer)
* Windows or Linux (Mac may work, entirely untested)
* Footage you want to analyse!

## Preparing the environment

### Create the virtual environment

```pwsh
uv venv create .venv
.venv\Scripts\activate.ps1
```

### Install the dependencies

```pwsh
uv sync
```

## Running it

### FastAPI web app

The web app uses the same workspace, database, calibration, tracking, and export functionality. Set a login password and a separate random session secret key before starting it:

```pwsh
$env:SOCCER_HOMOGRAPHY_WEB_PASSWORD = "choose-a-password"
$env:SOCCER_HOMOGRAPHY_WEB_SECRET_KEY = (uv run python -c "import secrets; print(secrets.token_hex(32))")
uv run soccer-homography
```

By default, the server listens on `127.0.0.1:5000` for local use. To share the workspace over your LAN, provide a TLS certificate and private key; HTTP LAN access is rejected:

```pwsh
uv run soccer-homography --host 0.0.0.0 --port 5000 --cert .\server.crt --key .\server.key
```

`SOCCER_HOMOGRAPHY_WEB_CERT` and `SOCCER_HOMOGRAPHY_WEB_KEY` can be used instead of `--cert` and `--key`. Set `SOCCER_HOMOGRAPHY_DB` to choose a database file; the default is `soccer_homography.db`. All signed-in browser sessions share one workspace and its changes, and only one long-running operation can modify it at a time.

Run with debug/reload disabled in production contexts. Use a strong password and keep the session secret private, especially when making the app available on a network.

The frontend is served as static files by the web app; running the app does not require Node.js or a frontend server. To type-check or rebuild the Vue frontend during development, install Node.js and run these commands from `src/soccer_homography/frontend`:

```pwsh
npm ci
npm run typecheck
npm run build
```

Commit the generated files in `src/soccer_homography/web/static/frontend` with frontend changes so the web app can start directly with `uv run soccer-homography`.

## Importing Squadi match details

In the app, open **Data Maintenance**, select the **Matches** tab, and choose **Import**. Select a `matchDetails.json` file and then the division to import. If a `results.json` file is alongside it, the importer uses its match results to set home and away team names. Dates are stored as timestamps, parsed from Squadi's `YYYYMMDDHHmm` format. Re-importing updates existing matches and participations and adds any newly listed players.

To load a registered database clip, choose **Clip** in the main window and select a clip from the list. The **Clip Participants** tab shows the people associated with that clip's match.

In **Data Maintenance** > **Persons**, choose **Add generic people** to create the reusable Main Referee, Assistant Referees, Home Keepers and Players, and Opposition Keepers and Players if they do not already exist. With a registered clip loaded, **Add Generic** assigns those people to the clip's match as participants with their corresponding referee, home, or away roles. Since participations are match-level, these generic participants are available to every clip from that match.

When a clip is loaded, existing detection and tracking Parquet chunks in `tracking/` are restored into the canvases and Tracks table. Detection and tracking boxes are stored in source-frame coordinates; tracked rows also include the bounding-box centroid. **Crops** uses those coordinates directly against the decoded source frame for full-resolution crops. The box overlays are redrawn when the canvas is panned or zoomed.

In the web UI, zoom the video with the mouse wheel or **+ / −** controls, then pan with the arrow buttons, **Drag to pan** mode, **Shift+drag**, or the middle mouse button; **Reset view** restores the fit. Calibration clicks and marker edits continue to use source-frame coordinates while zoomed, and **Escape** cancels a pending mapping point. Previous/next segment navigation and splitting are available beside the segment minimap. The Pitch Map shows eligible landmark candidates and calibration selections, while the Bird's-eye view shows tracked homography positions. **Track plots** shows raw and smoothed X/Y positions, Vx/Vy, speed, and measured-speed outliers for the selected frame range. Homography playback can be stopped at any time. MP4/GIF exports are rendered at double resolution, can include the heatmap, and use either the selected range or the full clip. Background-job progress, cooperative cancellation, and application logs are available above the workspace. The web **Data maintenance** panel also supports video removal, match/camera editing, multi-video clip registration, clip filtering/reordering, and person management.

Tracker IDs are short-term motion tracks, not stable player identities. Track history is kept unchanged in Parquet, while `TrackSegment` records optional participant assignments for inclusive frame ranges. Consecutive frame runs initialize segments; saved database segments override those initial ranges. The Tracks table shows the participant assigned to the selected frame's segment. **Next** and **Previous** navigate segment boundaries, and **Split** divides a segment after the current frame while carrying its participant assignment into both halves. The minimap shows unassigned segments in red and assigned segments in blue. Live Preview marker colors follow the assigned participant's role at each frame, or Unknown when no participant is assigned.

The database API can create a placeholder participation for an unidentified opposition player and associate it with part of a tracker history:

```python
from soccer_homography.db import (
    TrackSegmentDB,
    createPlaceholderParticipation,
    listTrackSegments,
    replaceTrackSegments,
    upsertTrackSegment,
)

placeholder = createPlaceholderParticipation(conn, match_id)
upsertTrackSegment(conn, TrackSegmentDB(clip_id, track_id, placeholder.person_id, 0, 149))
segments = listTrackSegments(conn, clip_id)
```

Segments may also be saved with `person_id=None` while identity is unknown. `replaceTrackSegments` atomically replaces all segments for one clip/track. Roles are edited on the associated `PersonParticipation`. Recreate an existing DuckDB database when adopting this schema; automatic migrations are not supported. Set **Crops per track segment** in **Model Options** (default 6, configurable from 1 to 50), then click **Crops** to collect that many samples for every unassigned segment. Crop images are cached per clip as `{track_id}_{segment_start}_{frame}.png`, allowing samples from separate segments of one tracker ID to remain isolated. Crop collection prioritizes shared video frames across segments and spreads each segment's selected frames across its lifespan. Homographies can be saved to the database explicitly with **Save Homography**; the initial save uses a locked-off camera range.

The **VLM** button analyzes the selected track's cached crops with the model selected in **Image Options**. **VLM** (the default) uses Moondream and its editable multi-line identification prompt, saved to `identificationPrompt.txt` in the repository root. **Clip** uses zero-shot CLIP classification over the six participation roles and reports its per-crop confidence. Both modes show each crop's role and a tally for every role; accepting a unique home/away player or goalkeeper guess assigns an available generic participant of that role to the selected track segment. Already-assigned generic participants are not reused. Other roles update the currently assigned participant, and a tie is reported without assigning a role.

Track homography mappings support pluggable smoothers and store a velocity estimate in metres per second alongside each smoothed position. The Kalman smoother rejects position measurements that imply speeds above 10 m/s:

```python
from soccer_homography.data import KalmanSmoother, Track

track = Track(clip=1, id=1, smoother=KalmanSmoother())
```

The **Model Options** tab lets you choose the Exponential or Kalman position smoother for the current tracks. The track detail panel has **Crops** and **Plots** tabs; Plots compares raw and smoothed positions and shows estimated and measured speeds, highlighting measurements over 10 m/s. In homography playback, raw markers are rendered at 50% opacity while smoothed markers use solid role colors.
