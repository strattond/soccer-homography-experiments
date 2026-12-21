"""FastAPI port of tracking API routes (parallel stack during migration).

Mirrors the contract in Flask's `routes/tracking.py`: status codes, JSON shapes and side
effects must remain identical. Job/event state is reached via `request.app.state`.
"""

from __future__ import annotations

import json

from fastapi import APIRouter, HTTPException, Query, Request, Response

from soccer_homography.web.constants import ROLE_VALUES
from soccer_homography.web.log_buffer import web_log_handler
from soccer_homography.core.workspace import ApplicationWorkspace

from .payload_utils import (
  as_point,
  integer,
  json_object,
  point_value,
)

router = APIRouter()


def _workspace(request: Request) -> ApplicationWorkspace:
  return request.app.state.workspace


@router.post("/api/jobs/detection", status_code=202)
async def api_detection(request: Request):
  payload = await json_object(request)
  jobs = request.app.state.jobs
  return jobs.start_detection(
      integer(payload, "start", minimum=0),
      integer(payload, "end", minimum=0),
  )


@router.post("/api/jobs/tracking", status_code=202)
async def api_tracking(request: Request):
  payload = await json_object(request)
  jobs = request.app.state.jobs
  return jobs.start_tracking(
      integer(payload, "start", minimum=0),
      integer(payload, "end", minimum=0),
  )


@router.post("/api/jobs/crops", status_code=202)
async def api_collect_crops(request: Request):
  payload = await json_object(request)
  jobs = request.app.state.jobs
  count = integer(payload, "max_crops", minimum=1, default=6)
  return jobs.start_crops(count)


@router.post("/api/jobs/identification", status_code=202)
async def api_identification(request: Request):
  from soccer_homography.inference.crop_inference import (
      loadIdentificationPrompt,
      saveIdentificationPrompt,
  )

  payload = await json_object(request)
  jobs = request.app.state.jobs
  prompt = str(payload.get("prompt", loadIdentificationPrompt())).strip()
  model = payload.get("model", "CLIP")
  if model == "VLM":
    saveIdentificationPrompt(prompt)
  segment_start_value = payload.get("segment_start")
  if segment_start_value is not None and (isinstance(segment_start_value, bool) or not isinstance(segment_start_value, int)):
    raise ValueError("segment_start must be an integer.")
  return jobs.start_identification(
      integer(payload, "track_id", minimum=1),
      integer(payload, "frame", minimum=0),
      str(model),
      prompt,
      segment_start=None if segment_start_value is None else int(segment_start_value),
  )


@router.post("/api/identification-prompt")
async def api_save_identification_prompt(request: Request):
  from soccer_homography.inference.crop_inference import saveIdentificationPrompt

  payload = await json_object(request)
  prompt = payload.get("prompt")
  if not isinstance(prompt, str) or not prompt.strip():
    raise ValueError("The identification prompt cannot be empty.")
  saveIdentificationPrompt(prompt)
  return {"prompt": prompt.strip()}


@router.post("/api/jobs/heatmap", status_code=202)
async def api_heatmap(request: Request):
  jobs = request.app.state.jobs
  return jobs.start_heatmap()


@router.post("/api/jobs/export", status_code=202)
async def api_export(request: Request):
  payload = await json_object(request)
  jobs = request.app.state.jobs
  full_clip_range = payload.get("full_clip_range", False)
  include_heatmap = payload.get("include_heatmap", True)
  if not isinstance(full_clip_range, bool) or not isinstance(include_heatmap, bool):
    raise ValueError("full_clip_range and include_heatmap must be booleans.")
  return jobs.start_export(
      integer(payload, "start", minimum=0, default=0),
      integer(payload, "end", minimum=0, default=0),
      str(payload.get("format", "mp4")),
      include_heatmap,
      full_clip_range,
  )


@router.get("/api/exports/{job_id}")
async def api_download_export(request: Request, job_id: str):
  from fastapi.responses import FileResponse

  jobs = request.app.state.jobs
  if not job_id.isalnum():
    raise HTTPException(status_code=404, detail="Not found")
  path = jobs.export_path(job_id)
  if not path.is_file():
    raise OSError(f"Export file {path.name} was not found.")
  return FileResponse(path, filename=path.name)


@router.get("/api/jobs")
async def api_job_status(request: Request):
  jobs = request.app.state.jobs
  return {"job": jobs.status()}


def _wire_snapshot(job: dict | None) -> dict | None:
  """Return a JSON-safe copy of a job snapshot for the event stream (drops `result`)."""
  if job is None:
    return None
  wire = dict(job)
  wire.pop("result", None)
  return wire


@router.get("/api/jobs/events")
async def api_job_events(request: Request):
  from fastapi.responses import StreamingResponse

  events = request.app.state.events
  jobs = request.app.state.jobs
  initial_frames: list[str] = []
  snapshot = jobs.status()
  if snapshot is not None:
    initial_frames.append(f"data: {json.dumps({'event': 'job', 'job': _wire_snapshot(snapshot)}, separators=(', ', ':'))}\n\n")
  # subscribe() registers eagerly and replays the current snapshot plus any race-window event.
  stream = events.subscribe(initial_frames=initial_frames)
  return StreamingResponse(
      stream,
      media_type="text/event-stream",
      headers={"Cache-Control": "no-store, max-age=0", "X-Accel-Buffering": "no"},
  )


@router.post("/api/jobs/cancel", status_code=202)
async def api_cancel_job(request: Request):
  jobs = request.app.state.jobs
  return jobs.cancel()


@router.get("/api/logs")
async def api_logs(request: Request, after: str = Query(default="0")):
  if not after.isdecimal():
    raise ValueError("after must be a non-negative integer.")
  records, latest_id = web_log_handler.after(int(after))
  return {"records": records, "latest_id": latest_id}


@router.get("/api/heatmaps/{role}.png")
async def api_heatmap_image(request: Request, role: str):
  jobs = request.app.state.jobs
  if role not in ROLE_VALUES:
    raise HTTPException(status_code=404, detail="Not found")
  return Response(jobs.heatmap_png(role), media_type="image/png")


@router.get("/api/crops/{track_id:int}/{segment_start:int}/{frame:int}.png")
async def api_crop_image(request: Request, track_id: int, segment_start: int, frame: int):
  jobs = request.app.state.jobs
  return Response(jobs.crop_png(track_id, segment_start, frame), media_type="image/png")


@router.get("/api/crops")
async def api_crops(request: Request, track_id: str = Query(default="")):
  jobs = request.app.state.jobs
  if not track_id.isdecimal():
    raise ValueError("track_id must be a positive integer.")
  return {"crops": jobs.crops(int(track_id))}


@router.post("/api/tracks/{track_id:int}/person")
async def api_assign_person(request: Request, track_id: int):
  payload = await json_object(request)
  workspace = _workspace(request)
  frame = integer(payload, "frame", minimum=0)
  person_id = payload.get("person_id")
  if person_id is not None and (isinstance(person_id, bool) or not isinstance(person_id, int) or person_id < 1):
    raise ValueError("person_id must be a positive integer or null.")
  workspace.assign_person(track_id, frame, person_id)
  return workspace.snapshot()


@router.post("/api/tracks/{track_id:int}/split")
async def api_split_segment(request: Request, track_id: int):
  payload = await json_object(request)
  workspace = _workspace(request)
  workspace.split_segment(track_id, integer(payload, "frame", minimum=0))
  return workspace.snapshot()


@router.delete("/api/tracks")
async def api_delete_tracks(request: Request):
  jobs = request.app.state.jobs
  return jobs.delete_tracks()


@router.post("/api/tracks/{track_id:int}/identify-role")
async def api_apply_identified_role(request: Request, track_id: int):
  payload = await json_object(request)
  workspace = _workspace(request)
  frame = integer(payload, "frame", minimum=0)
  role = payload.get("role")
  if role not in ROLE_VALUES:
    raise ValueError("Unknown participation role.")
  segment_start_value = payload.get("segment_start")
  if segment_start_value is not None and (isinstance(segment_start_value, bool) or not isinstance(segment_start_value, int)):
    raise ValueError("segment_start must be an integer.")
  _apply_identified_role(
      workspace,
      track_id,
      frame,
      role,
      segment_start=None if segment_start_value is None else int(segment_start_value),
  )
  return workspace.snapshot()


@router.post("/api/participants/generic")
async def api_add_generic(request: Request):
  workspace = _workspace(request)
  count = workspace.add_generic_people()
  return {"added": count, "state": workspace.snapshot()}


@router.patch("/api/participants/{person_id:int}")
async def api_update_participant(request: Request, person_id: int):
  payload = await json_object(request)
  workspace = _workspace(request)
  role = payload.get("role")
  if role not in ROLE_VALUES:
    raise ValueError("Unknown participation role.")
  workspace.update_participant_role(person_id, role)
  return workspace.snapshot()


@router.get("/api/plots/{track_id:int}")
async def api_track_plot(request: Request, track_id: int):
  workspace = _workspace(request)
  with workspace.lock:
    track = workspace.state.tracks.get(track_id)
    if track is None:
      raise ValueError(f"Track {track_id} was not found.")
    return {
        "track_id":
            track_id,
        "frames": [
            {
                "frame": box.frame,
                "raw_position": as_point(track.raw_position, index),
                "raw_velocity": as_point(track.raw_velocity, index),
                "filtered_position": as_point(track.filtered_position, index),
                "filtered_velocity": as_point(track.filtered_velocity, index),
            } for index, box in enumerate(track.boxes)
        ],
    }


def _apply_identified_role(
    workspace: ApplicationWorkspace,
    track_id: int,
    frame: int,
    role,
    *,
    segment_start: int | None = None,
) -> None:
  with workspace.lock:
    track = workspace.state.tracks.get(track_id)
    if track is None or len(track.segments) == 0:
      raise ValueError(f"Track {track_id} was not found.")
    if segment_start is not None:
      # An explicit segment origin guards against applying a role to the
      # wrong segment when tracking has switched identities across a split.
      segment = next((item for item in track.segments if item.frame_start == int(segment_start)), None)
      if segment is None:
        raise ValueError(f"Track {track_id} has no segment that starts at frame {segment_start}.")
    else:
      segment = track.segmentAt(frame)
    if segment is None:
      raise ValueError(f"Track {track_id} has no segment at frame {frame}.")
    if role in ("home_player", "home_goalkeeper", "away_player", "away_goalkeeper"):
      assigned_ids = {item.person_id for other_track in workspace.state.tracks.values() for item in other_track.segments if item.person_id is not None and not (other_track is track and item is segment)}
      participant = next(
          (item for item in workspace.connection_participants() if item.is_placeholder and item.role == role and item.person_id.id not in assigned_ids),
          None,
      )
      if participant is None:
        raise ValueError(f"No unassigned generic participant is available for {role.replace('_', ' ')}.")
      workspace.assign_person(track_id, frame, participant.person_id.id)
      return
    if segment.person_id is None:
      raise ValueError("Assign a participant to the segment before applying this role.")
    workspace.update_participant_role(segment.person_id, role)