"""FastAPI port of maintenance API routes (parallel stack during migration).

Mirrors the contract in Flask's `routes/maintenance.py`: status codes, JSON shapes and DB side
effects must remain identical. State is reached via `request.app.state.workspace`.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import cv2
import duckdb
from fastapi import APIRouter, Request, Response

from soccer_homography.db import (
    Camera,
    ClipDB,
    Match,
    Video,
    deleteVideo,
    ensureGenericPersons,
    getCameraByID,
    importSquadiDivision,
    listCameras,
    listClips,
    listMatches,
    listPersons,
    listVideos,
    parseMatchDate,
    reorderClips,
    upsertCamera,
    upsertClip,
    upsertMatch,
    upsertVideo,
)
from soccer_homography.core.workspace import ApplicationWorkspace

from .payload_utils import (
  integer,
  json_object,
  optional_string,
  required_string,
)

router = APIRouter()


def _workspace(request: Request) -> ApplicationWorkspace:
  return request.app.state.workspace


@router.get("/api/maintenance")
async def api_maintenance(request: Request):
  workspace = _workspace(request)
  with workspace.lock:
    conn = workspace.connection()
    videos = listVideos(conn)
    matches = listMatches(conn)
    cameras = listCameras(conn)
    videos_by_id = {item.id: item for item in videos}
    matches_by_id = {item.id: item for item in matches}
    cameras_by_id = {item.id: item for item in cameras}
    return {
        "videos": [
            {
                "id": item.id,
                "file": item.file
            } for item in videos
        ],
        "matches": [
            {
                "id": item.id,
                "date": item.date.isoformat(" ") if item.date else "",
                "home": item.home,
                "away": item.away,
                "division": item.division,
            } for item in matches
        ],
        "cameras": [
            {
                "id": item.id,
                "name": item.name
            } for item in cameras
        ],
        "clips": [
            {
                "id": item.id,
                "video_id": item.video_id,
                "match_id": item.match_id,
                "camera_id": item.camera_id,
                "sequence": item.sequence,
                "video": videos_by_id[item.video_id].file if item.video_id in videos_by_id else f"Video {item.video_id}",
                "match": (f"{matches_by_id[item.match_id].home} v {matches_by_id[item.match_id].away}" if item.match_id in matches_by_id else f"Match {item.match_id}"),
                "camera": cameras_by_id[item.camera_id].name if item.camera_id in cameras_by_id else f"Camera {item.camera_id}",
            } for item in listClips(conn)
        ],
        "persons": [
            {
                "id": item.id,
                "first_name": item.first_name,
                "last_name": item.last_name
            } for item in listPersons(conn)
        ],
    }


@router.post("/api/maintenance/videos", status_code=201)
async def api_add_video(request: Request):
  payload = await json_object(request)
  workspace = _workspace(request)
  filename = payload.get("file")
  if not isinstance(filename, str) or not filename.strip():
    raise ValueError("A server-side video file path is required.")
  capture = cv2.VideoCapture(filename)
  opened = capture.isOpened()
  capture.release()
  if not opened:
    raise ValueError("OpenCV could not open the selected video file.")
  with workspace.lock:
    upsertVideo(workspace.connection(), Video(0, filename.strip()))
    workspace.connection().commit()
  return {"saved": True}


@router.delete("/api/maintenance/videos/{video_id:int}")
async def api_delete_video(request: Request, video_id: int):
  workspace = _workspace(request)
  with workspace.lock:
    conn = workspace.connection()
    try:
      deleteVideo(conn, video_id)
      conn.commit()
    except duckdb.ConstraintException:
      return Response(
          json.dumps({"error": "Remove the video's clips before removing the video."}).encode(),
          status_code=409,
          media_type="application/json",
      )
  return {"deleted": True}


@router.post("/api/maintenance/matches", status_code=201)
async def api_save_match(request: Request):
  payload = await json_object(request)
  workspace = _workspace(request)
  with workspace.lock:
    match = Match(
        id=integer(payload, "id", minimum=0, default=0),
        date=parseMatchDate(optional_string(payload, "date")),
        home=required_string(payload, "home"),
        away=required_string(payload, "away"),
        division=required_string(payload, "division"),
    )
    result = upsertMatch(workspace.connection(), match)
    workspace.connection().commit()
  return {"id": result.id}


@router.post("/api/maintenance/cameras", status_code=201)
async def api_save_camera(request: Request):
  payload = await json_object(request)
  workspace = _workspace(request)
  with workspace.lock:
    conn = workspace.connection()
    camera = Camera(
        integer(payload, "id", minimum=0, default=0),
        required_string(payload, "name"),
    )
    existing = getCameraByID(conn, camera.id) if camera.id > 0 else None
    referenced_clips = listClips(conn, camera_id=camera.id) if existing is not None else []
    try:
      if existing is not None and existing.name == camera.name:
        result = existing
      elif existing is not None and referenced_clips:
        result = _rename_referenced_camera(conn, camera, referenced_clips)
      else:
        result = upsertCamera(conn, camera)
        conn.commit()
    except duckdb.ConstraintException:
      return Response(
          json.dumps({"error": "A camera with that name already exists or is still referenced."}).encode(),
          status_code=409,
          media_type="application/json",
      )
  return {"id": result.id}


@router.post("/api/maintenance/clips", status_code=201)
async def api_add_clip(request: Request):
  payload = await json_object(request)
  workspace = _workspace(request)
  raw_video_ids = payload.get("video_ids")
  if raw_video_ids is None:
    video_ids = [integer(payload, "video_id", minimum=1)]
  else:
    if not isinstance(raw_video_ids, list) or not raw_video_ids or any(isinstance(item, bool) or not isinstance(item, int) or item < 1 for item in raw_video_ids):
      raise ValueError("video_ids must be a non-empty array of positive video IDs.")
    if len(set(raw_video_ids)) != len(raw_video_ids):
      raise ValueError("video_ids must not contain duplicates.")
    video_ids = raw_video_ids
  match_id = integer(payload, "match_id", minimum=1)
  camera_id = integer(payload, "camera_id", minimum=1)
  with workspace.lock:
    conn = workspace.connection()
    existing = listClips(conn, match_id=match_id, camera_id=camera_id)
    existing_video_ids = {clip.video_id for clip in existing}
    known_video_ids = {video.id for video in listVideos(conn)}
    missing_ids = [video_id for video_id in video_ids if video_id not in known_video_ids]
    if missing_ids:
      raise ValueError(f"Video {missing_ids[0]} was not found.")
    to_add = [video_id for video_id in video_ids if video_id not in existing_video_ids]
    next_sequence = max((clip.sequence for clip in existing), default=-1) + 1
    conn.execute("BEGIN TRANSACTION")
    try:
      added = [upsertClip(conn, ClipDB(0, video_id, match_id, camera_id, next_sequence + offset)) for offset, video_id in enumerate(to_add)]
      conn.commit()
    except Exception:
      conn.rollback()
      raise
  return {
      "clips": [
          {
              "id": clip.id,
              "sequence": clip.sequence
          } for clip in added
      ],
      "skipped": len(video_ids) - len(added),
  }


@router.put("/api/maintenance/clips/order")
async def api_reorder_clips(request: Request):
  payload = await json_object(request)
  workspace = _workspace(request)
  clip_ids = payload.get("clip_ids")
  if not isinstance(clip_ids, list) or any(isinstance(item, bool) or not isinstance(item, int) for item in clip_ids):
    raise ValueError("clip_ids must be an array of clip IDs.")
  with workspace.lock:
    conn = workspace.connection()
    clips = listClips(
        conn,
        match_id=integer(payload, "match_id", minimum=1),
        camera_id=integer(payload, "camera_id", minimum=1),
    )
    by_id = {clip.id: clip for clip in clips}
    if set(clip_ids) != set(by_id) or len(clip_ids) != len(by_id):
      raise ValueError("The submitted clip order must include each filtered clip exactly once.")
    reorderClips(conn, [ClipDB(by_id[clip_id].id, 0, 0, 0, sequence) for sequence, clip_id in enumerate(clip_ids)])
  return {"saved": True}


@router.post("/api/maintenance/generic-people")
async def api_ensure_generic(request: Request):
  workspace = _workspace(request)
  with workspace.lock:
    people = ensureGenericPersons(workspace.connection())
  return {"count": len(people)}


@router.post("/api/maintenance/import-squadi")
async def api_import_squadi(request: Request):
  from squadi_data import data as squadi_data
  from squadi_data.fixed import loadDivisionData

  workspace = _workspace(request)
  form = await request.form()
  details_file = form.get("matchDetails")
  results_file = form.get("results")
  if details_file is None or getattr(details_file, "filename", None) != "matchDetails.json":
    raise ValueError("Upload a file named matchDetails.json.")
  with tempfile.TemporaryDirectory(prefix="soccer-homography-import-") as directory:
    details_path = Path(directory) / "matchDetails.json"
    contents = await details_file.read()
    details_path.write_bytes(contents)
    results_name = getattr(results_file, "filename", "") if results_file is not None else ""
    if results_file is not None and results_name:
      results_contents = await results_file.read()
      (Path(directory) / "results.json").write_bytes(results_contents)
    found, details = loadDivisionData(Path(directory), "matchDetails.json")
    if not found or not details.data:
      raise ValueError("The uploaded file contains no division match details.")
    raw_index = str(form.get("division_index", ""))
    if not raw_index.isdecimal():
      raise ValueError("division_index must be a non-negative integer.")
    division_index = int(raw_index)
    if division_index >= len(details.data):
      raise ValueError("The selected division does not exist in the uploaded file.")
    division = details.data[division_index]
    match_teams: dict[int, tuple[str, str]] = {}
    results_path = Path(directory) / "results.json"
    if results_path.exists():
      raw_results = squadi_data.shared.loadJson(Path(directory), "results.json") or []
      if not isinstance(raw_results, list) or any(not isinstance(item, dict) for item in raw_results):
        raise ValueError("results.json must contain a list of division results.")
      results = [squadi_data.shared.from_dict(squadi_data.DivisionResults, item) for item in raw_results]
      for result_division in results:
        if result_division.div.divisionId == division.div.divisionId:
          for round_fixtures in result_division.rounds:
            for fixture in round_fixtures.matches:
              match_teams[int(fixture.id)] = (fixture.home, fixture.away)
    with workspace.lock:
      result = importSquadiDivision(workspace.connection(), division, match_teams)
  return {
      "matches_created": result.matches_created,
      "persons_created": result.persons_created,
      "participations_created": result.participations_created,
      "participations_updated": result.participations_updated,
      "errors": result.errors,
  }


def _rename_referenced_camera(
    conn: duckdb.DuckDBPyConnection,
    camera: Camera,
    referenced_clips: list[ClipDB],
) -> Camera:
  conn.begin()
  try:
    replacement = upsertCamera(conn, Camera(0, camera.name))
    clips_by_match = {match_id: listClips(conn, match_id=match_id, camera_id=replacement.id) for match_id in {clip.match_id for clip in referenced_clips}}
    minimum_sequence = min((clip.sequence for clip in referenced_clips), default=0)
    temporary_sequence = minimum_sequence - len(referenced_clips) - 1
    for offset, clip in enumerate(referenced_clips):
      conn.execute(
          "UPDATE clips SET camera_id = ?, sequence = ? WHERE id = ?",
          [replacement.id, temporary_sequence - offset, clip.id],
      )

    for match_id, existing_clips in clips_by_match.items():
      moved = sorted(
          (clip for clip in referenced_clips if clip.match_id == match_id),
          key=lambda item: (item.sequence, item.id),
      )
      combined = existing_clips + moved
      temporary_sequence = min((clip.sequence for clip in combined), default=0) - len(combined) - 1
      for offset, clip in enumerate(combined):
        conn.execute(
            "UPDATE clips SET sequence = ? WHERE id = ?",
            [temporary_sequence - offset, clip.id],
        )
      for sequence, clip in enumerate(combined):
        conn.execute("UPDATE clips SET sequence = ? WHERE id = ?", [sequence, clip.id])

    conn.commit()
  except Exception:
    conn.rollback()
    raise

  try:
    conn.begin()
    if referenced_clips:
      conn.execute("DELETE FROM cameras WHERE id = ?", [camera.id])
    conn.commit()
  except Exception:
    conn.rollback()
    try:
      conn.begin()
      for clip in referenced_clips:
        conn.execute(
            "UPDATE clips SET camera_id = ?, sequence = ? WHERE id = ?",
            [camera.id, clip.sequence, clip.id],
        )
      conn.execute("DELETE FROM cameras WHERE id = ?", [replacement.id])
      conn.commit()
    except Exception as rollback_error:
      conn.rollback()
      raise RuntimeError("Camera rename failed and its changes could not be rolled back.") from rollback_error
    raise
  return replacement