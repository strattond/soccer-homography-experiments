"""FastAPI port of workspace API routes (parallel stack during migration).

Mirrors the contract in Flask's `routes/workspace.py`: status codes, JSON shapes,
and side effects on ApplicationWorkspace must remain identical. State is reached via
`request.app.state.workspace`, which create_app populates.
"""

from __future__ import annotations

import json
import mimetypes
import os

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException, Request, Response
from starlette.responses import FileResponse

from soccer_homography.data.dataTypes import Point2D
from soccer_homography.inference.crop_inference import (
    loadIdentificationPrompt,
    saveIdentificationPrompt,
)
from soccer_homography.field.line_detector import LineDetector
from soccer_homography.web.constants import DETECTOR_PROFILES
from soccer_homography.web.session import decode_session

router = APIRouter()


def _workspace(request: Request):
  return request.app.state.workspace


def point_value(payload: dict, key: str) -> Point2D:
  value = payload.get(key)
  if not isinstance(value, dict):
    raise ValueError(f"{key} must contain x and y coordinates.")
  x = value.get("x")
  y = value.get("y")
  if isinstance(x, bool) or not isinstance(x, (int, float)):
    raise ValueError(f"{key}.x must be numeric.")
  if isinstance(y, bool) or not isinstance(y, (int, float)):
    raise ValueError(f"{key}.y must be numeric.")
  return Point2D(float(x), float(y))


@router.get("/api/state")
async def api_state(request: Request, frame: str | None = None):
  workspace = _workspace(request)
  with workspace.lock:
    if frame is not None:
      if not frame.isdecimal():
        raise ValueError("frame must be a non-negative integer.")
      frame_idx = int(frame)
      if workspace.video_data is None or frame_idx >= workspace.video_data.frames:
        raise ValueError(f"Frame {frame_idx} is outside the loaded video.")
      workspace.current_frame = frame_idx

  session = decode_session(request.cookies.get("sh_session"), request.app.state.secret_key) or {}
  state = workspace.snapshot()
  state["csrf_token"] = session.get("csrf_token", "")
  state["job"] = request.app.state.jobs.status()
  return state


@router.get("/api/frame-state/{frame_index:int}")
async def api_frame_state(request: Request, frame_index: int):
  workspace = _workspace(request)
  if frame_index < 0 or workspace.video_data is None or frame_index >= workspace.video_data.frames:
    raise ValueError(f"Frame {frame_index} is outside the loaded video.")
  with workspace.lock:
    workspace.current_frame = frame_index
    snapshot = workspace.frame_snapshot()
  return snapshot


@router.get("/api/clips")
async def api_clips(request: Request):
  workspace = _workspace(request)
  return workspace.clips()


@router.post("/api/clips/load", status_code=202)
async def api_load_clip(request: Request):
  payload = await request.json()
  clip_id = payload.get("clip_id") if isinstance(payload, dict) else None
  if isinstance(clip_id, bool) or not isinstance(clip_id, int) or clip_id < 1:
    raise ValueError("clip_id must be an integer >=1.")

  jobs = getattr(_workspace(request), "jobs", None) or request.app.state.jobs
  return jobs.start_clip_load(clip_id)


@router.get("/api/pitch.png")
async def api_pitch(request: Request):
  workspace = _workspace(request)
  with workspace.lock:
    pitch = workspace.state.pitch.empty.copy()
  encoded, image = cv2.imencode(".png", pitch)
  if not encoded:
    raise RuntimeError("Could not encode the pitch image.")
  return Response(image.tobytes(), media_type="image/png")


@router.get("/api/frame/{frame_index}.jpg")
async def api_frame(request: Request, frame_index: int):
  workspace = _workspace(request)
  jpeg_bytes = workspace.frame_jpeg(frame_index)
  return Response(jpeg_bytes, media_type="image/jpeg")


@router.get("/api/video/stream")
async def api_video_stream(request: Request):
  """Serve the loaded clip as a file for native <video> playback.

  Starlette's FileResponse honours Range headers (206 + Accept-Ranges), which is
  what browsers need to seek within the source video without re-uploading frames.
  The absolute server path stays in state; only bytes are exposed here.
  """
  workspace = _workspace(request)
  with workspace.lock:
    video_file = workspace.state.videoFile
  if not video_file or not os.path.isfile(video_file):
    raise HTTPException(status_code=404, detail="No video clip is loaded.")

  mime, _ = mimetypes.guess_type(video_file)
  return FileResponse(
      video_file,
      media_type=mime or "video/mp4",
      headers={"Accept-Ranges": "bytes"},
  )


@router.post("/api/calibration/points")
async def api_add_calibration_point(request: Request):
  payload = await request.json()
  image = point_value(payload, "image")
  world = point_value(payload, "world")
  workspace = _workspace(request)
  workspace.add_calibration_pair(image, world)
  return workspace.snapshot()


@router.patch("/api/calibration/points/{index:int}")
async def api_update_calibration_point(request: Request, index: int):
  payload = await request.json()
  coordinate = payload.get("coordinate")
  if coordinate not in ("image", "world"):
    raise ValueError("Coordinate must be 'image' or 'world'.")
  point = payload.get("point")
  if not isinstance(point, dict):
    raise ValueError("point must contain x and y coordinates.")
  x = point.get("x")
  y = point.get("y")
  if isinstance(x, bool) or not isinstance(x, (int, float)):
    raise ValueError("point.x must be numeric.")
  if isinstance(y, bool) or not isinstance(y, (int, float)):
    raise ValueError("point.y must be numeric.")
  workspace = _workspace(request)
  workspace.update_calibration_point(index, coordinate, Point2D(float(x), float(y)))
  return workspace.snapshot()


@router.delete("/api/calibration/points/{index:int}")
async def api_delete_calibration_point(request: Request, index: int):
  workspace = _workspace(request)
  workspace.delete_calibration_point(index)
  return workspace.snapshot()


@router.post("/api/calibration/compute")
async def api_compute_calibration(request: Request):
  payload = await request.json()
  fit_all = payload.get("fit_all")
  if not isinstance(fit_all, bool):
    raise ValueError("fit_all must be a boolean.")
  workspace = _workspace(request)
  with workspace.lock:
    workspace.state.imgOpts.fitAllHomographyPoints = fit_all
    workspace.compute_homography()
  return workspace.snapshot()


IMAGE_BOOLEAN_FIELDS = {"showHough", "showProjectedField", "fitAllHomographyPoints", "preBlur", "removeSky", "edgeEnhance", "closeEdges"}
IMAGE_STRING_FIELDS = {"edgeType", "lineType"}


@router.post("/api/options")
async def api_update_options(request: Request):
  payload = await request.json()
  image_opts = payload.get("image", {}) or {}
  model_opts = payload.get("model", {}) or {}
  if not isinstance(image_opts, dict) or not isinstance(model_opts, dict):
    raise ValueError("image and model options must be objects.")

  unknown_image_fields = set(image_opts) - IMAGE_BOOLEAN_FIELDS - IMAGE_STRING_FIELDS
  if unknown_image_fields:
    raise ValueError(f"Unsupported image option: {sorted(unknown_image_fields)[0]}.")

  for key in IMAGE_BOOLEAN_FIELDS & set(image_opts):
    if not isinstance(image_opts[key], bool):
      raise ValueError("Image toggle options must be booleans.")

  if "edgeType" in image_opts and image_opts["edgeType"] not in ("Canny", "Scharr"):
    raise ValueError("edgeType must be Canny or Scharr.")
  if "lineType" in image_opts and image_opts["lineType"] not in ("Hough", "LineSegmentDetector"):
    raise ValueError("lineType must be Hough or LineSegmentDetector.")

  profile = model_opts.get("detector_profile")
  crop_count = model_opts.get("crops_per_segment")
  identification_model = model_opts.get("identification_model")
  prompt = model_opts.get("identification_prompt")
  smoother = model_opts.get("smoother")

  if profile is not None and profile not in DETECTOR_PROFILES:
    raise ValueError("Unsupported detector profile.")
  if crop_count is not None and (isinstance(crop_count, bool) or not isinstance(crop_count, int) or not 1 <= crop_count <= 50):
    raise ValueError("crops_per_segment must be an integer from 1 to 50.")
  if identification_model is not None and identification_model not in ("CLIP", "VLM"):
    raise ValueError("identification_model must be CLIP or VLM.")
  if prompt is not None and (not isinstance(prompt, str) or not prompt.strip()):
    raise ValueError("identification_prompt cannot be empty.")

  workspace = _workspace(request)
  with workspace.lock:
    for key, value in image_opts.items():
      setattr(workspace.state.imgOpts, key, value)
    if profile is not None:
      size, engine, img_size, batch_size = DETECTOR_PROFILES[profile]
      workspace.state.mdlOpts.size = size
      workspace.state.mdlOpts.engine = engine
      workspace.state.mdlOpts.imgSz = img_size
      workspace.state.mdlOpts.batchSize = batch_size
    if crop_count is not None:
      workspace.crops_per_segment = crop_count
    if identification_model is not None:
      workspace.identification_model = identification_model

  if smoother is not None:
    workspace.set_smoother(smoother)
  if prompt is not None:
    saveIdentificationPrompt(prompt)
  return workspace.snapshot()


@router.get("/api/options/hough/{frame_index:int}")
async def api_hough_lines(request: Request, frame_index: int):
  workspace = _workspace(request)
  with workspace.lock:
    options = workspace.state.imgOpts
    if not options.showHough:
      return {"lines": []}
    encoded = workspace.frame_jpeg(frame_index)
  image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
  if image is None:
    raise RuntimeError("Could not decode the requested video frame.")
  gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
  lines = LineDetector(options).getLines(gray)
  coordinates = [] if lines is None else lines.reshape(-1, 4).tolist()
  return {"lines": coordinates}


@router.get("/api/identification-prompt")
async def api_get_identification_prompt():
  return {"prompt": loadIdentificationPrompt()}


@router.post("/api/calibration/save")
async def api_save_calibration(request: Request):
  workspace = _workspace(request)
  homography_id = workspace.save_homography()
  return {"homography_id": homography_id}


@router.get("/api/calibration/export")
async def api_export_calibration(request: Request):
  workspace = _workspace(request)
  with workspace.lock:
    payload = workspace.state.data.to_dict()
  return Response(
    json.dumps(payload, indent=2).encode("utf-8"),
    media_type="application/json",
    headers={"Content-Disposition": "attachment; filename=homography.json"},
  )


@router.post("/api/calibration/import")
async def api_import_calibration(request: Request):
  payload = await request.json()
  homography = payload.get("homography")
  if not isinstance(homography, dict):
    raise ValueError("A homography JSON object is required.")
  workspace = _workspace(request)
  with workspace.lock:
    workspace.state.data.load_dict(homography)
    workspace.compute_homography()
    homography_id = workspace.save_homography()
  return {"homography_id": homography_id, "state": workspace.snapshot()}