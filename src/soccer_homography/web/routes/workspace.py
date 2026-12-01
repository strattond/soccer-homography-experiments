import json

import cv2
import numpy as np
from flask import Blueprint, Response, jsonify, request, session

from soccer_homography.LineDetector import LineDetector
from soccer_homography.inference.crop_inference import loadIdentificationPrompt, saveIdentificationPrompt
from soccer_homography.web.constants import DETECTOR_PROFILES
from soccer_homography.web.context import app_workspace, jobs
from soccer_homography.web.request_utils import integer, object_payload, point_value

blueprint = Blueprint( "workspace_api", __name__ )


@blueprint.get( "/api/state" )
def api_state():
  raw_frame = request.args.get( "frame" )
  if raw_frame is not None:
    if not raw_frame.isdecimal():
      raise ValueError( "frame must be a non-negative integer." )
    frame = int( raw_frame )
    if app_workspace.video_data is None or frame >= app_workspace.video_data.frames:
      raise ValueError( f"Frame {frame} is outside the loaded video." )
    with app_workspace.lock:
      app_workspace.current_frame = frame
  state = app_workspace.snapshot()
  state[ "csrf_token" ] = session[ "csrf_token" ]
  state[ "job" ] = jobs.status()
  return jsonify( state )


@blueprint.get( "/api/frame-state/<int:frame_index>" )
def api_frame_state( frame_index: int ):
  if frame_index < 0 or app_workspace.video_data is None or frame_index >= app_workspace.video_data.frames:
    raise ValueError( f"Frame {frame_index} is outside the loaded video." )
  with app_workspace.lock:
    app_workspace.current_frame = frame_index
    return jsonify( app_workspace.frame_snapshot() )


@blueprint.get( "/api/clips" )
def api_clips():
  return jsonify( app_workspace.clips() )


@blueprint.post( "/api/clips/load" )
def api_load_clip():
  payload = object_payload()
  jobs.load_clip( integer( payload, "clip_id", minimum=1 ) )
  return jsonify( app_workspace.snapshot() )


@blueprint.get( "/api/frame/<int:frame_index>.jpg" )
def api_frame( frame_index: int ):
  return Response( app_workspace.frame_jpeg( frame_index ), mimetype="image/jpeg" )


@blueprint.get( "/api/pitch.png" )
def api_pitch():
  with app_workspace.lock:
    pitch = app_workspace.state.pitch.empty
    encoded, image = cv2.imencode( ".png", pitch )
    if not encoded:
      raise RuntimeError( "Could not encode the pitch image." )
    return Response( image.tobytes(), mimetype="image/png" )


@blueprint.post( "/api/calibration/points" )
def api_add_calibration_point():
  payload = object_payload()
  image = point_value( payload, "image" )
  world = point_value( payload, "world" )
  app_workspace.add_calibration_pair( image, world )
  return jsonify( app_workspace.snapshot() )


@blueprint.patch( "/api/calibration/points/<int:index>" )
def api_update_calibration_point( index: int ):
  payload = object_payload()
  coordinate = payload.get( "coordinate" )
  if coordinate not in ( "image", "world" ):
    raise ValueError( "Coordinate must be 'image' or 'world'." )
  point = point_value( payload, "point" )
  app_workspace.update_calibration_point( index, coordinate, point )
  return jsonify( app_workspace.snapshot() )


@blueprint.delete( "/api/calibration/points/<int:index>" )
def api_delete_calibration_point( index: int ):
  app_workspace.delete_calibration_point( index )
  return jsonify( app_workspace.snapshot() )


@blueprint.post( "/api/calibration/compute" )
def api_compute_calibration():
  payload = object_payload()
  fit_all = payload.get( "fit_all" )
  if not isinstance( fit_all, bool ):
    raise ValueError( "fit_all must be a boolean." )
  with app_workspace.lock:
    app_workspace.state.imgOpts.fitAllHomographyPoints = fit_all
    app_workspace.compute_homography()
  return jsonify( app_workspace.snapshot() )


@blueprint.post( "/api/options" )
def api_update_options():
  payload = object_payload()
  image = payload.get( "image", {} )
  model = payload.get( "model", {} )
  if not isinstance( image, dict ) or not isinstance( model, dict ):
    raise ValueError( "image and model options must be objects." )
  image_boolean_fields = {
      "showHough",
      "showProjectedField",
      "fitAllHomographyPoints",
      "preBlur",
      "removeSky",
      "edgeEnhance",
      "closeEdges",
  }
  image_string_fields = { "edgeType", "lineType" }
  unknown_image_fields = set( image ) - image_boolean_fields - image_string_fields
  if unknown_image_fields:
    raise ValueError( f"Unsupported image option: {sorted( unknown_image_fields )[0]}." )
  if any( not isinstance( image.get( key ), bool ) for key in image_boolean_fields if key in image ):
    raise ValueError( "Image toggle options must be booleans." )
  if "edgeType" in image and image[ "edgeType" ] not in ( "Canny", "Scharr" ):
    raise ValueError( "edgeType must be Canny or Scharr." )
  if "lineType" in image and image[ "lineType" ] not in ( "Hough", "LineSegmentDetector" ):
    raise ValueError( "lineType must be Hough or LineSegmentDetector." )
  profile = model.get( "detector_profile" )
  if profile is not None and profile not in DETECTOR_PROFILES:
    raise ValueError( "Unsupported detector profile." )
  crop_count = model.get( "crops_per_segment" )
  if crop_count is not None and ( isinstance( crop_count, bool ) or not isinstance( crop_count, int ) or not 1 <= crop_count <= 50 ):
    raise ValueError( "crops_per_segment must be an integer from 1 to 50." )
  identification_model = model.get( "identification_model" )
  if identification_model is not None and identification_model not in ( "CLIP", "VLM" ):
    raise ValueError( "identification_model must be CLIP or VLM." )
  prompt = model.get( "identification_prompt" )
  if prompt is not None and ( not isinstance( prompt, str ) or not prompt.strip() ):
    raise ValueError( "identification_prompt cannot be empty." )
  smoother = model.get( "smoother" )
  with app_workspace.lock:
    for key, value in image.items():
      setattr( app_workspace.state.imgOpts, key, value )
    if profile is not None:
      size, engine, img_size, batch_size = DETECTOR_PROFILES[ profile ]
      app_workspace.state.mdlOpts.size = size
      app_workspace.state.mdlOpts.engine = engine
      app_workspace.state.mdlOpts.imgSz = img_size
      app_workspace.state.mdlOpts.batchSize = batch_size
    if crop_count is not None:
      app_workspace.crops_per_segment = crop_count
    if identification_model is not None:
      app_workspace.identification_model = identification_model
  if smoother is not None:
    app_workspace.set_smoother( smoother )
  if prompt is not None:
    saveIdentificationPrompt( prompt )
  return jsonify( app_workspace.snapshot() )


@blueprint.get( "/api/options/hough/<int:frame_index>" )
def api_hough_lines( frame_index: int ):
  with app_workspace.lock:
    options = app_workspace.state.imgOpts
    if not options.showHough:
      return jsonify( { "lines": []} )
    encoded = app_workspace.frame_jpeg( frame_index )
    image = cv2.imdecode( np.frombuffer( encoded, dtype=np.uint8 ), cv2.IMREAD_COLOR )
    if image is None:
      raise RuntimeError( "Could not decode the requested video frame." )
    gray = cv2.cvtColor( image, cv2.COLOR_BGR2GRAY )
    lines = LineDetector( options ).getLines( gray )
    coordinates = [] if lines is None else lines.reshape( -1, 4 ).tolist()
    return jsonify( { "lines": coordinates} )


@blueprint.get( "/api/identification-prompt" )
def api_get_identification_prompt():
  return jsonify( { "prompt": loadIdentificationPrompt()} )


@blueprint.post( "/api/calibration/save" )
def api_save_calibration():
  homography_id = app_workspace.save_homography()
  return jsonify( { "homography_id": homography_id} )


@blueprint.get( "/api/calibration/export" )
def api_export_calibration():
  with app_workspace.lock:
    payload = app_workspace.state.data.to_dict()
  return Response(
      json.dumps( payload, indent=2 ),
      mimetype="application/json",
      headers={ "Content-Disposition": "attachment; filename=homography.json"},
  )


@blueprint.post( "/api/calibration/import" )
def api_import_calibration():
  payload = object_payload()
  homography = payload.get( "homography" )
  if not isinstance( homography, dict ):
    raise ValueError( "A homography JSON object is required." )
  with app_workspace.lock:
    app_workspace.state.data.load_dict( homography )
    app_workspace.compute_homography()
    homography_id = app_workspace.save_homography()
  return jsonify( { "homography_id": homography_id, "state": app_workspace.snapshot()} )
