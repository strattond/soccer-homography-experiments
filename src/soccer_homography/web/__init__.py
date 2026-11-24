from __future__ import annotations

import argparse
import hmac
import json
import logging
import os
import tempfile
import threading
from pathlib import Path
from typing import Any

import cv2
import duckdb
import numpy as np
from flask import (
  Flask,
  Response,
  abort,
  jsonify,
  redirect,
  render_template,
  request,
  send_file,
  session,
  url_for,
)

from soccer_homography.data import ParticipationRole, Point2D, roles
from soccer_homography.db import (
  Camera,
  ClipDB,
  Match,
  Video,
  deleteVideo,
  ensureGenericPersons,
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
from soccer_homography.inference.crop_inference import (
  DEFAULT_IDENTIFICATION_PROMPT,
  loadIdentificationPrompt,
  saveIdentificationPrompt,
)
from soccer_homography.log import logger
from soccer_homography.LineDetector import LineDetector
from soccer_homography.crop_worker import deleteTrackCrops
from soccer_homography.web.jobs import ActiveJobError, WebJobManager
from soccer_homography.workspace import ApplicationWorkspace


ROLE_VALUES: tuple[ ParticipationRole, ... ] = roles
DETECTOR_PROFILES = {
  "quality": ( "x", "engine", ( 1280, 1280 ), 1 ),
  "balanced": ( "m", "pt", ( 640, 640 ), 8 ),
  "fast": ( "m", "pt", ( 320, 320 ), 8 ),
}
UNSAFE_METHODS = { "POST", "PUT", "PATCH", "DELETE" }


def create_app(
    workspace: ApplicationWorkspace | None = None,
    *,
    password: str | None = None,
    secret_key: str | None = None,
    session_cookie_secure: bool = True,
) -> Flask:
  configured_password = password if password is not None else os.getenv( "SOCCER_HOMOGRAPHY_WEB_PASSWORD" )
  configured_secret = secret_key if secret_key is not None else os.getenv( "SOCCER_HOMOGRAPHY_WEB_SECRET_KEY" )
  if not configured_password:
    raise ValueError( "Set SOCCER_HOMOGRAPHY_WEB_PASSWORD before creating the Flask app." )
  if not configured_secret:
    raise ValueError( "Set SOCCER_HOMOGRAPHY_WEB_SECRET_KEY before creating the Flask app." )

  app = Flask( __name__ )
  app.config.update(
      SECRET_KEY=configured_secret,
      SESSION_COOKIE_HTTPONLY=True,
      SESSION_COOKIE_SAMESITE="Lax",
      SESSION_COOKIE_SECURE=session_cookie_secure,
      MAX_CONTENT_LENGTH=16 * 1024 * 1024,
  )
  app_workspace = workspace or ApplicationWorkspace(
      os.getenv( "SOCCER_HOMOGRAPHY_DB", "soccer_homography.db" )
  )
  jobs = WebJobManager( app_workspace )
  app.extensions[ "soccer_homography_workspace" ] = app_workspace
  app.extensions[ "soccer_homography_jobs" ] = jobs
  app.extensions[ "soccer_homography_password" ] = configured_password

  @app.before_request
  def require_authentication() -> Response | None:
    if request.endpoint in ( "login", "login_post", "static" ):
      return None
    if not session.get( "authenticated" ):
      if request.path.startswith( "/api/" ):
        return jsonify( { "error": "Authentication required." } ), 401
      return redirect( url_for( "login" ) )
    if request.method in UNSAFE_METHODS:
      expected = session.get( "csrf_token", "" )
      supplied = request.headers.get( "X-CSRF-Token", "" )
      if not expected or not hmac.compare_digest( expected, supplied ):
        return jsonify( { "error": "Invalid or missing CSRF token." } ), 400
      job = jobs.status()
      if job is not None and job[ "status" ] == "running" and request.endpoint != "logout":
        return jsonify( { "error": f"Wait for the {job['kind']} job to finish before changing the workspace." } ), 409
    return None

  @app.after_request
  def set_security_headers( response: Response ) -> Response:
    response.headers.setdefault( "X-Content-Type-Options", "nosniff" )
    response.headers.setdefault( "X-Frame-Options", "DENY" )
    response.headers.setdefault( "Referrer-Policy", "same-origin" )
    response.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; "
        "object-src 'none'; base-uri 'self'; frame-ancestors 'none'",
    )
    return response

  @app.errorhandler( ValueError )
  def invalid_request( error: ValueError ):
    return jsonify( { "error": str( error ) } ), 400

  @app.errorhandler( ActiveJobError )
  def active_job_conflict( error: ActiveJobError ):
    return jsonify( { "error": str( error ) } ), 409

  @app.errorhandler( duckdb.Error )
  def database_error( error: duckdb.Error ):
    logger.exception( "Web request failed while accessing DuckDB." )
    return jsonify( { "error": str( error ) } ), 500

  @app.errorhandler( OSError )
  def os_error( error: OSError ):
    logger.exception( "Web request failed while accessing a local file." )
    return jsonify( { "error": str( error ) } ), 400

  @app.get( "/login" )
  def login():
    return render_template( "login.html", error=None )

  @app.post( "/login" )
  def login_post():
    submitted = request.form.get( "password", "" )
    if not hmac.compare_digest( submitted, app.extensions[ "soccer_homography_password" ] ):
      return render_template( "login.html", error="The password was not accepted." ), 401
    session.clear()
    session[ "authenticated" ] = True
    session[ "csrf_token" ] = os.urandom( 32 ).hex()
    return redirect( url_for( "index" ) )

  @app.post( "/logout" )
  def logout():
    session.clear()
    return redirect( url_for( "login" ) )

  @app.get( "/" )
  def index():
    return render_template( "index.html", csrf_token=session[ "csrf_token" ] )

  @app.get( "/api/state" )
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

  @app.get( "/api/clips" )
  def api_clips():
    return jsonify( app_workspace.clips() )

  @app.post( "/api/clips/load" )
  def api_load_clip():
    payload = object_payload()
    jobs.load_clip( integer( payload, "clip_id", minimum=1 ) )
    return jsonify( app_workspace.snapshot() )

  @app.get( "/api/frame/<int:frame_index>.jpg" )
  def api_frame( frame_index: int ):
    return Response( app_workspace.frame_jpeg( frame_index ), mimetype="image/jpeg" )

  @app.get( "/api/pitch.png" )
  def api_pitch():
    with app_workspace.lock:
      pitch = app_workspace.state.pitch.empty
      encoded, image = cv2.imencode( ".png", pitch )
      if not encoded:
        raise RuntimeError( "Could not encode the pitch image." )
      return Response( image.tobytes(), mimetype="image/png" )

  @app.post( "/api/calibration/points" )
  def api_add_calibration_point():
    payload = object_payload()
    image = point_value( payload, "image" )
    world = point_value( payload, "world" )
    app_workspace.add_calibration_pair( image, world )
    return jsonify( app_workspace.snapshot() )

  @app.patch( "/api/calibration/points/<int:index>" )
  def api_update_calibration_point( index: int ):
    payload = object_payload()
    coordinate = payload.get( "coordinate" )
    if coordinate not in ( "image", "world" ):
      raise ValueError( "Coordinate must be 'image' or 'world'." )
    point = point_value( payload, "point" )
    app_workspace.update_calibration_point( index, coordinate, point )
    return jsonify( app_workspace.snapshot() )

  @app.delete( "/api/calibration/points/<int:index>" )
  def api_delete_calibration_point( index: int ):
    app_workspace.delete_calibration_point( index )
    return jsonify( app_workspace.snapshot() )

  @app.post( "/api/calibration/compute" )
  def api_compute_calibration():
    payload = object_payload()
    fit_all = payload.get( "fit_all" )
    if not isinstance( fit_all, bool ):
      raise ValueError( "fit_all must be a boolean." )
    with app_workspace.lock:
      app_workspace.state.imgOpts.fitAllHomographyPoints = fit_all
      app_workspace.compute_homography()
    return jsonify( app_workspace.snapshot() )

  @app.post( "/api/options" )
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
    if crop_count is not None and (
        isinstance( crop_count, bool ) or not isinstance( crop_count, int ) or not 1 <= crop_count <= 50
    ):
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

  @app.get( "/api/options/hough/<int:frame_index>" )
  def api_hough_lines( frame_index: int ):
    with app_workspace.lock:
      options = app_workspace.state.imgOpts
      if not options.showHough:
        return jsonify( { "lines": [] } )
      encoded = app_workspace.frame_jpeg( frame_index )
      image = cv2.imdecode( np.frombuffer( encoded, dtype=np.uint8 ), cv2.IMREAD_COLOR )
      if image is None:
        raise RuntimeError( "Could not decode the requested video frame." )
      gray = cv2.cvtColor( image, cv2.COLOR_BGR2GRAY )
      lines = LineDetector( options ).getLines( gray )
      coordinates = [] if lines is None else lines.reshape( -1, 4 ).tolist()
      return jsonify( { "lines": coordinates } )

  @app.get( "/api/identification-prompt" )
  def api_get_identification_prompt():
    return jsonify( { "prompt": loadIdentificationPrompt() } )

  @app.post( "/api/calibration/save" )
  def api_save_calibration():
    homography_id = app_workspace.save_homography()
    return jsonify( { "homography_id": homography_id } )

  @app.get( "/api/calibration/export" )
  def api_export_calibration():
    with app_workspace.lock:
      payload = app_workspace.state.data.to_dict()
    return Response(
        json.dumps( payload, indent=2 ),
        mimetype="application/json",
        headers={ "Content-Disposition": "attachment; filename=homography.json" },
    )

  @app.post( "/api/calibration/import" )
  def api_import_calibration():
    payload = object_payload()
    homography = payload.get( "homography" )
    if not isinstance( homography, dict ):
      raise ValueError( "A homography JSON object is required." )
    with app_workspace.lock:
      app_workspace.state.data.load_dict( homography )
      app_workspace.compute_homography()
      homography_id = app_workspace.save_homography()
    return jsonify( { "homography_id": homography_id, "state": app_workspace.snapshot() } )

  @app.post( "/api/jobs/detection" )
  def api_detection():
    payload = object_payload()
    return jsonify( jobs.start_detection(
        integer( payload, "start", minimum=0 ),
        integer( payload, "end", minimum=0 ),
    ) ), 202

  @app.post( "/api/jobs/tracking" )
  def api_tracking():
    payload = object_payload()
    return jsonify( jobs.start_tracking(
        integer( payload, "start", minimum=0 ),
        integer( payload, "end", minimum=0 ),
    ) ), 202

  @app.post( "/api/jobs/crops" )
  def api_collect_crops():
    payload = object_payload()
    count = integer( payload, "max_crops", minimum=1, default=6 )
    return jsonify( jobs.start_crops( count ) ), 202

  @app.post( "/api/jobs/identification" )
  def api_identification():
    payload = object_payload()
    prompt = str( payload.get( "prompt", loadIdentificationPrompt() ) ).strip()
    model = payload.get( "model", "CLIP" )
    if model == "VLM":
      saveIdentificationPrompt( prompt )
    return jsonify( jobs.start_identification(
        integer( payload, "track_id", minimum=1 ),
        integer( payload, "frame", minimum=0 ),
        str( model ),
        prompt,
    ) ), 202

  @app.post( "/api/identification-prompt" )
  def api_save_identification_prompt():
    payload = object_payload()
    prompt = payload.get( "prompt" )
    if not isinstance( prompt, str ) or not prompt.strip():
      raise ValueError( "The identification prompt cannot be empty." )
    saveIdentificationPrompt( prompt )
    return jsonify( { "prompt": prompt.strip() } )

  @app.post( "/api/jobs/heatmap" )
  def api_heatmap():
    return jsonify( jobs.start_heatmap() ), 202

  @app.post( "/api/jobs/export" )
  def api_export():
    payload = object_payload()
    full_clip_range = payload.get( "full_clip_range", False )
    include_heatmap = payload.get( "include_heatmap", True )
    if not isinstance( full_clip_range, bool ) or not isinstance( include_heatmap, bool ):
      raise ValueError( "full_clip_range and include_heatmap must be booleans." )
    return jsonify( jobs.start_export(
        integer( payload, "start", minimum=0, default=0 ),
        integer( payload, "end", minimum=0, default=0 ),
        str( payload.get( "format", "mp4" ) ),
        include_heatmap,
        full_clip_range,
    ) ), 202

  @app.get( "/api/exports/<job_id>" )
  def api_download_export( job_id: str ):
    if not job_id.isalnum():
      abort( 404 )
    path = jobs.export_path( job_id )
    if not path.is_file():
      raise OSError( f"Export file {path.name} was not found." )
    return send_file( path, as_attachment=True, download_name=path.name )

  @app.get( "/api/jobs" )
  def api_job_status():
    return jsonify( { "job": jobs.status() } )

  @app.get( "/api/heatmaps/<role>.png" )
  def api_heatmap_image( role: str ):
    if role not in ROLE_VALUES:
      abort( 404 )
    return Response( jobs.heatmap_png( role ), mimetype="image/png" )

  @app.get( "/api/crops/<int:track_id>/<int:segment_start>/<int:frame>.png" )
  def api_crop_image( track_id: int, segment_start: int, frame: int ):
    return Response( jobs.crop_png( track_id, segment_start, frame ), mimetype="image/png" )

  @app.get( "/api/crops" )
  def api_crops():
    raw_track_id = request.args.get( "track_id", "" )
    if not raw_track_id.isdecimal():
      raise ValueError( "track_id must be a positive integer." )
    return jsonify( { "crops": jobs.crops( int( raw_track_id ) ) } )

  @app.post( "/api/tracks/<int:track_id>/person" )
  def api_assign_person( track_id: int ):
    payload = object_payload()
    frame = integer( payload, "frame", minimum=0 )
    person_id = payload.get( "person_id" )
    if person_id is not None and ( isinstance( person_id, bool ) or not isinstance( person_id, int ) or person_id < 1 ):
      raise ValueError( "person_id must be a positive integer or null." )
    app_workspace.assign_person( track_id, frame, person_id )
    return jsonify( app_workspace.snapshot() )

  @app.post( "/api/tracks/<int:track_id>/split" )
  def api_split_segment( track_id: int ):
    payload = object_payload()
    app_workspace.split_segment( track_id, integer( payload, "frame", minimum=0 ) )
    return jsonify( app_workspace.snapshot() )

  @app.delete( "/api/tracks" )
  def api_delete_tracks():
    return jsonify( jobs.delete_tracks() )

  @app.post( "/api/tracks/<int:track_id>/identify-role" )
  def api_apply_identified_role( track_id: int ):
    payload = object_payload()
    frame = integer( payload, "frame", minimum=0 )
    role = payload.get( "role" )
    if role not in ROLE_VALUES:
      raise ValueError( "Unknown participation role." )
    _apply_identified_role( app_workspace, track_id, frame, role )
    return jsonify( app_workspace.snapshot() )

  @app.post( "/api/participants/generic" )
  def api_add_generic():
    count = app_workspace.add_generic_people()
    return jsonify( { "added": count, "state": app_workspace.snapshot() } )

  @app.patch( "/api/participants/<int:person_id>" )
  def api_update_participant( person_id: int ):
    payload = object_payload()
    role = payload.get( "role" )
    if role not in ROLE_VALUES:
      raise ValueError( "Unknown participation role." )
    app_workspace.update_participant_role( person_id, role )
    return jsonify( app_workspace.snapshot() )

  @app.get( "/api/plots/<int:track_id>" )
  def api_track_plot( track_id: int ):
    with app_workspace.lock:
      track = app_workspace.state.tracks.get( track_id )
      if track is None:
        raise ValueError( f"Track {track_id} was not found." )
      return jsonify( {
          "track_id": track_id,
          "frames": [
              {
                  "frame": box.frame,
                  "raw_position": as_point( track.raw_position, index ),
                  "raw_velocity": as_point( track.raw_velocity, index ),
                  "filtered_position": as_point( track.filtered_position, index ),
                  "filtered_velocity": as_point( track.filtered_velocity, index ),
              }
              for index, box in enumerate( track.boxes )
          ],
      } )

  @app.get( "/api/maintenance" )
  def api_maintenance():
    with app_workspace.lock:
      conn = app_workspace._connection()
      return jsonify( {
          "videos": [ { "id": item.id, "file": item.file } for item in listVideos( conn ) ],
          "matches": [
              {
                  "id": item.id,
                  "date": item.date.isoformat( " " ) if item.date else "",
                  "home": item.home,
                  "away": item.away,
                  "division": item.division,
              } for item in listMatches( conn )
          ],
          "cameras": [ { "id": item.id, "name": item.name } for item in listCameras( conn ) ],
          "persons": [
              { "id": item.id, "first_name": item.first_name, "last_name": item.last_name }
              for item in listPersons( conn )
          ],
      } )

  @app.post( "/api/maintenance/videos" )
  def api_add_video():
    payload = object_payload()
    filename = payload.get( "file" )
    if not isinstance( filename, str ) or not filename.strip():
      raise ValueError( "A server-side video file path is required." )
    capture = cv2.VideoCapture( filename )
    opened = capture.isOpened()
    capture.release()
    if not opened:
      raise ValueError( "OpenCV could not open the selected video file." )
    with app_workspace.lock:
      upsertVideo( app_workspace._connection(), Video( 0, filename.strip() ) )
      app_workspace._connection().commit()
    return jsonify( { "saved": True } ), 201

  @app.delete( "/api/maintenance/videos/<int:video_id>" )
  def api_delete_video( video_id: int ):
    with app_workspace.lock:
      deleteVideo( app_workspace._connection(), video_id )
      app_workspace._connection().commit()
    return jsonify( { "deleted": True } )

  @app.post( "/api/maintenance/matches" )
  def api_save_match():
    payload = object_payload()
    with app_workspace.lock:
      match = Match(
          id=integer( payload, "id", minimum=0, default=0 ),
          date=parseMatchDate( optional_string( payload, "date" ) ),
          home=required_string( payload, "home" ),
          away=required_string( payload, "away" ),
          division=required_string( payload, "division" ),
      )
      result = upsertMatch( app_workspace._connection(), match )
      app_workspace._connection().commit()
    return jsonify( { "id": result.id } ), 201

  @app.post( "/api/maintenance/cameras" )
  def api_save_camera():
    payload = object_payload()
    with app_workspace.lock:
      result = upsertCamera( app_workspace._connection(), Camera(
          integer( payload, "id", minimum=0, default=0 ),
          required_string( payload, "name" ),
      ) )
      app_workspace._connection().commit()
    return jsonify( { "id": result.id } ), 201

  @app.post( "/api/maintenance/clips" )
  def api_add_clip():
    payload = object_payload()
    with app_workspace.lock:
      conn = app_workspace._connection()
      existing = listClips(
          conn,
          match_id=integer( payload, "match_id", minimum=1 ),
          camera_id=integer( payload, "camera_id", minimum=1 ),
      )
      next_sequence = max( ( clip.sequence for clip in existing ), default=-1 ) + 1
      clip = upsertClip(
          conn,
          ClipDB(
              0,
              integer( payload, "video_id", minimum=1 ),
              integer( payload, "match_id", minimum=1 ),
              integer( payload, "camera_id", minimum=1 ),
              next_sequence,
          ),
      )
      conn.commit()
    return jsonify( { "id": clip.id, "sequence": clip.sequence } ), 201

  @app.put( "/api/maintenance/clips/order" )
  def api_reorder_clips():
    payload = object_payload()
    clip_ids = payload.get( "clip_ids" )
    if not isinstance( clip_ids, list ) or any( isinstance( item, bool ) or not isinstance( item, int ) for item in clip_ids ):
      raise ValueError( "clip_ids must be an array of clip IDs." )
    with app_workspace.lock:
      conn = app_workspace._connection()
      clips = listClips(
          conn,
          match_id=integer( payload, "match_id", minimum=1 ),
          camera_id=integer( payload, "camera_id", minimum=1 ),
      )
      by_id = { clip.id: clip for clip in clips }
      if set( clip_ids ) != set( by_id ) or len( clip_ids ) != len( by_id ):
        raise ValueError( "The submitted clip order must include each filtered clip exactly once." )
      reorderClips( conn, [ ClipDB( by_id[ clip_id ].id, 0, 0, 0, sequence ) for sequence, clip_id in enumerate( clip_ids ) ] )
    return jsonify( { "saved": True } )

  @app.post( "/api/maintenance/generic-people" )
  def api_ensure_generic():
    with app_workspace.lock:
      people = ensureGenericPersons( app_workspace._connection() )
    return jsonify( { "count": len( people ) } )

  @app.post( "/api/maintenance/import-squadi" )
  def api_import_squadi():
    from squadi_data import data as squadi_data
    from squadi_data.fixed import loadDivisionData

    details_file = request.files.get( "matchDetails" )
    results_file = request.files.get( "results" )
    if details_file is None or details_file.filename != "matchDetails.json":
      raise ValueError( "Upload a file named matchDetails.json." )
    with tempfile.TemporaryDirectory( prefix="soccer-homography-import-" ) as directory:
      details_path = Path( directory ) / "matchDetails.json"
      details_file.save( details_path )
      if results_file is not None and results_file.filename:
        results_file.save( Path( directory ) / "results.json" )
      found, details = loadDivisionData( Path( directory ), "matchDetails.json" )
      if not found or not details.data:
        raise ValueError( "The uploaded file contains no division match details." )
      raw_index = request.form.get( "division_index", "" )
      if not raw_index.isdecimal():
        raise ValueError( "division_index must be a non-negative integer." )
      division_index = int( raw_index )
      if division_index >= len( details.data ):
        raise ValueError( "The selected division does not exist in the uploaded file." )
      division = details.data[ division_index ]
      match_teams: dict[ int, tuple[ str, str ] ] = {}
      results_path = Path( directory ) / "results.json"
      if results_path.exists():
        raw_results = squadi_data.shared.loadJson( Path( directory ), "results.json" ) or []
        if not isinstance( raw_results, list ) or any( not isinstance( item, dict ) for item in raw_results ):
          raise ValueError( "results.json must contain a list of division results." )
        results = [ squadi_data.shared.from_dict( squadi_data.DivisionResults, item ) for item in raw_results ]
        for result_division in results:
          if result_division.div.divisionId == division.div.divisionId:
            for round_fixtures in result_division.rounds:
              for fixture in round_fixtures.matches:
                match_teams[ int( fixture.id ) ] = ( fixture.home, fixture.away )
      with app_workspace.lock:
        result = importSquadiDivision( app_workspace._connection(), division, match_teams )
      return jsonify( {
          "matches_created": result.matches_created,
          "persons_created": result.persons_created,
          "participations_created": result.participations_created,
          "participations_updated": result.participations_updated,
          "errors": result.errors,
      } )

  return app


def _apply_identified_role(
    workspace: ApplicationWorkspace,
    track_id: int,
    frame: int,
    role: ParticipationRole,
) -> None:
  with workspace.lock:
    track = workspace.state.tracks.get( track_id )
    segment = track.segmentAt( frame ) if track is not None else None
    if track is None or segment is None:
      raise ValueError( f"Track {track_id} has no segment at frame {frame}." )
    if role in ( "home_player", "home_goalkeeper", "away_player", "away_goalkeeper" ):
      assigned_ids = {
          item.person_id
          for other_track in workspace.state.tracks.values()
          for item in other_track.segments
          if item.person_id is not None and not ( other_track is track and item is segment )
      }
      participant = next(
          (
              item for item in workspace._connection_participants()
              if item.is_placeholder and item.role == role and item.person_id.id not in assigned_ids
          ),
          None,
      )
      if participant is None:
        raise ValueError( f"No unassigned generic participant is available for {role.replace( '_', ' ' )}." )
      workspace.assign_person( track_id, frame, participant.person_id.id )
      return
    if segment.person_id is None:
      raise ValueError( "Assign a participant to the segment before applying this role." )
    workspace.update_participant_role( segment.person_id, role )


def object_payload() -> dict[ str, Any ]:
  payload = request.get_json()
  if not isinstance( payload, dict ):
    raise ValueError( "A JSON object is required." )
  return payload


def integer(
    payload: Any,
    key: str,
    *,
    minimum: int,
    default: int | None = None,
) -> int:
  value = payload.get( key, default ) if hasattr( payload, "get" ) else default
  if isinstance( value, bool ) or not isinstance( value, int ) or value < minimum:
    raise ValueError( f"{key} must be an integer greater than or equal to {minimum}." )
  return value


def required_string( payload: dict[ str, Any ], key: str ) -> str:
  value = payload.get( key )
  if not isinstance( value, str ) or not value.strip():
    raise ValueError( f"{key} is required." )
  return value.strip()


def optional_string( payload: dict[ str, Any ], key: str ) -> str | None:
  value = payload.get( key )
  if value is None or value == "":
    return None
  if not isinstance( value, str ):
    raise ValueError( f"{key} must be a string." )
  return value


def point_value( payload: dict[ str, Any ], key: str ) -> Point2D:
  value = payload.get( key )
  if not isinstance( value, dict ):
    raise ValueError( f"{key} must contain x and y coordinates." )
  x = value.get( "x" )
  y = value.get( "y" )
  if isinstance( x, bool ) or not isinstance( x, ( int, float ) ):
    raise ValueError( f"{key}.x must be numeric." )
  if isinstance( y, bool ) or not isinstance( y, ( int, float ) ):
    raise ValueError( f"{key}.y must be numeric." )
  return Point2D( float( x ), float( y ) )


def as_point( points: list[ Point2D ], index: int ) -> dict[ str, float ] | None:
  if index >= len( points ) or points[ index ] is None:
    return None
  return { "x": points[ index ].x, "y": points[ index ].y }


def main() -> None:
  parser = argparse.ArgumentParser( description="Run the soccer homography Flask web application." )
  parser.add_argument( "--host", default=os.getenv( "SOCCER_HOMOGRAPHY_WEB_HOST", "127.0.0.1" ) )
  parser.add_argument( "--port", type=int, default=int( os.getenv( "SOCCER_HOMOGRAPHY_WEB_PORT", "5000" ) ) )
  parser.add_argument( "--db", default=os.getenv( "SOCCER_HOMOGRAPHY_DB", "soccer_homography.db" ) )
  parser.add_argument( "--cert", default=os.getenv( "SOCCER_HOMOGRAPHY_WEB_CERT" ) )
  parser.add_argument( "--key", default=os.getenv( "SOCCER_HOMOGRAPHY_WEB_KEY" ) )
  args = parser.parse_args()
  if not os.getenv( "SOCCER_HOMOGRAPHY_WEB_PASSWORD" ):
    parser.error( "Set SOCCER_HOMOGRAPHY_WEB_PASSWORD before starting the web server." )
  if not os.getenv( "SOCCER_HOMOGRAPHY_WEB_SECRET_KEY" ):
    parser.error( "Set SOCCER_HOMOGRAPHY_WEB_SECRET_KEY before starting the web server." )
  is_loopback = args.host in ( "127.0.0.1", "localhost", "::1" )
  if not is_loopback and ( not args.cert or not args.key ):
    parser.error( "LAN binding requires TLS; provide --cert/--key or set SOCCER_HOMOGRAPHY_WEB_CERT/WEB_KEY." )
  if ( args.cert is None ) != ( args.key is None ):
    parser.error( "Provide both --cert and --key." )
  ssl_context = ( args.cert, args.key ) if args.cert and args.key else None
  logging.basicConfig( level=logging.INFO )
  app = create_app(
      ApplicationWorkspace( args.db ),
      session_cookie_secure=not is_loopback,
  )
  app.run(
      host=args.host,
      port=args.port,
      debug=False,
      use_reloader=False,
      threaded=True,
      ssl_context=ssl_context,
  )
