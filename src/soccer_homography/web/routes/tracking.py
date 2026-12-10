import json

from flask import Blueprint, Response, abort, jsonify, request, send_file

from soccer_homography.data import ParticipationRole
from soccer_homography.inference.crop_inference import (
    loadIdentificationPrompt,
    saveIdentificationPrompt,
)
from soccer_homography.web.constants import ROLE_VALUES
from soccer_homography.web.context import app_workspace, events, jobs
from soccer_homography.web.log_buffer import web_log_handler
from soccer_homography.web.request_utils import as_point, integer, object_payload
from soccer_homography.workspace import ApplicationWorkspace

blueprint = Blueprint( "tracking_api", __name__ )


@blueprint.post( "/api/jobs/detection" )
def api_detection():
  payload = object_payload()
  return jsonify( jobs.start_detection(
      integer( payload, "start", minimum=0 ),
      integer( payload, "end", minimum=0 ),
  ) ), 202


@blueprint.post( "/api/jobs/tracking" )
def api_tracking():
  payload = object_payload()
  return jsonify( jobs.start_tracking(
      integer( payload, "start", minimum=0 ),
      integer( payload, "end", minimum=0 ),
  ) ), 202


@blueprint.post( "/api/jobs/crops" )
def api_collect_crops():
  payload = object_payload()
  count = integer( payload, "max_crops", minimum=1, default=6 )
  return jsonify( jobs.start_crops( count ) ), 202


@blueprint.post( "/api/jobs/identification" )
def api_identification():
  payload = object_payload()
  prompt = str( payload.get( "prompt", loadIdentificationPrompt() ) ).strip()
  model = payload.get( "model", "CLIP" )
  if model == "VLM":
    saveIdentificationPrompt( prompt )
  segment_start_value = payload.get( "segment_start" )
  if segment_start_value is not None and ( isinstance( segment_start_value, bool ) or not isinstance( segment_start_value, int ) ):
    raise ValueError( "segment_start must be an integer." )
  return jsonify(
      jobs.start_identification(
          integer( payload, "track_id", minimum=1 ),
          integer( payload, "frame", minimum=0 ),
          str( model ),
          prompt,
          segment_start=None if segment_start_value is None else int( segment_start_value ),
      )
  ), 202


@blueprint.post( "/api/identification-prompt" )
def api_save_identification_prompt():
  payload = object_payload()
  prompt = payload.get( "prompt" )
  if not isinstance( prompt, str ) or not prompt.strip():
    raise ValueError( "The identification prompt cannot be empty." )
  saveIdentificationPrompt( prompt )
  return jsonify( { "prompt": prompt.strip()} )


@blueprint.post( "/api/jobs/heatmap" )
def api_heatmap():
  return jsonify( jobs.start_heatmap() ), 202


@blueprint.post( "/api/jobs/export" )
def api_export():
  payload = object_payload()
  full_clip_range = payload.get( "full_clip_range", False )
  include_heatmap = payload.get( "include_heatmap", True )
  if not isinstance( full_clip_range, bool ) or not isinstance( include_heatmap, bool ):
    raise ValueError( "full_clip_range and include_heatmap must be booleans." )
  return jsonify(
      jobs.start_export(
          integer( payload, "start", minimum=0, default=0 ),
          integer( payload, "end", minimum=0, default=0 ),
          str( payload.get( "format", "mp4" ) ),
          include_heatmap,
          full_clip_range,
      )
  ), 202


@blueprint.get( "/api/exports/<job_id>" )
def api_download_export( job_id: str ):
  if not job_id.isalnum():
    abort( 404 )
  path = jobs.export_path( job_id )
  if not path.is_file():
    raise OSError( f"Export file {path.name} was not found." )
  return send_file( path, as_attachment=True, download_name=path.name )


@blueprint.get( "/api/jobs" )
def api_job_status():
  return jsonify( { "job": jobs.status()} )


def _wire_snapshot( job: dict | None ) -> dict | None:
  """Return a JSON-safe copy of a job snapshot for the event stream.

  A completed job keeps its full `result` in memory (e.g. cached clip data),
  which is not JSON-serializable. Status, timing and identity are all the
  client needs from the wire, so drop the payload here rather than trying to
  serialize it.
  """
  if job is None:
    return None
  wire = dict( job )
  wire.pop( "result", None )
  return wire


@blueprint.get( "/api/jobs/events" )
def api_job_events():
  initial_frames: list[ str ] = []
  snapshot = jobs.status()
  if snapshot is not None:
    initial_frames.append( f"data: {json.dumps( {'event': 'job', 'job': _wire_snapshot( snapshot )}, separators=( ', ', ':' ) )}\n\n" )
  # `subscribe()` replays the current snapshot *and* backfills any job event
  # that lands between this route being called and the generator actually
  # starting. That closes the race a separate "publish frames after Response
  # construction" call left open, and removes the need for subscribers to be
  # notified through an EventHub method.

  response = Response( events.subscribe( initial_frames=initial_frames ), mimetype="text/event-stream" )
  response.headers[ "Cache-Control" ] = "no-store, max-age=0"
  response.headers[ "X-Accel-Buffering" ] = "no"
  return response


@blueprint.post( "/api/jobs/cancel" )
def api_cancel_job():
  return jsonify( jobs.cancel() ), 202


@blueprint.get( "/api/logs" )
def api_logs():
  raw_after = request.args.get( "after", "0" )
  if not raw_after.isdecimal():
    raise ValueError( "after must be a non-negative integer." )
  records, latest_id = web_log_handler.after( int( raw_after ) )
  return jsonify( { "records": records, "latest_id": latest_id} )


@blueprint.get( "/api/heatmaps/<role>.png" )
def api_heatmap_image( role: str ):
  if role not in ROLE_VALUES:
    abort( 404 )
  return Response( jobs.heatmap_png( role ), mimetype="image/png" )


@blueprint.get( "/api/crops/<int:track_id>/<int:segment_start>/<int:frame>.png" )
def api_crop_image( track_id: int, segment_start: int, frame: int ):
  return Response( jobs.crop_png( track_id, segment_start, frame ), mimetype="image/png" )


@blueprint.get( "/api/crops" )
def api_crops():
  raw_track_id = request.args.get( "track_id", "" )
  if not raw_track_id.isdecimal():
    raise ValueError( "track_id must be a positive integer." )
  return jsonify( { "crops": jobs.crops( int( raw_track_id ) )} )


@blueprint.post( "/api/tracks/<int:track_id>/person" )
def api_assign_person( track_id: int ):
  payload = object_payload()
  frame = integer( payload, "frame", minimum=0 )
  person_id = payload.get( "person_id" )
  if person_id is not None and ( isinstance( person_id, bool ) or not isinstance( person_id, int ) or person_id < 1 ):
    raise ValueError( "person_id must be a positive integer or null." )
  app_workspace.assign_person( track_id, frame, person_id )
  return jsonify( app_workspace.snapshot() )


@blueprint.post( "/api/tracks/<int:track_id>/split" )
def api_split_segment( track_id: int ):
  payload = object_payload()
  app_workspace.split_segment( track_id, integer( payload, "frame", minimum=0 ) )
  return jsonify( app_workspace.snapshot() )


@blueprint.delete( "/api/tracks" )
def api_delete_tracks():
  return jsonify( jobs.delete_tracks() )


@blueprint.post( "/api/tracks/<int:track_id>/identify-role" )
def api_apply_identified_role( track_id: int ):
  payload = object_payload()
  frame = integer( payload, "frame", minimum=0 )
  role = payload.get( "role" )
  if role not in ROLE_VALUES:
    raise ValueError( "Unknown participation role." )
  segment_start_value = payload.get( "segment_start" )
  if segment_start_value is not None and ( isinstance( segment_start_value, bool ) or not isinstance( segment_start_value, int ) ):
    raise ValueError( "segment_start must be an integer." )
  _apply_identified_role(
      app_workspace,
      track_id,
      frame,
      role,
      segment_start=None if segment_start_value is None else int( segment_start_value ),
  )
  return jsonify( app_workspace.snapshot() )


@blueprint.post( "/api/participants/generic" )
def api_add_generic():
  count = app_workspace.add_generic_people()
  return jsonify( { "added": count, "state": app_workspace.snapshot()} )


@blueprint.patch( "/api/participants/<int:person_id>" )
def api_update_participant( person_id: int ):
  payload = object_payload()
  role = payload.get( "role" )
  if role not in ROLE_VALUES:
    raise ValueError( "Unknown participation role." )
  app_workspace.update_participant_role( person_id, role )
  return jsonify( app_workspace.snapshot() )


@blueprint.get( "/api/plots/<int:track_id>" )
def api_track_plot( track_id: int ):
  with app_workspace.lock:
    track = app_workspace.state.tracks.get( track_id )
    if track is None:
      raise ValueError( f"Track {track_id} was not found." )
    return jsonify( {
        "track_id":
            track_id,
        "frames": [ {
            "frame": box.frame,
            "raw_position": as_point( track.raw_position, index ),
            "raw_velocity": as_point( track.raw_velocity, index ),
            "filtered_position": as_point( track.filtered_position, index ),
            "filtered_velocity": as_point( track.filtered_velocity, index ),
        } for index, box in enumerate( track.boxes ) ],
    } )


def _apply_identified_role(
    workspace: ApplicationWorkspace,
    track_id: int,
    frame: int,
    role: ParticipationRole,
    *,
    segment_start: int | None = None,
) -> None:
  with workspace.lock:
    track = workspace.state.tracks.get( track_id )
    if track is None or len( track.segments ) == 0:
      raise ValueError( f"Track {track_id} was not found." )
    if segment_start is not None:
      # An explicit segment origin guards against applying a role to the
      # wrong segment when tracking has switched identities across a split.
      segment = next( ( item for item in track.segments if item.frame_start == int( segment_start ) ), None )
      if segment is None:
        raise ValueError( f"Track {track_id} has no segment that starts at frame {segment_start}." )
    else:
      segment = track.segmentAt( frame )
    if segment is None:
      raise ValueError( f"Track {track_id} has no segment at frame {frame}." )
    if role in ( "home_player", "home_goalkeeper", "away_player", "away_goalkeeper" ):
      assigned_ids = {
          item.person_id for other_track in workspace.state.tracks.values() for item in other_track.segments if item.person_id is not None and not ( other_track is track and item is segment )
      }
      participant = next(
          ( item for item in workspace.connection_participants() if item.is_placeholder and item.role == role and item.person_id.id not in assigned_ids ),
          None,
      )
      if participant is None:
        raise ValueError( f"No unassigned generic participant is available for {role.replace( '_', ' ' )}." )
      workspace.assign_person( track_id, frame, participant.person_id.id )
      return
    if segment.person_id is None:
      raise ValueError( "Assign a participant to the segment before applying this role." )
    workspace.update_participant_role( segment.person_id, role )
