from __future__ import annotations

import math
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import duckdb
import pyarrow as pa

from soccer_homography.core.state import AppState
from soccer_homography.data import (
    ExponentialSmoother,
    Homography,
    KalmanSmoother,
    ParticipationRole,
    Point2D,
    SelectionPoint,
    TrackSegment,
    VideoData,
)
from soccer_homography.db import (
    PersonParticipationDB,
    TrackSegmentDB,
    addGenericPeopleToMatch,
    getCameraByID,
    getClipByID,
    getClipHomography,
    getMatchByID,
    getVideoByID,
    initDB,
    listClipParticipants,
    listClips,
    listTrackSegments,
    readDetectionChunks,
    readTrackingChunks,
    replaceTrackSegments,
    saveClipHomography,
    upsertPersonParticipation,
)
from soccer_homography.field.projection import project_field_lines
from soccer_homography.log import logger


class ApplicationWorkspace:
  """UI-independent, synchronized state and workflows shared by desktop and web UIs."""

  def __init__(
      self,
      db_path: str | Path = "soccer_homography.db",
      *,
      state: AppState | None = None,
      db: duckdb.DuckDBPyConnection | None = None,
  ) -> None:
    self.state = state or AppState()
    self.lock = threading.RLock()
    self.state.pitch.padding = 10
    self.state.pitch.makeEmptyPitch()
    if db is not None:
      self.state.db = db
    elif self.state.db is None:
      self.state.db = initDB( db_path )
    self.video_data: VideoData | None = None
    self.current_frame = 0
    self.capture_frame_index: int | None = None
    self.selected_track_id: int | None = None
    self.participation_roles: dict[ int, ParticipationRole ] = {}
    self.smoother_type = KalmanSmoother
    self.crops_per_segment = 6
    self.identification_model = "CLIP"

  def close( self ) -> None:
    with self.lock:
      if self.state.cap is not None:
        self.state.cap.release()
        self.state.cap = None
      self.capture_frame_index = None
      if self.state.db is not None:
        self.state.db.close()
        self.state.db = None

  def clips( self ) -> list[ dict[ str, Any ] ]:
    with self.lock:
      conn = self.connection()
      result = []
      for clip in listClips( conn ):
        video = getVideoByID( conn, clip.video_id )
        match = getMatchByID( conn, clip.match_id )
        camera = getCameraByID( conn, clip.camera_id )
        if video is None or match is None or camera is None:
          logger.warning( f"Skipping clip {clip.id}: its video, match, or camera record is missing." )
          continue
        result.append( {
            "id": clip.id,
            "video": video.file,
            "match": f"{match.home} v {match.away}",
            "date": match.date.isoformat( " " ) if match.date is not None else "",
            "camera": camera.name,
            "sequence": clip.sequence,
        } )
      return result

  def load_clip( self, clip_id: int ) -> VideoData:
    conn = self.connection()
    clip = getClipByID( conn, clip_id )
    if clip is None:
      raise ValueError( f"Clip {clip_id} was not found." )
    video = getVideoByID( conn, clip.video_id )
    if video is None:
      raise ValueError( f"Video {clip.video_id} for clip {clip_id} was not found." )

    capture = cv2.VideoCapture( video.file )
    if not capture.isOpened():
      capture.release()
      raise OSError( f"OpenCV could not open video: {video.file}" )
    try:
      stored_homography = getClipHomography( conn, clip_id )
      boxes = readDetectionChunks( clip_id )
      tracks = readTrackingChunks( clip_id )
      segments_by_track: dict[ int, list[ TrackSegment ] ] = {}
      for saved in listTrackSegments( conn, clip_id ):
        segments_by_track.setdefault( saved.track_id, [] ).append( TrackSegment( saved.frame_start, saved.frame_end, saved.person_id ) )
      roles = { participant.person_id.id: participant.role for participant in listClipParticipants( conn, clip_id ) }
    except ( duckdb.Error, OSError, ValueError, pa.ArrowException ):
      capture.release()
      raise

    video_data = VideoData( capture )
    for track_id, segments in segments_by_track.items():
      if track_id in tracks:
        tracks[ track_id ].segments = segments

    new_state = Homography()
    cur_homography_id = None
    frame_rate = int( video_data.fps )
    if stored_homography is not None:
      new_state.load_dict( stored_homography.payload )
      cur_homography_id = stored_homography.homography_id

    with self.lock:
      if self.state.cap is not None:
        old_cap = self.state.cap
        self.state.cap = None
      else:
        old_cap = None
      self.state.videoFile = video.file
      self.state.curClipID = clip_id
      self.state.curHomographyID = cur_homography_id
      self.state.data = new_state
      self.state.boxes = boxes
      self.state.tracks = tracks
      self.state.framesProcessed = 0
      self.state.detectChunk = 0
      self.state.trackChunk = 0
      self.state.frameRate = frame_rate
      self.video_data = video_data
      self.current_frame = 0
      self.selected_track_id = None
      self.participation_roles = roles

    if old_cap is not None:
      old_cap.release()
    self.state.cap = capture

    if self.state.data.hom4k is not None:
      with self.lock:
        self.recompute_tracks()
    return video_data

  def frame_jpeg( self, frame_index: int ) -> bytes:
    with self.lock:
      capture = self.state.cap
      if capture is None or not capture.isOpened():
        raise RuntimeError( "Load a video clip before requesting a frame." )
      if self.video_data is None or not 0 <= frame_index < self.video_data.frames:
        raise ValueError( f"Frame {frame_index} is outside the loaded video." )
      if self.capture_frame_index != frame_index - 1:
        capture.set( cv2.CAP_PROP_POS_FRAMES, frame_index )
      success, frame = capture.read()
      if not success:
        self.capture_frame_index = None
        capture.set( cv2.CAP_PROP_POS_FRAMES, frame_index )
        success, frame = capture.read()
        if not success:
          self.capture_frame_index = None
          raise OSError( f"Could not read frame {frame_index} from {self.state.videoFile}." )
      encoded, image = cv2.imencode( ".jpg", frame )
      if not encoded:
        raise RuntimeError( f"Could not encode frame {frame_index}." )
      self.capture_frame_index = frame_index
      self.current_frame = frame_index
      return image.tobytes()

  def frame_snapshot( self ) -> dict[ str, Any ]:
    with self.lock:
      current_frame = self.current_frame
      tracks = []
      for track in sorted( self.state.tracks.values(), key=lambda item: item.id ):
        box = track.getByIndex( current_frame )
        track_index = track.getListIndex( current_frame )
        raw = track.raw_position[ track_index ] if track_index is not None and track_index < len( track.raw_position ) else None
        filtered = track.filtered_position[ track_index ] if track_index is not None and track_index < len( track.filtered_position ) else None
        segment = track.segmentAt( current_frame )
        tracks.append( {
            "id": track.id,
            "boxes": box.to_dict() if box is not None else None,
            "person_id": segment.person_id if segment is not None else None,
            "role": track.roleAt( current_frame, self.participation_roles ),
            "raw_position": asdict( raw ) if raw is not None else None,
            "filtered_position": asdict( filtered ) if filtered is not None else None,
        } )
      return {
          "frame": current_frame,
          "boxes": [ item.to_dict() for item in self.state.boxes.get( current_frame, [] ) ],
          "tracks": tracks,
      }

  def add_calibration_pair( self, image: Point2D, world: Point2D ) -> int:
    self.validate_point( image, "image" )
    self.validate_point( world, "pitch" )
    with self.lock:
      self.state.data.img_pts_4k.append( SelectionPoint( coords=image ) )
      self.state.data.world_pts.append( SelectionPoint( coords=world ) )
      self.compute_homography()
      return len( self.state.data.img_pts_4k ) - 1

  def update_calibration_point( self, index: int, coordinate: str, point: Point2D ) -> None:
    self.validate_point( point, coordinate )
    with self.lock:
      if len( self.state.data.img_pts_4k ) != len( self.state.data.world_pts ):
        raise ValueError( "Image and pitch calibration points are not paired." )
      points = self.state.data.img_pts_4k if coordinate == "image" else self.state.data.world_pts if coordinate == "world" else None
      if points is None:
        raise ValueError( "Coordinate must be 'image' or 'world'." )
      if not 0 <= index < len( points ):
        raise ValueError( f"Calibration point {index} does not exist." )
      points[ index ].coords = point
      points[ index ].index = None
      self.compute_homography()

  def delete_calibration_point( self, index: int ) -> None:
    with self.lock:
      if len( self.state.data.img_pts_4k ) != len( self.state.data.world_pts ):
        raise ValueError( "Image and pitch calibration points are not paired." )
      if not 0 <= index < len( self.state.data.img_pts_4k ):
        raise ValueError( f"Calibration point {index} does not exist." )
      del self.state.data.img_pts_4k[ index ]
      del self.state.data.world_pts[ index ]
      self.compute_homography()

  def compute_homography( self ) -> None:
    self.fit_homography()
    self.recompute_tracks()

  def fit_homography( self ) -> None:
    method = 0 if self.state.imgOpts.fitAllHomographyPoints else cv2.RANSAC
    self.state.data.compute( method=method )

  def recompute_tracks( self ) -> None:
    for track in self.state.tracks.values():
      if not isinstance( track.smoother, self.smoother_type ):
        track.smoother = self.smoother_type()
      track.clearHomography()
      if self.state.data.hom4k is not None and self.state.frameRate > 0:
        track.refreshHomography( self.state.data, fps=self.state.frameRate )

  def save_homography( self ) -> int:
    with self.lock:
      if self.state.curClipID <= 0:
        raise ValueError( "Load a registered clip before saving its homography." )
      saved = saveClipHomography(
          self.connection(),
          self.state.curClipID,
          self.state.data.to_dict(),
          homography_id=self.state.curHomographyID,
      )
      self.state.curHomographyID = saved.homography_id
      return saved.homography_id

  def set_smoother( self, name: str ) -> None:
    with self.lock:
      if name == "Kalman":
        self.smoother_type = KalmanSmoother
      elif name == "Exponential":
        self.smoother_type = ExponentialSmoother
      else:
        raise ValueError( f"Unsupported position smoother: {name}" )
      self.recompute_tracks()

  def assign_person( self, track_id: int, frame: int, person_id: int | None ) -> None:
    with self.lock:
      track = self.state.tracks.get( track_id )
      if track is None:
        raise ValueError( f"Track {track_id} was not found." )
      segment = track.segmentAt( frame )
      if segment is None:
        raise ValueError( f"Track {track_id} has no segment at frame {frame}." )
      revised = [ TrackSegment( item.frame_start, item.frame_end, person_id if item is segment else item.person_id ) for item in track.segments ]
      self.persist_segments( track_id, revised )
      track.segments = revised

  def split_segment( self, track_id: int, frame: int ) -> None:
    with self.lock:
      track = self.state.tracks.get( track_id )
      if track is None:
        raise ValueError( f"Track {track_id} was not found." )
      segment = track.segmentAt( frame )
      if segment is None or frame >= segment.frame_end:
        raise ValueError( f"Track {track_id} has no splittable segment at frame {frame}." )
      revised = []
      for item in track.segments:
        if item is segment:
          revised.extend( (
              TrackSegment( item.frame_start, frame, item.person_id ),
              TrackSegment( frame + 1, item.frame_end, item.person_id ),
          ) )
        else:
          revised.append( TrackSegment( item.frame_start, item.frame_end, item.person_id ) )
      self.persist_segments( track_id, revised )
      track.segments = revised
      self.recompute_tracks()

  def persist_segments( self, track_id: int, segments: list[ TrackSegment ] ) -> None:
    if self.state.curClipID <= 0:
      raise ValueError( "Load a registered clip before updating track segments." )
    replaceTrackSegments(
        self.connection(),
        self.state.curClipID,
        track_id,
        [ TrackSegmentDB( self.state.curClipID, track_id, segment.person_id, segment.frame_start, segment.frame_end ) for segment in segments ],
    )

  def update_participant_role( self, person_id: int, role: ParticipationRole ) -> None:
    with self.lock:
      participant = next(
          ( item for item in listClipParticipants( self.connection(), self.state.curClipID ) if item.person_id.id == person_id ),
          None,
      )
      if participant is None:
        raise ValueError( f"Person {person_id} is not a participant in the loaded clip." )
      upsertPersonParticipation(
          self.connection(),
          PersonParticipationDB(
              match_id=participant.match_id.id,
              person_id=person_id,
              shirt_number=participant.shirt_number,
              role=role,
              is_placeholder=participant.is_placeholder,
          ),
      )
      self.participation_roles[ person_id ] = role

  def add_generic_people( self ) -> int:
    with self.lock:
      clip = getClipByID( self.connection(), self.state.curClipID )
      if clip is None:
        raise ValueError( "Load a registered clip before adding generic participants." )
      return len( addGenericPeopleToMatch( self.connection(), clip.match_id ) )

  def participants( self ):
    with self.lock:
      if self.state.curClipID <= 0:
        return []
      return listClipParticipants( self.connection(), self.state.curClipID )

  def snapshot( self ) -> dict[ str, Any ]:
    with self.lock:
      current_frame = self.current_frame
      track_rows = []
      for track in sorted( self.state.tracks.values(), key=lambda item: item.id ):
        box = track.getByIndex( current_frame )
        track_index = track.getListIndex( current_frame )
        raw = track.raw_position[ track_index ] if track_index is not None and track_index < len( track.raw_position ) else None
        filtered = track.filtered_position[ track_index ] if track_index is not None and track_index < len( track.filtered_position ) else None
        segment = track.segmentAt( current_frame )
        track_rows.append( {
            "id": track.id,
            "box_count": len( track.boxes ),
            "boxes": box.to_dict() if box is not None else None,
            "segments": [ asdict( item ) for item in track.segments ],
            "person_id": segment.person_id if segment is not None else None,
            "role": track.roleAt( current_frame, self.participation_roles ),
            "raw_position": asdict( raw ) if raw is not None else None,
            "filtered_position": asdict( filtered ) if filtered is not None else None,
        } )
      processed_frames = sorted( { int( frame ) for frame in self.state.boxes } | { int( box.frame ) for track in self.state.tracks.values() for box in track.boxes } )
      processed_ranges: list[ list[ int ] ] = []
      for frame in processed_frames:
        if not processed_ranges or frame > processed_ranges[ -1 ][ 1 ] + 1:
          processed_ranges.append( [ frame, frame ] )
        else:
          processed_ranges[ -1 ][ 1 ] = frame
      video_data = self.video_data
      projected_field_lines = []
      if video_data is not None and self.state.data.hom4k is not None:
        projected_field_lines = project_field_lines(
            self.state.data.hom4k,
            self.state.cfg,
            video_data.width,
            video_data.height,
        )
      return {
          "clip_id":
              self.state.curClipID if self.state.curClipID > 0 else None,
          "video":
              self.state.videoFile or None,
          "frame":
              current_frame,
          "video_info":
              asdict( video_data ) if video_data is not None else None,
          "homography": {
              "image_points": [ asdict( item ) for item in self.state.data.img_pts_4k ],
              "world_points": [ asdict( item ) for item in self.state.data.world_pts ],
              "valid": self.state.data.hom4k is not None,
              "matrix": self.state.data.hom4k.tolist() if self.state.data.hom4k is not None else None,
          },
          "boxes": [ item.to_dict() for item in self.state.boxes.get( current_frame, [] ) ],
          "tracks":
              track_rows,
          "processed_ranges":
              processed_ranges,
          "participants": [ {
              "person_id": item.person_id.id,
              "first_name": item.person_id.first_name,
              "last_name": item.person_id.last_name,
              "shirt_number": item.shirt_number,
              "role": item.role,
              "is_placeholder": item.is_placeholder,
          } for item in listClipParticipants( self.connection(), self.state.curClipID ) ] if self.state.curClipID > 0 else [],
          "options": {
              "image": asdict( self.state.imgOpts ),
              "model": {
                  "withReID": self.state.mdlOpts.withReID,
                  "size": self.state.mdlOpts.size,
                  "imgSz": list( self.state.mdlOpts.imgSz ),
                  "engine": self.state.mdlOpts.engine,
                  "batchSize": self.state.mdlOpts.batchSize,
                  "cropsPerSegment": self.crops_per_segment,
                  "identificationModel": self.identification_model,
              },
              "smoother": self.smoother_type.__name__.replace( "Smoother", "" ),
          },
          "pitch": {
              "width": self.state.pitch.cfg.STD_PITCH_WIDTH,
              "length": self.state.pitch.cfg.STD_PITCH_LENGTH,
              "vertices": self.state.cfg.vertices,
              "edges": self.state.cfg.edges,
              "labels": self.state.cfg.labels,
              "scale_x": self.state.pitch.get_pitch_scale[ 0 ],
              "scale_y": self.state.pitch.get_pitch_scale[ 1 ],
              "padding": self.state.pitch.padding,
          },
          "projected_field_lines":
              projected_field_lines,
      }

  def connection( self ) -> duckdb.DuckDBPyConnection:
    if self.state.db is None:
      raise RuntimeError( "The database connection is unavailable." )
    return self.state.db

  def connection_participants( self ):
    if self.state.curClipID <= 0:
      return []
    return listClipParticipants( self.connection(), self.state.curClipID )

  @staticmethod
  def validate_point( point: Point2D, label: str ) -> None:
    if not math.isfinite( point.x ) or not math.isfinite( point.y ):
      raise ValueError( f"The {label} calibration point must contain finite coordinates." )
