from __future__ import annotations

import json
import queue
import threading
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
from PIL import Image

from soccer_homography.pipeline.crop_worker import (
    CropCache,
    CropExtractionWorker,
    CropJobMessage,
    deleteTrackCrops,
)
from soccer_homography.data import CHUNK_SIZE, BoundingBox, Track, TrackSegment
from soccer_homography.db import (
    deleteTrackingChunks,
    deleteTrackSegments,
    writeBatchDetections,
    writeBatchTracking,
)
from soccer_homography.pipeline.export_encoders import GifEncoder, Mp4Encoder
from soccer_homography.pipeline.frame_renderer import (
    HomographyFrameRenderer,
    HomographyFrameSource,
)
from soccer_homography.inference.clip_model import ClipRoleClassifier
from soccer_homography.inference.crop_inference import (
    CropInferenceJobMessage,
    CropInferenceWorker,
)
from soccer_homography.inference.vlm_model import MoondreamVLM
from soccer_homography.log import logger
from soccer_homography.pipeline.tracking import (
    Command,
    CommandType,
    FrameResult,
    Output,
    OutputType,
    SportsTracker,
)
from soccer_homography.core.workspace import ApplicationWorkspace


def _is_json_safe( value: Any ) -> bool:
  try:
    json.dumps( value )
    return True
  except TypeError:
    return False


class ActiveJobError( RuntimeError ):
  pass


class JobCancelled( RuntimeError ):
  pass


class WebJobManager:
  """Runs blocking inference, crop, heatmap, and export work outside Flask requests."""

  def __init__( self, workspace: ApplicationWorkspace, on_event: Callable[ [ dict ], None ] | None = None ) -> None:
    self.workspace = workspace
    # Optional callback invoked when the job state snapshot changes; used to
    # push updates to long-lived SSE clients without polling.
    self.on_event = on_event
    self.lock = threading.RLock()
    self.job: dict[ str, Any ] | None = None
    self.cancel_event = threading.Event()
    self.active_tracker: SportsTracker | None = None
    self.active_crop_worker: CropExtractionWorker | None = None
    self.active_inference_worker: CropInferenceWorker | None = None
    self.crop_cache: CropCache = {}
    self.crop_cache_clip_id: int | None = None
    # Keyed by (track_id, segment_start); inner dict keyed by frame number.
    # Segment start is part of the key because a track can hold segments that
    # belong to different people after ReID gaps.
    self.identification_results: dict[ tuple[ int, int ], dict[ int, Any ] ] = {}

  def status( self ) -> dict[ str, Any ] | None:
    with self.lock:
      job = dict( self.job ) if self.job is not None else None
      result = job.get( "result" ) if job is not None else None
      if isinstance( result, dict ):
        job[ "result" ] = { key: value for key, value in result.items() if _is_json_safe( value ) }
      return job

  def _job_snapshot( self ) -> dict[ str, Any ] | None:
    # The job dict can carry non-JSON-serializable payloads (e.g. job results
    # or workspace references); only emit JSON-safe fields to push consumers.
    if self.job is None:
      return None
    snapshot = { key: self.job[ key ] for key in ( "id", "kind", "status", "completed", "total", "error" ) }
    result = self.job.get( "result" )
    if isinstance( result, dict ):
      snapshot[ "result" ] = { key: value for key, value in result.items() if _is_json_safe( value ) }
    return snapshot

  def _notify_job( self ) -> None:
    if self.on_event is not None:
      try:
        snapshot = self._job_snapshot()
        self.on_event( { "event": "job", "job": snapshot} )
      except Exception:
        logger.exception( "Failed to push job state update to subscribers" )

  def start_detection( self, start: int, end: int ) -> dict[ str, Any ]:
    with self.workspace.lock:
      self._ensure_idle()
      self._validate_range( start, end )
      if self.workspace.state.cap is None or self.workspace.video_data is None:
        raise ValueError( "Load a video clip before running detection." )
      clip_id = self.workspace.state.curClipID
      video_file = self.workspace.state.videoFile
      for frame in range( start, end + 1 ):
        self.workspace.state.boxes.pop( frame, None )
      return self._start(
          "detection",
          end - start + 1,
          lambda job_id: self._run_tracker( job_id, CommandType.RUN_BBOX, clip_id, video_file, start, end ),
      )

  def start_tracking( self, start: int, end: int ) -> dict[ str, Any ]:
    with self.workspace.lock:
      self._ensure_idle()
      self._validate_range( start, end )
      if self.workspace.state.cap is None or self.workspace.video_data is None:
        raise ValueError( "Load a video clip before running tracking." )
      if not any( start <= frame <= end for frame in self.workspace.state.boxes ):
        raise ValueError( "Run detection for at least one frame in the selected range first." )
      clip_id = self.workspace.state.curClipID
      video_file = self.workspace.state.videoFile
      sliced = { frame: list( boxes ) for frame, boxes in self.workspace.state.boxes.items() if start <= frame <= end }
      for track in self.workspace.state.tracks.values():
        track.boxes = [ box for box in track.boxes if not start <= box.frame <= end ]
        track.clearHomography()
        track.refreshSegments()
      self.workspace.state.tracks = { track_id: track for track_id, track in self.workspace.state.tracks.items() if track.boxes }
      return self._start(
          "tracking",
          end - start + 1,
          lambda job_id: self._run_tracker( job_id, CommandType.RUN_TRACK, clip_id, video_file, start, end, sliced ),
      )

  def start_crops( self, max_crops: int = 6 ) -> dict[ str, Any ]:
    if not 1 <= max_crops <= 50:
      raise ValueError( "Crops per track segment must be between 1 and 50." )
    with self.workspace.lock:
      self._ensure_idle()
      if self.workspace.state.curClipID <= 0 or not self.workspace.state.videoFile:
        raise ValueError( "Load a registered clip before collecting crops." )
      unknown_segments = []
      for track in self.workspace.state.tracks.values():
        for segment in track.segments:
          if segment.person_id is None:
            boxes = [ box for box in track.boxes if segment.frame_start <= box.frame <= segment.frame_end ]
            if boxes:
              unknown_segments.append( ( track.id, segment.frame_start, boxes ) )
      if not unknown_segments:
        raise ValueError( "No unassigned track segments with bounding boxes were found." )
      clip_id = self.workspace.state.curClipID
      video_file = self.workspace.state.videoFile
      self.crop_cache.clear()
      self.identification_results.clear()
      return self._start(
          "crops",
          len( unknown_segments ),
          lambda job_id: self._run_crops( job_id, clip_id, video_file, unknown_segments, max_crops ),
      )

  def start_identification(
      self,
      track_id: int,
      frame: int,
      model_name: str,
      prompt: str,
      segment_start: int | None = None,
  ) -> dict[ str, Any ]:
    with self.workspace.lock:
      self._ensure_idle()
      track = self.workspace.state.tracks.get( track_id )
      if track is None:
        raise ValueError( f"Track {track_id} was not found." )
      segments = track.segments or [ TrackSegment( frame_start=0, frame_end=frame ) ]
      if segment_start is None:
        segment = track.segmentAt( frame ) or segments[ -1 ]
      else:
        matches = [ s for s in segments if s.frame_start == segment_start ]
        if not matches:
          raise ValueError( f"Track {track_id} has no segment starting at frame {segment_start}." )
        segment = matches[ 0 ]
      if self.crop_cache_clip_id != self.workspace.state.curClipID:
        raise ValueError( "Collect crops for the loaded clip before identification." )
      crops = list( self.crop_cache.get( ( track_id, segment.frame_start ), [] ) )
      clip_id = self.workspace.state.curClipID
      if not crops:
        raise ValueError( "Collect crops for the selected track segment before identification." )
      if model_name not in ( "CLIP", "VLM" ):
        raise ValueError( f"Unsupported identification model: {model_name}" )
      if model_name == "VLM" and not prompt.strip():
        raise ValueError( "The VLM identification prompt cannot be empty." )
      resolved_segment_start = segment.frame_start
      return self._start(
          "identification",
          len( crops ),
          lambda job_id: self._run_identification( job_id, clip_id, track_id, resolved_segment_start, crops, model_name, prompt ),
      )

  def start_heatmap( self ) -> dict[ str, Any ]:
    with self.workspace.lock:
      self._ensure_idle()
      tracks = list( self.workspace.state.tracks.values() )
      if not tracks:
        raise ValueError( "Load tracking data before generating heatmaps." )
      frame_rate = 1 / self.workspace.state.frameRate if self.workspace.state.frameRate > 0 else 0.2
      roles_by_person = dict( self.workspace.participation_roles )
      return self._start(
          "heatmap",
          len( tracks ),
          lambda job_id: self._run_heatmap( job_id, tracks, roles_by_person, frame_rate ),
      )

  def start_export(
      self,
      start: int,
      end: int,
      file_format: str,
      include_heatmap: bool,
      full_clip_range: bool = False,
  ) -> dict[ str, Any ]:
    if file_format not in ( "mp4", "gif" ):
      raise ValueError( "Export format must be mp4 or gif." )
    with self.workspace.lock:
      self._ensure_idle()
      video = self.workspace.video_data
      if video is None or self.workspace.state.cap is None:
        raise ValueError( "Load a video clip before exporting." )
      if full_clip_range:
        start, end = 0, video.frames - 1
      self._validate_range( start, end )
      if not self.workspace.state.tracks or self.workspace.state.data.hom4k is None:
        raise ValueError( "Compute a homography and load tracking data before exporting." )
      return self._start(
          "export",
          end - start + 1,
          lambda job_id: self._run_export( job_id, start, end, file_format, include_heatmap ),
      )

  def export_path( self, job_id: str ) -> Path:
    with self.lock:
      if ( self.job is None or self.job[ "id" ] != job_id or self.job[ "kind" ] != "export" or self.job[ "status" ] != "completed" ):
        raise ValueError( "The requested export is not ready." )
      filename = self.job[ "result" ][ "filename" ]
    return Path( "web_exports" ) / filename

  def crops( self, track_id: int ) -> list[ dict[ str, Any ] ]:
    result = []
    for ( cached_track_id, segment_start ), crops in self.crop_cache.items():
      if cached_track_id != track_id:
        continue
      identification = self.identification_results.get( ( cached_track_id, segment_start ), {} )
      for frame, _image in crops:
        answer = identification.get( frame )
        result.append( {
            "track_id": track_id,
            "segment_start": segment_start,
            "frame": frame,
            "role": getattr( answer, "role", None ),
            "confidence": getattr( answer, "confidence", None ),
        } )
    return sorted( result, key=lambda item: ( item[ "segment_start" ], item[ "frame" ] ) )

  def _run_export(
      self,
      job_id: str,
      start: int,
      end: int,
      file_format: str,
      include_heatmap: bool,
  ) -> dict[ str, str ]:
    with self.workspace.lock:
      video_file = self.workspace.state.videoFile
      tracks = dict( self.workspace.state.tracks )
      roles_by_person = dict( self.workspace.participation_roles )
      pitch = self.workspace.state.pitch
    capture = cv2.VideoCapture( video_file )
    if not capture.isOpened():
      capture.release()
      raise OSError( f"Could not open video for export: {video_file}" )
    extension = "mp4" if file_format == "mp4" else "gif"
    output_directory = Path( "web_exports" )
    output_directory.mkdir( parents=True, exist_ok=True )
    output_path = output_directory / f"{job_id}.{extension}"
    renderer = HomographyFrameRenderer(
        pitch,
        pitch.width + 2 * pitch.padding,
        pitch.height + 2 * pitch.padding,
        include_heatmap,
        scale=2,
    )
    frame_source = HomographyFrameSource( tracks, roles_by_person )
    frames: list[ Image.Image ] = []
    try:
      for completed, frame in enumerate( frame_source.iterFrames( start, end + 1 ), start=1 ):
        self._check_cancelled( job_id )
        frames.append( renderer.render( frame ) )
        self._update( job_id, completed=completed )
      encoder = Mp4Encoder() if file_format == "mp4" else GifEncoder()
      try:
        encoder.save(
            capture,
            frames,
            progress=lambda _completed: self._check_cancelled( job_id ),
            output_path=output_path,
        )
      except JobCancelled:
        output_path.unlink( missing_ok=True )
        raise
    finally:
      capture.release()
    return { "filename": output_path.name}

  def ensure_idle( self ) -> None:
    with self.workspace.lock:
      self._ensure_idle()

  def load_clip( self, clip_id: int ):
    self._ensure_idle()
    return self.workspace.load_clip( clip_id )

  def start_clip_load( self, clip_id: int ) -> dict[ str, Any ]:
    """Queue a clip load as a background job so the UI can push completion via SSE.

    ``workspace.load_clip`` keeps heavy I/O (DB reads, VideoCapture open) outside
    its lock and only locks briefly for the atomic state swap, so the job thread
    must not hold the lock while it runs.
    """
    self._ensure_idle()
    return self._start( f"clip-load/{clip_id}", 100, lambda _job_id: self.workspace.load_clip( clip_id ) )

  def _ensure_idle( self ) -> None:
    with self.lock:
      if self.job is not None and self.job[ "status" ] in ( "running", "cancelling" ):
        raise ActiveJobError( f"The {self.job['kind']} job is still running." )

  def cancel( self ) -> dict[ str, Any ]:
    with self.lock:
      if self.job is None or self.job[ "status" ] not in ( "running", "cancelling" ):
        raise ValueError( "There is no active background job to cancel." )
      self.cancel_event.set()
      self.job[ "status" ] = "cancelling"
      if self.active_tracker is not None:
        self.active_tracker.in_queue.put( Command( CommandType.STOP ) )
      if self.active_crop_worker is not None:
        self.active_crop_worker.cancel()
      if self.active_inference_worker is not None:
        self.active_inference_worker.cancel()
      self._notify_job()
      return dict( self.job )

  def delete_tracks( self ) -> dict[ str, int ]:
    with self.workspace.lock:
      with self.lock:
        if self.job is not None and self.job[ "status" ] in ( "running", "cancelling" ):
          raise ActiveJobError( f"Wait for the {self.job['kind']} job to finish before deleting tracks." )
      clip_id = self.workspace.state.curClipID
      if clip_id <= 0:
        raise ValueError( "Load a registered clip before deleting tracks." )
      db = self.workspace.state.db
      if db is None:
        raise RuntimeError( "The database connection is unavailable." )
      deleted_chunks = deleteTrackingChunks( clip_id )
      deleted_crops = deleteTrackCrops( clip_id )
      deleteTrackSegments( db, clip_id )
      self.workspace.state.tracks.clear()
      self.workspace.state.trackChunk = 0
      self.crop_cache.clear()
      self.crop_cache_clip_id = clip_id
      self.identification_results.clear()
      return { "chunks": deleted_chunks, "crops": deleted_crops}

  def _start(
      self,
      kind: str,
      total: int,
      work: Callable[ [ str ], Any ],
  ) -> dict[ str, Any ]:
    with self.lock:
      if self.job is not None and self.job[ "status" ] in ( "running", "cancelling" ):
        raise ActiveJobError( f"The {self.job['kind']} job is still running." )
      job_id = uuid.uuid4().hex
      self.cancel_event = threading.Event()
      self.active_tracker = None
      self.active_crop_worker = None
      self.active_inference_worker = None
      self.job = {
          "id": job_id,
          "kind": kind,
          "status": "running",
          "completed": 0,
          "total": total,
          "error": None,
          "result": None,
      }
      logger.info( f"Started {kind} job {job_id}." )
      thread = threading.Thread( target=self._run_job, args=( job_id, work ), daemon=True, name=f"web-{kind}-{job_id[:8]}" )
      thread.start()
      snapshot = self._job_snapshot()
      self._notify_job()
      return snapshot

  def _run_job( self, job_id: str, work: Callable[ [ str ], Any ] ) -> None:
    try:
      result = work( job_id )
    except JobCancelled:
      logger.info( f"Cancelled background job {job_id}." )
      self._update( job_id, status="cancelled", error=None )
      return
    except Exception as error:
      logger.exception( f"Background job {job_id} failed." )
      self._update( job_id, status="failed", error=str( error ) )
      return
    if self._cancel_requested( job_id ):
      logger.info( f"Cancelled background job {job_id}." )
      self._update( job_id, status="cancelled", error=None )
      return
    logger.info( f"Completed background job {job_id}." )
    self._update( job_id, status="completed", completed=self.job[ "total" ] if self.job else 0, result=result )

  def _cancel_requested( self, job_id: str ) -> bool:
    with self.lock:
      return self.job is not None and self.job[ "id" ] == job_id and self.cancel_event.is_set()

  def _check_cancelled( self, job_id: str ) -> None:
    if self._cancel_requested( job_id ):
      raise JobCancelled( "The background job was cancelled." )

  def _run_tracker(
      self,
      job_id: str,
      mode: CommandType,
      clip_id: int,
      video_file: str,
      start: int,
      end: int,
      detections: dict[ int, list[ BoundingBox ] ] | None = None,
  ) -> None:
    tracker = SportsTracker( self.workspace.state.mdlOpts, video_file )
    tracker.start()
    with self.lock:
      self.active_tracker = tracker
    try:
      tracker.in_queue.put( Command( CommandType.SET_CLIP_ID, payload=clip_id ) )
      if mode == CommandType.RUN_BBOX:
        tracker.in_queue.put( Command( mode, start, end ) )
      else:
        tracker.in_queue.put( Command( CommandType.FEED_BBOX, payload=detections or {} ) )
        tracker.in_queue.put( Command( mode, start, end ) )
      tracker.in_queue.put( Command( CommandType.RESUME ) )
      completed = 0
      last_frame = start - 1
      stop_sent = False
      while True:
        if self._cancel_requested( job_id ) and not stop_sent:
          tracker.in_queue.put( Command( CommandType.STOP ) )
          stop_sent = True
        try:
          output: Output = tracker.out_queue.get( timeout=0.25 )
        except queue.Empty:
          if not tracker.thread.is_alive():
            if self._cancel_requested( job_id ):
              if completed:
                self._persist_job_chunks( mode, clip_id, start, last_frame )
              raise JobCancelled( "The tracking job was cancelled." )
            raise RuntimeError( "The tracking worker exited before reporting completion." )
          continue
        if output.type == OutputType.FRAME_BATCH and isinstance( output.data, list ):
          with self.workspace.lock:
            for result in output.data:
              if not isinstance( result, FrameResult ):
                raise TypeError( "Tracking worker returned an invalid frame result." )
              last_frame = max( last_frame, result.frame )
              if result.mode == CommandType.RUN_BBOX:
                self.workspace.state.boxes[ result.frame ] = list( result.boxes )
              else:
                for track_data in result.tracks:
                  track = self.workspace.state.tracks.get( track_data.tid )
                  if track is None:
                    track = Track( track_data.clip, track_data.tid )
                    self.workspace.state.tracks[ track_data.tid ] = track
                  track.addBox( track_data.data )
              completed += 1
          self._update( job_id, completed=completed )
        elif output.type == OutputType.COMPLETED:
          break
        elif output.type == OutputType.STOP:
          if self._cancel_requested( job_id ):
            if completed:
              self._persist_job_chunks( mode, clip_id, start, last_frame )
            raise JobCancelled( "The tracking job was cancelled." )
          raise RuntimeError( "The tracking worker stopped before completing the job." )
      if self._cancel_requested( job_id ):
        if completed:
          self._persist_job_chunks( mode, clip_id, start, last_frame )
        raise JobCancelled( "The tracking job was cancelled." )
      self._persist_job_chunks( mode, clip_id, start, end )
      if mode == CommandType.RUN_TRACK:
        with self.workspace.lock:
          self.workspace.recompute_tracks()
    finally:
      if tracker.thread.is_alive():
        tracker.in_queue.put( Command( CommandType.STOP ) )
        tracker.thread.join( timeout=5 )
      with self.lock:
        if self.active_tracker is tracker:
          self.active_tracker = None

  def _persist_job_chunks(
      self,
      mode: CommandType,
      clip_id: int,
      start: int,
      end: int,
  ) -> None:
    with self.workspace.lock:
      for chunk_id in range( start // CHUNK_SIZE, end//CHUNK_SIZE + 1 ):
        lo = chunk_id * CHUNK_SIZE
        hi = lo + CHUNK_SIZE
        if mode == CommandType.RUN_BBOX:
          detections = { frame: list( boxes ) for frame, boxes in self.workspace.state.boxes.items() if lo <= frame < hi }
          writeBatchDetections( clip_id, chunk_id, detections )
        else:
          tracks = [ partial for track in self.workspace.state.tracks.values() if ( partial := track.forExport( lo, hi ) ).boxes ]
          writeBatchTracking( clip_id, chunk_id, tracks )

  def _run_crops(
      self,
      job_id: str,
      clip_id: int,
      video_file: str,
      segments: list[ tuple[ int, int, list[ BoundingBox ] ] ],
      max_crops: int,
  ) -> None:
    messages: queue.Queue[ CropJobMessage ] = queue.Queue()
    worker = CropExtractionWorker( 1, video_file, segments, messages, clip_id=clip_id, max_crops=max_crops )
    with self.lock:
      self.active_crop_worker = worker
    worker.start()
    try:
      while worker.is_alive() or not messages.empty():
        if self._cancel_requested( job_id ):
          worker.cancel()
        try:
          message = messages.get( timeout=0.2 )
        except queue.Empty:
          continue
        if message.kind == "progress":
          self._update( job_id, completed=message.completed, total=message.total )
        elif message.kind == "error":
          raise RuntimeError( f"Crop collection failed: {message.error}" )
        elif message.kind == "done":
          self.crop_cache = message.crops or {}
          self.crop_cache_clip_id = clip_id
          return
      self._check_cancelled( job_id )
      raise RuntimeError( "Crop collection ended without a completion result." )
    finally:
      with self.lock:
        if self.active_crop_worker is worker:
          self.active_crop_worker = None

  def _run_identification(
      self,
      job_id: str,
      clip_id: int,
      track_id: int,
      segment_start: int,
      crops: list[ tuple[ int, Any ] ],
      model_name: str,
      prompt: str,
  ) -> None:
    messages: queue.Queue[ CropInferenceJobMessage ] = queue.Queue()
    model = ClipRoleClassifier() if model_name == "CLIP" else MoondreamVLM()
    worker = CropInferenceWorker( 1, clip_id, track_id, crops, prompt, model, messages )
    with self.lock:
      self.active_inference_worker = worker
    worker.start()
    answers = []
    try:
      while worker.is_alive() or not messages.empty():
        if self._cancel_requested( job_id ):
          worker.cancel()
        try:
          message = messages.get( timeout=0.2 )
        except queue.Empty:
          continue
        if message.kind == "progress":
          self._update( job_id, completed=message.completed, total=message.total )
        elif message.kind == "answer" and message.image_result is not None:
          answers.append( message.image_result )
          self.identification_results.setdefault( ( track_id, segment_start ), {} )[ message.image_result.frame_number ] = message.image_result
        elif message.kind == "error":
          raise RuntimeError( f"{model_name} identification failed: {message.error}" )
        elif message.kind == "done":
          from soccer_homography.inference.crop_inference import mostLikelyRole, roleVoteCounts

          votes = roleVoteCounts( answers )
          role = mostLikelyRole( votes )
          # _run_job stores the returned value as the job result; returning it here
          # (instead of an inline _update) keeps the aggregate in the completion snapshot.
          return {
              "track_id": track_id,
              "segment_start": segment_start,
              "role": role,
              "votes": votes,
              "answers": [ {
                  "frame": answer.frame_number,
                  "role": answer.role,
                  "confidence": getattr( answer, "confidence", None ),
              } for answer in answers ],
          }
      self._check_cancelled( job_id )
      raise RuntimeError( "Identification ended without a completion result." )
    finally:
      with self.lock:
        if self.active_inference_worker is worker:
          self.active_inference_worker = None

  def _run_heatmap(
      self,
      job_id: str,
      tracks: list[ Track ],
      roles_by_person: dict[ int, str ],
      frame_rate: float,
  ) -> None:
    with self.workspace.lock:
      for heatmap in self.workspace.state.heatmaps.values():
        heatmap.reset()
      for index, track in enumerate( tracks, start=1 ):
        self._check_cancelled( job_id )
        for position, box in zip( track.filtered_position, track.boxes ):
          if position is not None:
            role = track.roleAt( box.frame, roles_by_person )
            self.workspace.state.heatmaps[ role ].accumulate( int( position.x ), int( position.y ), frame_rate )
        self._update( job_id, completed=index )

  def heatmap_png( self, role: str ) -> bytes:
    with self.workspace.lock:
      if role not in self.workspace.state.heatmaps:
        raise ValueError( f"Unknown heatmap role: {role}" )
      image = self.workspace.state.heatmaps[ role ].get_display_image( label=role )
      encoded, output = cv2.imencode( ".png", image )
      if not encoded:
        raise RuntimeError( f"Could not encode the {role} heatmap." )
      return output.tobytes()

  def crop_png( self, track_id: int, segment_start: int, frame: int ) -> bytes:
    from io import BytesIO

    from PIL import Image

    crop = next(
        ( image for crop_frame, image in self.crop_cache.get( ( track_id, segment_start ), [] ) if crop_frame == frame ),
        None,
    )
    if crop is None:
      raise ValueError( f"Crop frame {frame} is not cached for track {track_id}." )
    output = BytesIO()
    Image.fromarray( crop ).save( output, format="PNG" )
    return output.getvalue()

  def _validate_range( self, start: int, end: int ) -> None:
    with self.workspace.lock:
      video = self.workspace.video_data
      if video is None:
        raise ValueError( "Load a video clip before selecting a frame range." )
      if start < 0 or end < start or end >= video.frames:
        raise ValueError( f"Frame range must be between 0 and {video.frames - 1}." )

  def _update( self, job_id: str, **values: Any ) -> None:
    with self.lock:
      if self.job is not None and self.job[ "id" ] == job_id:
        self.job.update( values )
        self._notify_job()
