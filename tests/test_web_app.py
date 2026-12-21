import logging
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from soccer_homography.core.state import AppState
from soccer_homography.data import BoundingBox, Point2D, Track, TrackSegment, VideoData
from soccer_homography.db import (
    Camera,
    Match,
    Video,
    initDB,
    listClips,
    upsertCamera,
    upsertMatch,
    upsertVideo,
)
from soccer_homography.core import jobs as core_jobs
from soccer_homography.web.app import create_app
from soccer_homography.core.jobs import ActiveJobError, WebJobManager
from soccer_homography.core.workspace import ApplicationWorkspace


@pytest.fixture
def web_app(monkeypatch):
  # Keep the factory free of ambient env requirements for these tests.
  monkeypatch.setenv("SOCCER_HOMOGRAPHY_WEB_PASSWORD", "web-password")
  monkeypatch.setenv("SOCCER_HOMOGRAPHY_WEB_SECRET_KEY", "test-secret")
  db = initDB(":memory:")
  workspace = ApplicationWorkspace(state=AppState(), db=db)
  app = create_app(workspace, password="web-password", secret_key="test-secret")
  with TestClient(app) as client:
    yield client, workspace
  workspace.close()


def login(client):
  response = client.post("/login", data={"password": "web-password"}, follow_redirects=False)
  assert response.status_code == 303
  return client.get("/api/state").json()["csrf_token"]


def test_web_app_requires_password_and_signing_key(monkeypatch):
  monkeypatch.delenv("SOCCER_HOMOGRAPHY_WEB_PASSWORD", raising=False)
  monkeypatch.delenv("SOCCER_HOMOGRAPHY_WEB_SECRET_KEY", raising=False)

  with pytest.raises(ValueError, match="SOCCER_HOMOGRAPHY_WEB_PASSWORD"):
    create_app()

  with pytest.raises(ValueError, match="SOCCER_HOMOGRAPHY_WEB_SECRET_KEY"):
    create_app(password="configured")


def test_web_session_cookie_round_trips_login(web_app):
  client, _workspace = web_app
  response = client.post("/login", data={"password": "web-password"}, follow_redirects=False)
  state = client.get("/api/state")

  assert response.status_code == 303
  assert state.status_code == 200
  assert state.json()["csrf_token"]


def test_web_state_includes_pitch_landmarks_and_processed_ranges(web_app):
  client, workspace = web_app
  workspace.state.boxes[0] = [BoundingBox(0, 0, 10, 10, 0.9, 0, 0)]
  workspace.state.boxes[1] = [BoundingBox(1, 1, 11, 11, 0.9, 0, 1)]
  login(client)

  response = client.get("/api/state")

  assert response.status_code == 200
  assert len(response.json()["pitch"]["vertices"]) == 34
  assert len(response.json()["pitch"]["labels"]) == 34
  assert response.json()["processed_ranges"] == [[0, 1]]


def test_homepage_serves_vue_bundle_from_app_static_files(web_app):
  client, _workspace = web_app
  login(client)

  page = client.get("/")
  bundle = client.get("/static/frontend/vue-app.js")
  styles = client.get("/static/frontend/soccer-homography-web-frontend.css")

  assert page.status_code == 200
  assert 'id="vue-migration-root"' in page.text
  assert "/static/frontend/vue-app.js" in page.text
  assert bundle.status_code == 200
  assert styles.status_code == 200
  assert ".frame-viewer-canvas" in styles.text
  assert "position:absolute" in styles.text
  assert "clip-select" in bundle.text
  assert "soccer:frontend-ready" in bundle.text
  assert "soccerHomographyFrontend" in bundle.text


def test_frame_state_api_returns_current_track_positions_and_checks_bounds(web_app):
  client, workspace = web_app

  class VideoMetadata:
    def get(self, property):
      return 2 if property == cv2.CAP_PROP_FRAME_COUNT else 1280

  workspace.video_data = VideoData(VideoMetadata())
  workspace.state.tracks[7] = Track(
      clip=1,
      id=7,
      boxes=[BoundingBox(0, 0, 10, 10, 0.9, 0, 0)],
      segments=[TrackSegment(0, 1, 42)],
      raw_position=[Point2D(1, 2)],
      filtered_position=[Point2D(3, 4)],
  )
  workspace.participation_roles[42] = "home_player"
  login(client)

  response = client.get("/api/frame-state/0")
  out_of_bounds = client.get("/api/frame-state/2")

  assert response.status_code == 200
  assert response.json()["tracks"][0]["raw_position"] == {"x": 1.0, "y": 2.0}
  assert response.json()["tracks"][0]["filtered_position"] == {"x": 3.0, "y": 4.0}
  assert response.json()["tracks"][0]["person_id"] == 42
  assert response.json()["tracks"][0]["role"] == "home_player"
  assert out_of_bounds.status_code == 400


def test_workspace_snapshot_projects_and_clips_field_lines_to_video_dimensions(web_app):
  _client, workspace = web_app

  class VideoMetadata:
    def get(self, property):
      return {
          cv2.CAP_PROP_FRAME_WIDTH: 120,
          cv2.CAP_PROP_FRAME_HEIGHT: 100,
          cv2.CAP_PROP_FRAME_COUNT: 3,
          cv2.CAP_PROP_FPS: 25,
      }.get(property, 0)

  workspace.video_data = VideoData(VideoMetadata())
  workspace.state.data.hom4k = np.eye(3)

  snapshot = workspace.snapshot()

  assert len(snapshot["projected_field_lines"]) == len(workspace.state.cfg.edges) + 96
  np.testing.assert_allclose(snapshot["projected_field_lines"][0], ((0.0, 0.0), (0.0, 13.885)))


def test_workspace_sequential_frame_reads_only_seek_on_discontinuity(web_app):
  _client, workspace = web_app

  class Capture:
    def __init__(self):
      self.index = 0
      self.seek_frames = []

    def isOpened(self):
      return True

    def set(self, _property, frame):
      self.seek_frames.append(frame)
      self.index = frame

    def read(self):
      frame = np.full((2, 2, 3), self.index, dtype=np.uint8)
      self.index += 1
      return True, frame

    def release(self):
      pass

  capture = Capture()
  workspace.state.cap = capture
  workspace.video_data = SimpleNamespace(frames=3)

  workspace.frame_jpeg(0)
  workspace.frame_jpeg(1)
  workspace.frame_jpeg(2)

  assert capture.seek_frames == [0]


def test_workspace_retries_a_failed_sequential_frame_after_seeking(web_app):
  _client, workspace = web_app

  class Capture:
    def __init__(self):
      self.index = 0
      self.seek_frames = []
      self.fail_sequential_read = False

    def isOpened(self):
      return True

    def set(self, _property, frame):
      self.seek_frames.append(frame)
      self.index = frame

    def read(self):
      if self.fail_sequential_read:
        self.fail_sequential_read = False
        return False, None
      frame = np.full((2, 2, 3), self.index, dtype=np.uint8)
      self.index += 1
      return True, frame

    def release(self):
      pass

  capture = Capture()
  workspace.state.cap = capture
  workspace.video_data = SimpleNamespace(frames=3)
  workspace.frame_jpeg(0)

  capture.fail_sequential_read = True
  image = workspace.frame_jpeg(1)

  assert image
  assert capture.seek_frames == [0, 1]
  assert workspace.capture_frame_index == 1


def test_web_export_job_encodes_double_resolution_frames_and_releases_capture(web_app, monkeypatch, tmp_path):
  _client, workspace = web_app
  workspace.state.videoFile = "registered-video.mp4"
  workspace.state.tracks[7] = Track(
      clip=1,
      id=7,
      boxes=[BoundingBox(0, 0, 10, 10, 0.9, 0, 0)],
      segments=[TrackSegment(0, 0, 42)],
      raw_position=[Point2D(1, 2)],
      filtered_position=[Point2D(3, 4)],
  )
  workspace.participation_roles[42] = "home_player"

  class Capture:
    released = False

    def isOpened(self):
      return True

    def release(self):
      self.released = True

  capture = Capture()
  monkeypatch.setattr(core_jobs.cv2, "VideoCapture", lambda _path: capture)
  monkeypatch.chdir(tmp_path)

  class RecordingEncoder:
    dimensions = []
    output_path = None

    def save(self, _source, frames, progress=None, output_path=None):
      self.dimensions = [frame.size for frame in frames]
      self.output_path = output_path
      if progress is not None:
        for index in range(len(frames)):
          progress(index + 1)

  encoder = RecordingEncoder()
  monkeypatch.setattr(core_jobs, "Mp4Encoder", lambda: encoder)
  manager = WebJobManager(workspace)

  result = manager._run_export("export123", 0, 0, "mp4", include_heatmap=False)

  assert encoder.dimensions == [(880, 584)]
  assert encoder.output_path.parent.name == "web_exports"
  assert encoder.output_path.name == "export123.mp4"
  assert result == {"filename": "export123.mp4"}
  assert capture.released


def test_clip_load_enqueues_job_and_numpy_positions_stay_serializable(web_app, monkeypatch):
  client, workspace = web_app
  csrf = login(client)
  workspace.state.curClipID = 1
  workspace.state.tracks[7] = Track(
      clip=1,
      id=7,
      boxes=[BoundingBox(0, 0, 10, 10, 0.9, 0, 0)],
      raw_position=[Point2D(np.float32(1.25), np.float32(2.5))],
  )

  monkeypatch.setattr(workspace, "load_clip", lambda _clip_id: None)
  response = client.post("/api/clips/load", json={"clip_id": 1}, headers={"X-CSRF-Token": csrf})

  assert response.status_code == 202

  state = client.get("/api/state")
  assert state.status_code == 200
  track = [item for item in state.json()["tracks"] if item["id"] == 7][0]
  assert track["raw_position"] == {"x": 1.25, "y": 2.5}


def test_web_api_requires_login_and_csrf_for_workspace_mutations(web_app):
  client, workspace = web_app

  assert client.get("/api/state").status_code == 401
  csrf = login(client)

  # Missing CSRF token must reject the mutation (middleware returns 400).
  unauthorized = client.post(
      "/api/calibration/points",
      json={"image": {"x": 4, "y": 8}, "world": {"x": 10, "y": 12}},
  )
  assert unauthorized.status_code == 400

  response = client.post(
      "/api/calibration/points",
      json={"image": {"x": 4, "y": 8}, "world": {"x": 10, "y": 12}},
      headers={"X-CSRF-Token": csrf},
  )

  assert response.status_code == 200
  assert len(workspace.state.data.img_pts_4k) == 1
  assert response.headers["X-Frame-Options"] == "DENY"
  assert "img-src 'self' data: blob:" in response.headers["Content-Security-Policy"]


def test_web_rejects_non_finite_calibration_points(web_app):
  client, workspace = web_app
  csrf = login(client)

  # Send a raw JSON body so the NaN survives serialization and reaches server validation.
  response = client.post(
      "/api/calibration/points",
      content='{"image": {"x": NaN, "y": 8}, "world": {"x": 10, "y": 12}}',
      headers={"Content-Type": "application/json", "X-CSRF-Token": csrf},
  )

  assert response.status_code == 400
  assert workspace.state.data.img_pts_4k == []


def test_starting_a_second_job_does_not_clear_detections(tmp_path):
  state = AppState()
  workspace = ApplicationWorkspace(db=initDB(tmp_path / "web.db"), state=state)
  manager = WebJobManager(workspace)
  existing = {2: [BoundingBox(1, 2, 3, 4, 0.9, 0, 2)]}
  state.boxes.update(existing)
  manager.job = {
      "id": "running",
      "kind": "tracking",
      "status": "running",
      "completed": 0,
      "total": 1,
  }

  with pytest.raises(ActiveJobError):
    manager.start_detection(2, 2)

  assert state.boxes == existing
  workspace.close()


def test_completed_job_keeps_work_return_value_in_snapshot(tmp_path):
  # Regression: identification aggregates must flow into job["result"] via the worker's
  # return value; previously _run_identification returned None and nulled the aggregate.
  state = AppState()
  workspace = ApplicationWorkspace(db=initDB(tmp_path / "web.db"), state=state)
  manager = WebJobManager(workspace)
  manager.job = {
      "id": "identify",
      "kind": "crop_inference",
      "status": "running",
      "completed": 0,
      "total": 6,
  }

  manager._run_job("identify", lambda job_id: {
      "track_id": 4,
      "segment_start": 0,
      "role": "home_player",
      "votes": {"home_player": 4},
  })

  status = manager.status()
  assert status["status"] == "completed"
  assert status["result"] == {
      "track_id": 4,
      "segment_start": 0,
      "role": "home_player",
      "votes": {"home_player": 4},
  }
  workspace.close()


def test_job_snapshot_sanitizes_non_json_safe_result_values(tmp_path):
  # Regression: role-aggregate results carry values like numpy scalars or domain objects;
  # status()/_notify_job must sanitize them without raising (json import + _is_json_safe).
  state = AppState()
  workspace = ApplicationWorkspace(db=initDB(tmp_path / "web.db"), state=state)
  events: list[dict] = []
  manager = WebJobManager(workspace, on_event=events.append)
  manager.job = {
      "id": "roles",
      "kind": "crop_inference",
      "status": "completed",
      "completed": 1,
      "total": 1,
      "error": None,
      "result": {"aggregate": 0.1847, "boxes": BoundingBox(1, 2, 3, 4, 0.9, 0, 2)},
  }

  status = manager.status()
  assert status["result"] == {"aggregate": 0.1847}

  manager._notify_job()
  assert events[0]["job"]["result"] == {"aggregate": 0.1847}
  workspace.close()


def test_workspace_calibration_mutations_keep_image_and_pitch_points_paired():
  workspace = ApplicationWorkspace(db=initDB(":memory:"))
  index = workspace.add_calibration_pair(Point2D(1, 2), Point2D(3, 4))
  workspace.update_calibration_point(index, "image", Point2D(5, 6))

  assert workspace.state.data.img_pts_4k[0].coords == Point2D(5, 6)
  assert workspace.state.data.world_pts[0].coords == Point2D(3, 4)

  workspace.delete_calibration_point(index)
  assert workspace.state.data.img_pts_4k == []
  assert workspace.state.data.world_pts == []
  workspace.close()


def test_track_plot_api_includes_position_and_velocity_components(web_app):
  client, workspace = web_app
  workspace.state.tracks[7] = Track(
      clip=1,
      id=7,
      boxes=[
          BoundingBox(0, 0, 10, 10, 0.9, 0, 2),
          BoundingBox(1, 1, 11, 11, 0.9, 0, 3),
      ],
      raw_position=[Point2D(1, 2), Point2D(3, 4)],
      raw_velocity=[Point2D(5, 6), Point2D(7, 8)],
      filtered_position=[Point2D(1.5, 2.5), Point2D(3.5, 4.5)],
      filtered_velocity=[Point2D(4, 5), Point2D(6, 7)],
  )
  login(client)

  response = client.get("/api/plots/7")

  assert response.status_code == 200
  assert response.json()["frames"][1]["raw_position"] == {"x": 3.0, "y": 4.0}
  assert response.json()["frames"][1]["filtered_position"] == {"x": 3.5, "y": 4.5}
  assert response.json()["frames"][1]["raw_velocity"] == {"x": 7.0, "y": 8.0}
  assert response.json()["frames"][1]["filtered_velocity"] == {"x": 6.0, "y": 7.0}


def test_web_logs_return_new_application_messages(web_app):
  client, _workspace = web_app
  login(client)
  marker = "web-log-buffer-regression-marker"

  logging.getLogger("SportsTracker").info(marker)
  response = client.get("/api/logs?after=0")

  assert response.status_code == 200
  assert any(marker in record["message"] for record in response.json()["records"])
  assert response.json()["latest_id"] >= 1
  assert client.get("/api/logs?after=invalid").status_code == 400


def test_web_job_can_be_cancelled_through_api(web_app):
  client, _workspace = web_app
  csrf = login(client)
  manager = client.app.state.jobs
  started = threading.Event()

  def wait_for_cancel(job_id):
    started.set()
    manager.cancel_event.wait(2)
    manager._check_cancelled(job_id)

  manager._start("test", 1, wait_for_cancel)
  assert started.wait(1)

  response = client.post("/api/jobs/cancel", json={}, headers={"X-CSRF-Token": csrf})

  assert response.status_code == 202
  deadline = time.monotonic() + 2
  while time.monotonic() < deadline and manager.status()["status"] != "cancelled":
    time.sleep(0.01)
  assert manager.status()["status"] == "cancelled"


def test_maintenance_supports_multi_add_order_and_protected_video_removal(web_app):
  client, workspace = web_app
  csrf = login(client)
  conn = workspace.connection()
  videos = [upsertVideo(conn, Video(0, f"video-{index}.mp4")) for index in range(2)]
  match = upsertMatch(conn, Match(0, None, "Home", "Away", "Division"))
  camera = upsertCamera(conn, Camera(0, "Main"))
  conn.commit()
  headers = {"X-CSRF-Token": csrf}

  added = client.post(
      "/api/maintenance/clips",
      json={"video_ids": [item.id for item in videos], "match_id": match.id, "camera_id": camera.id},
      headers=headers,
  )
  assert added.status_code == 201
  assert [item["sequence"] for item in added.json()["clips"]] == [0, 1]

  repeated = client.post(
      "/api/maintenance/clips",
      json={"video_ids": [videos[0].id], "match_id": match.id, "camera_id": camera.id},
      headers=headers,
  )
  assert repeated.json() == {"clips": [], "skipped": 1}

  clip_ids = [item.id for item in reversed(listClips(conn, match_id=match.id, camera_id=camera.id))]
  reordered = client.put(
      "/api/maintenance/clips/order",
      json={"match_id": match.id, "camera_id": camera.id, "clip_ids": clip_ids},
      headers=headers,
  )
  assert reordered.status_code == 200
  assert [item.id for item in listClips(conn, match_id=match.id, camera_id=camera.id)] == clip_ids
  updated_match = client.post(
      "/api/maintenance/matches",
      json={"id": match.id, "date": "", "home": "Updated", "away": "Away", "division": "Division"},
      headers=headers,
  )
  updated_camera = client.post(
      "/api/maintenance/cameras",
      json={"id": camera.id, "name": "Wide"},
      headers=headers,
  )
  assert updated_match.status_code == 201
  assert updated_camera.status_code == 201
  maintenance = client.get("/api/maintenance").json()
  assert maintenance["matches"][0]["home"] == "Updated"
  assert maintenance["cameras"][0]["name"] == "Wide"
  assert maintenance["clips"][0]["id"] == clip_ids[0]

  removal = client.delete(
      f"/api/maintenance/videos/{videos[0].id}",
      headers=headers,
  )
  assert removal.status_code == 409
  assert "clips" in removal.json()["error"]