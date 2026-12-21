"""Integration tests for the FastAPI workspace router (parallel stack during migration).

These mirror Flask's routes/workspace.py contracts: status codes, JSON shapes, and side effects.
Tests authenticate via login form post, then use session cookie + CSRF token from state response.
"""

import os

import pytest
from fastapi.testclient import TestClient

from soccer_homography.appState import AppState
from soccer_homography.db import initDB
from soccer_homography.web.fastapi_app import create_app
from soccer_homography.workspace import ApplicationWorkspace


@pytest.fixture
def auth_client():
  """Authenticates a client and extracts CSRF token for API requests."""
  db = initDB(":memory:")
  workspace = ApplicationWorkspace(state=AppState(), db=db)
  app = create_app(workspace, password="web-password", secret_key="test-secret")

  with TestClient(app) as client:
    # Login to set session cookie
    login_resp = client.post("/login", data={"password": "web-password"}, follow_redirects=False)
    assert login_resp.status_code == 303

    # Get CSRF token from state endpoint (authenticated after cookie set)
    state_resp = client.get("/api/state")
    csrf_token = state_resp.json().get("csrf_token", "")

    yield {
      "client": client,
      "workspace": workspace,
      "headers": {"Cookie": f"sh_session={login_resp.cookies.get('sh_session')}", "x-csrf-token": csrf_token}
    }

  workspace.close()


def test_unauthenticated_state_returns_401():
  """Unauthenticated /api/state returns 401 (not redirect)."""
  workspace = ApplicationWorkspace(state=AppState(), db=initDB(":memory:"))
  app = create_app(workspace, password="web-password", secret_key="test-secret")
  with TestClient(app) as client:
    response = client.get("/api/state")
  assert response.status_code == 401
  assert "error" in response.json()


def test_state_with_auth_returns_snapshot(auth_client):
  """Authenticated /api/state returns snapshot with CSRF token and job status."""
  data = auth_client
  response = data["client"].get("/api/state", headers=data["headers"])
  assert response.status_code == 200
  body = response.json()
  assert "csrf_token" in body
  assert "job" in body


def test_frame_state_rejects_out_of_range(auth_client):
  """Out-of-range frame index returns 400 (no video loaded)."""
  data = auth_client
  response = data["client"].get("/api/frame-state/999", headers=data["headers"])
  assert response.status_code == 400


def test_video_stream_requires_loaded_clip(auth_client):
  """Range-stream endpoint 404s while no clip is loaded."""
  data = auth_client
  response = data["client"].get("/api/video/stream", headers=data["headers"])
  assert response.status_code == 404


@pytest.fixture
def streaming_video(tmp_path):
  """Writes a tiny synthetic video so range-request behavior can be verified."""
  import cv2

  file = tmp_path / "clip.mp4"
  writer = cv2.VideoWriter(str(file), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 64))
  assert writer.isOpened(), f"OpenCV failed to create {file}"
  import numpy as np

  for i in range(5):
    frame = np.zeros((64, 64, 3), dtype="uint8") + i * 30
    writer.write(frame)
  writer.release()

  workspace = ApplicationWorkspace(state=AppState(), db=initDB(":memory:"))
  app = create_app(workspace, password="web-password", secret_key="test-secret")
  with TestClient(app) as client:
    login = client.post("/login", data={"password": "web-password"}, follow_redirects=False)
    assert login.status_code == 303
    # Inject the file path directly: unit-test the HTTP surface without DB video rows.
    workspace.state.videoFile = str(file)
    yield client, str(file)


def test_video_stream_range_request(streaming_video):
  """A Range request returns 206 with Accept-Ranges and a bounded byte slice."""
  client, _ = streaming_video

  response = client.get("/api/video/stream", headers={"Range": "bytes=16-32"})
  assert response.status_code == 206
  assert response.headers["Accept-Ranges"] == "bytes"
  assert len(response.content) <= 17


def test_ws_jobs_requires_auth():
  """WebSocket connection without a session cookie is rejected (policy violation)."""
  workspace = ApplicationWorkspace(state=AppState(), db=initDB(":memory:"))
  app = create_app(workspace, password="web-password", secret_key="test-secret")
  with TestClient(app) as client:
    from starlette.websockets import WebSocketDisconnect

    with pytest.raises(WebSocketDisconnect):
      with client.websocket_connect("/ws/jobs"):
        pass


def test_ws_jobs_delivers_published_events(auth_client):
  """After login, an event published to the hub reaches the WebSocket client."""
  data = auth_client
  cookie_value = data["client"].cookies.get("sh_session")

  # Login already stored sh_session on the client's cookie jar.
  with data["client"].websocket_connect("/ws/jobs") as ws:
    # Publishing from this thread is safe: EventHub.publish never blocks producers.
    data["client"].app.state.events.publish({"event": "job", "job": {"kind": "ping"}})
    received = ws.receive_json()

  assert isinstance(received, dict)
  assert received.get("event") == "job"


def test_clips_returns_empty_list_without_video(auth_client):
  """Empty clips list when no video configured."""
  data = auth_client
  response = data["client"].get("/api/clips", headers=data["headers"])
  assert response.status_code == 200
  assert response.json() == []


def test_clips_load_validates_clip_id(auth_client):
  """Missing/invalid clip_id returns 400."""
  data = auth_client
  response = data["client"].post("/api/clips/load", json={"wrong_field": "value"}, headers=data["headers"])
  assert response.status_code == 400


def test_calibration_add_requires_valid_points(auth_client):
  """POST /api/calibration/points with missing coords returns 400."""
  data = auth_client
  response = data["client"].post("/api/calibration/points", json={"foo": "bar"}, headers=data["headers"])
  assert response.status_code == 400


def test_calibration_computation_succeeds(auth_client):
  """Adding valid point pair succeeds (even if <2 points, homography not computed)."""
  data = auth_client
  response = data["client"].post("/api/calibration/points", json={
    "image": {"x": 10.5, "y": 20.3},
    "world": {"x": 0.0, "y": 5.0}
  }, headers=data["headers"])
  assert response.status_code == 200


def test_options_update_validates_unknown_field(auth_client):
  """Unknown image option field returns 400."""
  data = auth_client
  response = data["client"].post("/api/options", json={"image": {"badField": True}, "model": {}}, headers=data["headers"])
  assert response.status_code == 400


def test_identification_prompt_roundtrip(auth_client):
  """GET /api/identification-prompt returns prompt string."""
  data = auth_client
  response = data["client"].get("/api/identification-prompt", headers=data["headers"])
  assert response.status_code == 200
  assert "prompt" in response.json()


def test_calibration_export_and_import_validation(auth_client):
  """Export produces JSON payload; import requires a homography object."""
  data = auth_client

  export_resp = data["client"].get("/api/calibration/export", headers=data["headers"])
  assert export_resp.status_code == 200
  exported = export_resp.json()
  assert isinstance(exported, dict)

  # Import without the homography payload is rejected. A successful import
  # additionally requires a loaded clip (save_homography guard), covered later.
  bad_import = data["client"].post("/api/calibration/import", json={"other": 1}, headers=data["headers"])
  assert bad_import.status_code == 400


def test_pitch_png_served(auth_client):
  """/api/pitch.png returns PNG image bytes."""
  data = auth_client
  response = data["client"].get("/api/pitch.png", headers=data["headers"])
  assert response.status_code == 200
  assert response.headers["content-type"] == "image/png"