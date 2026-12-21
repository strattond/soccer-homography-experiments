"""Smoke tests for the FastAPI replacement stack (parallel to Flask app).

These exercise the new core: factory, auth/session cookie round-trip, and login
redirects — before any routers are ported.
"""

import pytest
from fastapi.testclient import TestClient

from soccer_homography.appState import AppState
from soccer_homography.db import initDB
from soccer_homography.web.fastapi_app import create_app
from soccer_homography.workspace import ApplicationWorkspace


@pytest.fixture
def fastapi_client():
  db = initDB( ":memory:" )
  workspace = ApplicationWorkspace( state=AppState(), db=db )
  app = create_app( workspace, password="web-password", secret_key="test-secret" )
  yield TestClient( app ), workspace
  workspace.close()


def test_login_page_is_served_without_auth(fastapi_client):
  client, _ = fastapi_client
  response = client.get( "/login" )
  assert response.status_code == 200
  assert "The password was not accepted." not in response.text


def test_wrong_password_rejected(fastapi_client):
  client, _ = fastapi_client
  response = client.post( "/login", data={ "password": "wrong" }, follow_redirects=False )
  assert response.status_code == 401


def test_login_sets_session_cookie_and_index_authenticates(fastapi_client):
  client, _ = fastapi_client
  response = client.post( "/login", data={ "password": "web-password" }, follow_redirects=False )
  assert response.status_code == 303
  assert response.headers["location"] == "/"
  assert client.cookies.get( "sh_session" )

  index = client.get( "/" )
  assert index.status_code == 200


def test_unauthenticated_index_redirects_to_login(fastapi_client):
  client, _ = fastapi_client
  response = client.get( "/", follow_redirects=False )
  assert response.status_code == 303
  assert response.headers["location"] == "/login"


def test_ws_jobs_replays_snapshot_and_delivers_job_events():
  # Regression: the /ws/jobs handler must forward hub events to clients and exit cleanly
  # on disconnect (shutdown watcher), not block until task cancellation.
  db = initDB( ":memory:" )
  workspace = ApplicationWorkspace( state=AppState(), db=db )
  app = create_app( workspace, password="web-password", secret_key="test-secret" )
  manager = app.state.jobs
  manager.job = {
      "id": "identify",
      "kind": "crop_inference",
      "status": "running",
      "completed": 0,
      "total": 6,
      "error": None,
      "result": None,
  }

  client = TestClient( app )
  client.post( "/login", data={ "password": "web-password" }, follow_redirects=False )
  headers = { "cookie": f"sh_session={client.cookies.get( 'sh_session' )}" }
  with client.websocket_connect( "/ws/jobs", headers=headers ) as socket:
    replayed = socket.receive_json()
    assert replayed["event"] == "job"
    assert replayed["job"]["kind"] == "crop_inference"

    manager._update( "identify", completed=3 )
    live = socket.receive_json()
    assert live["job"]["completed"] == 3
  workspace.close()