"""Integration tests for the FastAPI tracking router (parallel stack during migration).

Mirrors Flask's routes/tracking.py contracts: status codes and JSON shapes, without driving
the heavy detection/tracking pipeline. Job endpoints are exercised through validation errors
and read-only state endpoints.
"""

import pytest
from fastapi.testclient import TestClient

from soccer_homography.appState import AppState
from soccer_homography.db import initDB
from soccer_homography.web.fastapi_app import create_app
from soccer_homography.workspace import ApplicationWorkspace


@pytest.fixture
def auth_client():
  db = initDB( ":memory:" )
  workspace = ApplicationWorkspace( state=AppState(), db=db )
  app = create_app( workspace, password="web-password", secret_key="test-secret" )

  with TestClient( app ) as client:
    login_resp = client.post( "/login", data={ "password": "web-password" }, follow_redirects=False )
    assert login_resp.status_code == 303
    state_resp = client.get( "/api/state" )
    csrf_token = state_resp.json().get( "csrf_token", "" )

    yield {
        "client": client,
        "workspace": workspace,
        "headers": { "x-csrf-token": csrf_token },
    }

  workspace.close()


def test_job_status_shape(auth_client):
  """GET /api/jobs returns the current job status under a 'job' key."""
  data = auth_client
  response = data[ "client" ].get( "/api/jobs", headers=data[ "headers" ] )
  assert response.status_code == 200
  body = response.json()
  assert "job" in body


def test_detection_job_rejects_bad_payload(auth_client):
  """POST /api/jobs/detection with missing ints returns 400."""
  data = auth_client
  response = data[ "client" ].post( "/api/jobs/detection", json={}, headers=data[ "headers" ] )
  assert response.status_code == 400


def test_heatmap_job_unknown_role_404(auth_client):
  """GET /api/heatmaps/<bad-role>.png returns 404."""
  data = auth_client
  response = data[ "client" ].get( "/api/heatmaps/not-a-role.png", headers=data[ "headers" ] )
  assert response.status_code == 404


def test_plots_missing_track_400(auth_client):
  """GET /api/plots/<unknown-id> returns 400 (ValueError mapping)."""
  data = auth_client
  response = data[ "client" ].get( "/api/plots/12345", headers=data[ "headers" ] )
  assert response.status_code == 400


def test_logs_endpoint_shape(auth_client):
  """GET /api/logs returns records and latest_id."""
  data = auth_client
  response = data[ "client" ].get( "/api/logs?after=0", headers=data[ "headers" ] )
  assert response.status_code == 200
  body = response.json()
  assert "records" in body and "latest_id" in body


def test_unauthenticated_tracking_returns_401():
  """Unauthenticated GET /api/jobs returns 401, not a redirect."""
  workspace = ApplicationWorkspace( state=AppState(), db=initDB( ":memory:" ) )
  app = create_app( workspace, password="web-password", secret_key="test-secret" )
  with TestClient( app ) as client:
    response = client.get( "/api/jobs" )
  assert response.status_code == 401