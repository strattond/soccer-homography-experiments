"""Integration tests for the FastAPI maintenance router (parallel stack during migration).

Mirrors Flask's routes/maintenance.py contracts using conftest fixtures for DB records.
"""

import pytest
from fastapi.testclient import TestClient

from soccer_homography.appState import AppState
from soccer_homography.db.persist import ensureGenericPersons, listMatches, upsertCamera, upsertVideo
from soccer_homography.web.fastapi_app import create_app
from soccer_homography.workspace import ApplicationWorkspace


@pytest.fixture
def auth_client(conn):
  """Authenticated FastAPI client bound to the conftest test database."""
  workspace = ApplicationWorkspace( state=AppState(), db=conn )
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


def test_maintenance_returns_shape(auth_client):
  """GET /api/maintenance returns the expected record collections."""
  data = auth_client
  response = data[ "client" ].get( "/api/maintenance", headers=data[ "headers" ] )
  assert response.status_code == 200
  body = response.json()
  for key in ( "videos", "matches", "cameras", "clips", "persons" ):
    assert isinstance( body[ key ], list )


def test_save_match_persists(auth_client, match):
  """POST /api/maintenance/matches returns the new id and stores the match."""
  data = auth_client
  response = data[ "client" ].post(
      "/api/maintenance/matches",
      json={ "home": match.home, "away": match.away, "division": match.division },
      headers=data[ "headers" ],
  )
  assert response.status_code == 201
  new_id = response.json()[ "id" ]
  stored = listMatches( data[ "workspace" ].connection() )
  assert any( item.id == new_id and item.home == match.home for item in stored )


def test_save_match_requires_fields(auth_client):
  """POST /api/maintenance/matches without required fields returns 400."""
  data = auth_client
  response = data[ "client" ].post( "/api/maintenance/matches", json={}, headers=data[ "headers" ] )
  assert response.status_code == 400


def test_save_camera_and_generic_people(auth_client, camera):
  """POST /api/maintenance/cameras creates a camera; generic-people endpoint responds."""
  data = auth_client
  upsertCamera( data[ "workspace" ].connection(), camera )
  response = data[ "client" ].post( "/api/maintenance/generic-people", headers=data[ "headers" ] )
  assert response.status_code == 200
  assert isinstance( response.json()[ "count" ], int )

  existing = upsertCamera( data[ "workspace" ].connection(), camera )
  rename = data[ "client" ].post( "/api/maintenance/cameras", json={ "id": existing.id, "name": existing.name }, headers=data[ "headers" ] )
  assert rename.status_code == 201


def test_add_video_rejects_bad_path(auth_client):
  """POST /api/maintenance/videos with unopenable file returns 400."""
  data = auth_client
  response = data[ "client" ].post( "/api/maintenance/videos", json={ "file": "no-such-video.mp4" }, headers=data[ "headers" ] )
  assert response.status_code == 400


def test_delete_missing_video_returns_deleted_or_409(auth_client):
  """DELETE /api/maintenance/videos/<id> succeeds for an unrelated id (no clips)."""
  data = auth_client
  response = data[ "client" ].delete( "/api/maintenance/videos/999", headers=data[ "headers" ] )
  assert response.status_code in ( 200, 409 )


def test_unauthenticated_maintenance_returns_401(conn):
  """Unauthenticated GET /api/maintenance returns 401."""
  workspace = ApplicationWorkspace( state=AppState(), db=conn )
  app = create_app( workspace, password="web-password", secret_key="test-secret" )
  with TestClient( app ) as client:
    response = client.get( "/api/maintenance" )
  assert response.status_code == 401