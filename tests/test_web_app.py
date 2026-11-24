import numpy as np
import pytest

from soccer_homography.appState import AppState
from soccer_homography.data import BoundingBox, Point2D, Track
from soccer_homography.db import initDB
from soccer_homography.web import create_app
from soccer_homography.web.jobs import ActiveJobError, WebJobManager
from soccer_homography.workspace import ApplicationWorkspace


@pytest.fixture
def web_app():
  db = initDB( ":memory:" )
  workspace = ApplicationWorkspace( state=AppState(), db=db )
  app = create_app( workspace, password="web-password", secret_key="test-secret" )
  app.testing = True
  yield app, workspace
  workspace.close()


def https_client( app ):
  return app.test_client(), { "base_url": "https://localhost" }


def login( client, request_options ):
  response = client.post(
      "/login",
      data={ "password": "web-password" },
      **request_options,
  )
  assert response.status_code == 302
  state = client.get( "/api/state", **request_options )
  return state.json[ "csrf_token" ]


def test_web_app_requires_password_and_signing_key( monkeypatch ):
  monkeypatch.delenv( "SOCCER_HOMOGRAPHY_WEB_PASSWORD", raising=False )
  monkeypatch.delenv( "SOCCER_HOMOGRAPHY_WEB_SECRET_KEY", raising=False )

  with pytest.raises( ValueError, match="SOCCER_HOMOGRAPHY_WEB_PASSWORD" ):
    create_app()

  with pytest.raises( ValueError, match="SOCCER_HOMOGRAPHY_WEB_SECRET_KEY" ):
    create_app( password="configured" )


def test_web_loopback_session_can_use_http( web_app ):
  app, _workspace = web_app
  app.config[ "SESSION_COOKIE_SECURE" ] = False
  client = app.test_client()

  response = client.post( "/login", data={ "password": "web-password" } )
  state = client.get( "/api/state" )

  assert response.status_code == 302
  assert state.status_code == 200
  assert state.json[ "csrf_token" ]


def test_web_state_includes_pitch_landmarks_and_processed_ranges( web_app ):
  app, workspace = web_app
  workspace.state.boxes[ 0 ] = [ BoundingBox( 0, 0, 10, 10, 0.9, 0, 0 ) ]
  workspace.state.boxes[ 1 ] = [ BoundingBox( 1, 1, 11, 11, 0.9, 0, 1 ) ]
  client, request_options = https_client( app )
  login( client, request_options )

  response = client.get( "/api/state", **request_options )

  assert response.status_code == 200
  assert len( response.json[ "pitch" ][ "vertices" ] ) == 34
  assert len( response.json[ "pitch" ][ "labels" ] ) == 34
  assert response.json[ "processed_ranges" ] == [ [ 0, 1 ] ]


def test_clip_load_serializes_numpy_track_positions( web_app, monkeypatch ):
  app, workspace = web_app
  client, request_options = https_client( app )
  csrf = login( client, request_options )
  workspace.state.curClipID = 1
  workspace.state.tracks[ 7 ] = Track(
      clip=1,
      id=7,
      boxes=[ BoundingBox( 0, 0, 10, 10, 0.9, 0, 0 ) ],
      raw_position=[ Point2D( np.float32( 1.25 ), np.float32( 2.5 ) ) ],
  )
  monkeypatch.setattr( workspace, "load_clip", lambda _clip_id: None )

  response = client.post(
      "/api/clips/load",
      json={ "clip_id": 1 },
      headers={ "X-CSRF-Token": csrf },
      **request_options,
  )

  assert response.status_code == 200
  assert response.json[ "tracks" ][ 0 ][ "raw_position" ] == { "x": 1.25, "y": 2.5 }


def test_web_api_requires_login_and_csrf_for_workspace_mutations( web_app ):
  app, workspace = web_app
  client, request_options = https_client( app )

  assert client.get( "/api/state", **request_options ).status_code == 401
  csrf = login( client, request_options )

  assert client.post(
      "/api/calibration/points",
      json={ "image": { "x": 4, "y": 8 }, "world": { "x": 10, "y": 12 } },
      **request_options,
  ).status_code == 400
  response = client.post(
      "/api/calibration/points",
      json={ "image": { "x": 4, "y": 8 }, "world": { "x": 10, "y": 12 } },
      headers={ "X-CSRF-Token": csrf },
      **request_options,
  )

  assert response.status_code == 200
  assert len( workspace.state.data.img_pts_4k ) == 1
  assert response.headers[ "X-Frame-Options" ] == "DENY"


def test_web_rejects_non_finite_calibration_points( web_app ):
  app, workspace = web_app
  client, request_options = https_client( app )
  csrf = login( client, request_options )

  response = client.post(
      "/api/calibration/points",
      json={ "image": { "x": float( "nan" ), "y": 8 }, "world": { "x": 10, "y": 12 } },
      headers={ "X-CSRF-Token": csrf },
      **request_options,
  )

  assert response.status_code == 400
  assert workspace.state.data.img_pts_4k == []


def test_starting_a_second_job_does_not_clear_detections( tmp_path ):
  state = AppState()
  workspace = ApplicationWorkspace( db=initDB( tmp_path / "web.db" ), state=state )
  manager = WebJobManager( workspace )
  existing = { 2: [ BoundingBox( 1, 2, 3, 4, 0.9, 0, 2 ) ] }
  state.boxes.update( existing )
  manager._job = {
      "id": "running",
      "kind": "tracking",
      "status": "running",
      "completed": 0,
      "total": 1,
  }

  with pytest.raises( ActiveJobError ):
    manager.start_detection( 2, 2 )

  assert state.boxes == existing
  workspace.close()


def test_workspace_calibration_mutations_keep_image_and_pitch_points_paired():
  workspace = ApplicationWorkspace( db=initDB( ":memory:" ) )
  index = workspace.add_calibration_pair( Point2D( 1, 2 ), Point2D( 3, 4 ) )
  workspace.update_calibration_point( index, "image", Point2D( 5, 6 ) )

  assert workspace.state.data.img_pts_4k[ 0 ].coords == Point2D( 5, 6 )
  assert workspace.state.data.world_pts[ 0 ].coords == Point2D( 3, 4 )

  workspace.delete_calibration_point( index )
  assert workspace.state.data.img_pts_4k == []
  assert workspace.state.data.world_pts == []
  workspace.close()
