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