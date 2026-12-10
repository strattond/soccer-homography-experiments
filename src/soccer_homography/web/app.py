from __future__ import annotations

import argparse
import hmac
import logging
import os

import duckdb
from flask import Flask, Response, jsonify, redirect, request, session, url_for

from soccer_homography.log import logger
from soccer_homography.web.constants import UNSAFE_METHODS
from soccer_homography.web.events import EventHub
from soccer_homography.web.jobs import ActiveJobError, WebJobManager
from soccer_homography.web.log_buffer import web_log_handler
from soccer_homography.web.routes import register_routes
from soccer_homography.workspace import ApplicationWorkspace


def create_app(
    workspace: ApplicationWorkspace | None = None,
    *,
    password: str | None = None,
    secret_key: str | None = None,
    session_cookie_secure: bool = True,
) -> Flask:
  configured_password = password if password is not None else os.getenv( "SOCCER_HOMOGRAPHY_WEB_PASSWORD" )
  configured_secret = secret_key if secret_key is not None else os.getenv( "SOCCER_HOMOGRAPHY_WEB_SECRET_KEY" )
  if not configured_password:
    raise ValueError( "Set SOCCER_HOMOGRAPHY_WEB_PASSWORD before creating the Flask app." )
  if not configured_secret:
    raise ValueError( "Set SOCCER_HOMOGRAPHY_WEB_SECRET_KEY before creating the Flask app." )

  app = Flask( __name__ )
  app.config.update(
      SECRET_KEY=configured_secret,
      SESSION_COOKIE_HTTPONLY=True,
      SESSION_COOKIE_SAMESITE="Lax",
      SESSION_COOKIE_SECURE=session_cookie_secure,
      MAX_CONTENT_LENGTH=16 * 1024 * 1024,
  )
  app_workspace = workspace or ApplicationWorkspace( os.getenv( "SOCCER_HOMOGRAPHY_DB", "soccer_homography.db" ) )
  event_hub = EventHub()
  jobs = WebJobManager( app_workspace, on_event=event_hub.publish )
  application_logger = logging.getLogger( "SportsTracker" )
  if not any( handler is web_log_handler for handler in application_logger.handlers ):
    application_logger.addHandler( web_log_handler )
  if application_logger.level == logging.NOTSET:
    application_logger.setLevel( logging.INFO )
  app.extensions[ "soccer_homography_workspace" ] = app_workspace
  app.extensions[ "soccer_homography_jobs" ] = jobs
  app.extensions[ "soccer_homography_events" ] = event_hub
  app.extensions[ "soccer_homography_password" ] = configured_password

  @app.before_request
  def require_authentication():
    exempt_endpoints = ( "pages.login", "pages.login_post" )
    if request.path.startswith( "/static/" ):
      return None
    if request.endpoint in exempt_endpoints:
      return None
    if not session.get( "authenticated" ):
      if request.path.startswith( "/api/" ):
        return jsonify( { "error": "Authentication required."} ), 401
      return redirect( url_for( "pages.login" ) )
    if request.method in UNSAFE_METHODS:
      expected = session.get( "csrf_token", "" )
      supplied = request.headers.get( "X-CSRF-Token", "" )
      if not expected or not hmac.compare_digest( expected, supplied ):
        return jsonify( { "error": "Invalid or missing CSRF token."} ), 400
      job = jobs.status()
      if job is not None and job[ "status" ] in ( "running", "cancelling" ) and request.endpoint not in ( "pages.logout", "tracking_api.api_cancel_job" ):
        return jsonify( { "error": f"Wait for the {job['kind']} job to finish before changing the workspace."} ), 409
    return None

  @app.after_request
  def set_security_headers( response: Response ) -> Response:
    response.headers.setdefault( "X-Content-Type-Options", "nosniff" )
    response.headers.setdefault( "X-Frame-Options", "DENY" )
    response.headers.setdefault( "Referrer-Policy", "same-origin" )
    response.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'self'; img-src 'self' data: blob:; style-src 'self'; script-src 'self'; "
        "object-src 'none'; base-uri 'self'; frame-ancestors 'none'",
    )
    return response

  @app.errorhandler( ValueError )
  def invalid_request( error: ValueError ):
    return jsonify( { "error": str( error )} ), 400

  @app.errorhandler( ActiveJobError )
  def active_job_conflict( error: ActiveJobError ):
    return jsonify( { "error": str( error )} ), 409

  @app.errorhandler( duckdb.Error )
  def database_error( error: duckdb.Error ):
    logger.exception( "Web request failed while accessing DuckDB." )
    return jsonify( { "error": str( error )} ), 500

  @app.errorhandler( OSError )
  def os_error( error: OSError ):
    logger.exception( "Web request failed while accessing a local file." )
    return jsonify( { "error": str( error )} ), 400

  register_routes( app )
  return app


def main() -> None:
  parser = argparse.ArgumentParser( description="Run the soccer homography Flask web application." )
  parser.add_argument( "--host", default=os.getenv( "SOCCER_HOMOGRAPHY_WEB_HOST", "127.0.0.1" ) )
  parser.add_argument( "--port", type=int, default=int( os.getenv( "SOCCER_HOMOGRAPHY_WEB_PORT", "5000" ) ) )
  parser.add_argument( "--db", default=os.getenv( "SOCCER_HOMOGRAPHY_DB", "soccer_homography.db" ) )
  parser.add_argument( "--cert", default=os.getenv( "SOCCER_HOMOGRAPHY_WEB_CERT" ) )
  parser.add_argument( "--key", default=os.getenv( "SOCCER_HOMOGRAPHY_WEB_KEY" ) )
  args = parser.parse_args()
  if not os.getenv( "SOCCER_HOMOGRAPHY_WEB_PASSWORD" ):
    parser.error( "Set SOCCER_HOMOGRAPHY_WEB_PASSWORD before starting the web server." )
  if not os.getenv( "SOCCER_HOMOGRAPHY_WEB_SECRET_KEY" ):
    parser.error( "Set SOCCER_HOMOGRAPHY_WEB_SECRET_KEY before starting the web server." )
  is_loopback = args.host in ( "127.0.0.1", "localhost", "::1" )
  if not is_loopback and ( not args.cert or not args.key ):
    parser.error( "LAN binding requires TLS; provide --cert/--key or set SOCCER_HOMOGRAPHY_WEB_CERT/WEB_KEY." )
  if ( args.cert is None ) != ( args.key is None ):
    parser.error( "Provide both --cert and --key." )
  ssl_context = ( args.cert, args.key ) if args.cert and args.key else None
  logging.basicConfig( level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s" )
  app = create_app(
      ApplicationWorkspace( args.db ),
      session_cookie_secure=not is_loopback,
  )
  app.run(
      host=args.host,
      port=args.port,
      debug=False,
      use_reloader=False,
      threaded=True,
      ssl_context=ssl_context,
  )
