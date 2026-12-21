"""FastAPI application factory + Uvicorn runner (Flask replacement).

Preserves the existing behavior contract:
- env-var password/secret validation identical to the old ``create_app``;
- cookie-based session auth with a per-login CSRF token;
- 401 on ``/api/*``, redirect otherwise when unauthenticated;
- job-active conflict (HTTP 409) via middleware, exempting logout/cancel;
- security headers and error mapping (ValueError→400, ActiveJobError→409, duckdb.Error→500, OSError→400);
- frontend served from the same app/port.

Processing layers (ApplicationWorkspace, WebJobManager, EventHub) stay framework-free;
this module only wires them into request lifecycle via ``request.state`` / dependencies.
"""

from __future__ import annotations

import argparse
import hmac
import logging
import os

import duckdb
from fastapi import FastAPI, Form, HTTPException, Request, Response, status
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from soccer_homography.log import logger
from soccer_homography.web.constants import UNSAFE_METHODS
from soccer_homography.web.events import EventHub
from soccer_homography.web.jobs import ActiveJobError, WebJobManager
from soccer_homography.web.log_buffer import web_log_handler
from soccer_homography.web.routes_fastapi import maintenance as maintenance_routes, tracking as tracking_routes, workspace as workspace_routes, ws_events as ws_events_routes
from soccer_homography.web.session import decode_session, encode_session
from soccer_homography.workspace import ApplicationWorkspace

_TEMPLATE_DIR = os.path.join( os.path.dirname( __file__ ), "templates" )


def create_app(
    workspace: ApplicationWorkspace | None = None,
    *,
    password: str | None = None,
    secret_key: str | None = None,
    session_cookie_secure: bool = True,
) -> FastAPI:
  configured_password = password if password is not None else os.getenv( "SOCCER_HOMOGRAPHY_WEB_PASSWORD" )
  configured_secret = secret_key if secret_key is not None else os.getenv( "SOCCER_HOMOGRAPHY_WEB_SECRET_KEY" )
  if not configured_password:
    raise ValueError( "Set SOCCER_HOMOGRAPHY_WEB_PASSWORD before creating the FastAPI app." )
  if not configured_secret:
    raise ValueError( "Set SOCCER_HOMOGRAPHY_WEB_SECRET_KEY before creating the FastAPI app." )

  app_workspace = workspace or ApplicationWorkspace( os.getenv( "SOCCER_HOMOGRAPHY_DB", "soccer_homography.db" ) )
  event_hub = EventHub()
  jobs = WebJobManager( app_workspace, on_event=event_hub.publish )

  application_logger = logging.getLogger( "SportsTracker" )
  if not any( handler is web_log_handler for handler in application_logger.handlers ):
    application_logger.addHandler( web_log_handler )
  if application_logger.level == logging.NOTSET:
    application_logger.setLevel( logging.INFO )

  app = FastAPI()
  app.state.workspace = app_workspace
  app.state.jobs = jobs
  app.state.events = event_hub
  app.state.password = configured_password
  app.state.secret_key = configured_secret
  app.state.session_cookie_secure = session_cookie_secure

  templates = Jinja2Templates( directory=_TEMPLATE_DIR )
  app.state.templates = templates

  _register_static( app )
  _register_middleware( app )
  _register_error_handlers( app )
  _register_pages( app )

  return app


def _register_static( app: FastAPI ) -> None:
  static_dir = os.path.join( os.path.dirname( __file__ ), "static" )

  @app.get("/static/{filename:path}", name="static")
  async def static_file(request: Request, filename: str):
    file_path = os.path.normpath(os.path.join(static_dir, filename))
    if not file_path.startswith(static_dir):
      raise HTTPException(status_code=404, detail="Not found")
    return FileResponse(file_path)

  app.include_router(workspace_routes.router)
  app.include_router(tracking_routes.router)
  app.include_router(maintenance_routes.router)
  app.include_router(ws_events_routes.router)


def _register_middleware( app: FastAPI ) -> None:
  @app.middleware( "http" )
  async def guard( request: Request, call_next ):
    path = request.url.path
    if path.startswith( "/static/" ):
      response = await call_next( request )
      _apply_security_headers( response )
      return response

    # login bypasses auth/CSRF checks entirely so form posts work before user is authenticated
    if path == "/login":
      response = await call_next( request )
      _apply_security_headers( response )
      return response

    # WebSocket endpoints authenticate via the session cookie themselves.
    if path.startswith( "/ws/" ):
      response = await call_next( request )
      _apply_security_headers( response )
      return response

    session = decode_session( request.cookies.get( "sh_session" ), app.state.secret_key ) or {}
    is_api = path.startswith( "/api/" )

    if not session.get( "authenticated" ):
      if is_api:
        _apply_security_headers( Response( status_code=status.HTTP_401_UNAUTHORIZED ) )
        return JSONResponse( { "error": "Authentication required." }, status_code=401 )
      response = RedirectResponse( url="/login", status_code=303 )
      _apply_security_headers( response )
      return response

    expected = session.get( "csrf_token", "" )
    supplied = request.headers.get( "x-csrf-token", "" )
    method = request.method.upper()
    if method in UNSAFE_METHODS:
      if not hmac.compare_digest( expected, supplied ):
        response = JSONResponse( { "error": "Invalid or missing CSRF token." }, status_code=400 )
        _apply_security_headers( response )
        return response

    job = app.state.jobs.status()
    exempt = path in ( "/logout", "/api/jobs/cancel" )
    if job is not None and job[ "status" ] in ( "running", "cancelling" ) and not exempt:
      response = JSONResponse( { "error": f"Wait for the {job['kind']} job to finish before changing the workspace." }, status_code=409 )
      _apply_security_headers( response )
      return response

    response = await call_next( request )
    _apply_security_headers( response )
    return response


def _apply_security_headers( response: Response ) -> None:
  response.headers.setdefault( "X-Content-Type-Options", "nosniff" )
  response.headers.setdefault( "X-Frame-Options", "DENY" )
  response.headers.setdefault( "Referrer-Policy", "same-origin" )
  response.headers.setdefault(
      "Content-Security-Policy",
      "default-src 'self'; img-src 'self' data: blob:; style-src 'self'; script-src 'self'; "
      "object-src 'none'; base-uri 'self'; frame-ancestors 'none'",
  )


def _register_error_handlers( app: FastAPI ) -> None:
  @app.exception_handler( ValueError )
  async def invalid_request( request, error ):
    return JSONResponse( { "error": str( error )}, status_code=400 )

  @app.exception_handler( ActiveJobError )
  async def active_job_conflict( request, error ):
    return JSONResponse( { "error": str( error )}, status_code=409 )

  @app.exception_handler( duckdb.Error )
  async def database_error( request, error ):
    logger.exception( "Web request failed while accessing DuckDB." )
    return JSONResponse( { "error": str( error )}, status_code=500 )

  @app.exception_handler( OSError )
  async def os_error( request, error ):
    logger.exception( "Web request failed while accessing a local file." )
    return JSONResponse( { "error": str( error )}, status_code=400 )


def _register_pages( app: FastAPI ) -> None:
  templates = app.state.templates

  @app.get( "/login" )
  async def login(request: Request):
    return templates.TemplateResponse( request, name="login.html", context={ "request": request, "error": None })

  @app.post( "/login" )
  async def login_post(request: Request, password: str = Form(default="")):
    if not hmac.compare_digest(password, app.state.password):
      response = templates.TemplateResponse(request, name="login.html", context={ "error": "The password was not accepted." }, status_code=401)
      _apply_security_headers(response)
      return response

    session_payload = { "authenticated": True, "csrf_token": os.urandom(32).hex() }
    cookie_value = encode_session(session_payload, app.state.secret_key)
    response = RedirectResponse(url="/", status_code=303)
    response.set_cookie("sh_session", cookie_value, max_age=None, httponly=True, samesite="Lax")
    _apply_security_headers(response)
    return response

  @app.post("/logout")
  async def logout():
    response = RedirectResponse(url="/login", status_code=303)
    response.delete_cookie("sh_session")
    _apply_security_headers(response)
    return response

  @app.get("/")
  async def index(request: Request):
    session = decode_session(request.cookies.get("sh_session"), app.state.secret_key) or {}
    if not session.get("authenticated"):
      return RedirectResponse(url="/login", status_code=303)
    return templates.TemplateResponse(request, name="index.html", context={"request": request, "csrf_token": session["csrf_token"]})


def main() -> None:
  parser = argparse.ArgumentParser(description="Run the soccer homography FastAPI web application.")
  parser.add_argument("--host", default=os.getenv("SOCCER_HOMOGRAPHY_WEB_HOST","127.0.0.1"))
  parser.add_argument("--port", type=int, default=int(os.getenv("SOCCER_HOMOGRAPHY_WEB_PORT","5000")))
  parser.add_argument("--db", default=os.getenv("SOCCER_HOMOGRAPHY_DB","soccer_homography.db"))
  parser.add_argument("--cert", default=os.getenv("SOCCER_HOMOGRAPHY_WEB_CERT"))
  parser.add_argument("--key", default=os.getenv("SOCCER_HOMOGRAPHY_WEB_KEY"))
  args = parser.parse_args()

  if not os.getenv("SOCCER_HOMOGRAPHY_WEB_PASSWORD"): parser.error("Set SOCCER_HOMOGRAPHY_WEB_PASSWORD before starting the web server.")
  if not os.getenv("SOCCER_HOMOGRAPHY_WEB_SECRET_KEY"): parser.error("Set SOCCER_HOMOGRAPHY_WEB_SECRET_KEY before starting the web server.")

  is_loopback = args.host in ("127.0.0.1","localhost","::1")
  if not is_loopback and (not args.cert or not args.key):
    parser.error("LAN binding requires TLS; provide --cert/--key or set SOCCER_HOMOGRAPHY_WEB_CERT/WEB_KEY.")
  if (args.cert is None) != (args.key is None): parser.error("Provide both --cert and --key.")

  ssl_certfile = args.cert if args.cert else None
  ssl_keyfile = args.key if args.key else None

  logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")

  # Graceful shutdown waits indefinitely for in-flight connections (including long-lived
  # WebSocket/SSE streams) by default; a single Ctrl-C would hang. Cap the wait so one
  # interrupt always finishes shutdown, cancelling any straggler tasks afterwards.
  uvicorn_config = { "host": args.host, "port": args.port, "ssl_certfile": ssl_certfile, "ssl_keyfile": ssl_keyfile, "timeout_graceful_shutdown": 10 }
  app = create_app(ApplicationWorkspace(args.db), session_cookie_secure=not is_loopback)

  import uvicorn
  uvicorn.run(app, **uvicorn_config)


if __name__ == "__main__": main()