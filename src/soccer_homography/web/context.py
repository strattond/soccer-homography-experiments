from flask import current_app
from werkzeug.local import LocalProxy

from soccer_homography.web.events import EventHub
from soccer_homography.web.jobs import WebJobManager
from soccer_homography.workspace import ApplicationWorkspace

app_workspace: ApplicationWorkspace = LocalProxy(
    lambda: current_app.extensions[ "soccer_homography_workspace" ],
)
jobs: WebJobManager = LocalProxy(
    lambda: current_app.extensions[ "soccer_homography_jobs" ],
)
events: EventHub = LocalProxy(
    lambda: current_app.extensions[ "soccer_homography_events" ],
)
