from flask import Flask

from soccer_homography.web.routes.maintenance import blueprint as maintenance_blueprint
from soccer_homography.web.routes.pages import blueprint as pages_blueprint
from soccer_homography.web.routes.tracking import blueprint as tracking_blueprint
from soccer_homography.web.routes.workspace import blueprint as workspace_blueprint


def register_routes( app: Flask ) -> None:
  app.register_blueprint( pages_blueprint )
  app.register_blueprint( workspace_blueprint )
  app.register_blueprint( tracking_blueprint )
  app.register_blueprint( maintenance_blueprint )
