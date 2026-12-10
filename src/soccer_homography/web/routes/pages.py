import hmac
import os

from flask import (
    Blueprint,
    current_app,
    redirect,
    render_template,
    request,
    session,
    url_for,
)

blueprint = Blueprint( "pages", __name__ )


@blueprint.get( "/login" )
def login():
  return render_template( "login.html", error=None )


@blueprint.post( "/login" )
def login_post():
  submitted = request.form.get( "password", "" )
  if not hmac.compare_digest( submitted, current_app.extensions[ "soccer_homography_password" ] ):
    return render_template( "login.html", error="The password was not accepted." ), 401
  session.clear()
  session[ "authenticated" ] = True
  session[ "csrf_token" ] = os.urandom( 32 ).hex()
  return redirect( url_for( "pages.index" ) )


@blueprint.post( "/logout" )
def logout():
  session.clear()
  return redirect( url_for( "pages.login" ) )


@blueprint.get( "/" )
def index():
  return render_template( "index.html", csrf_token=session[ "csrf_token" ] )
