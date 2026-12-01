from typing import Any

from flask import request

from soccer_homography.data import Point2D


def object_payload() -> dict[ str, Any ]:
  payload = request.get_json()
  if not isinstance( payload, dict ):
    raise ValueError( "A JSON object is required." )
  return payload


def integer(
    payload: Any,
    key: str,
    *,
    minimum: int,
    default: int | None = None,
) -> int:
  value = payload.get( key, default ) if hasattr( payload, "get" ) else default
  if isinstance( value, bool ) or not isinstance( value, int ) or value < minimum:
    raise ValueError( f"{key} must be an integer greater than or equal to {minimum}." )
  return value


def required_string( payload: dict[ str, Any ], key: str ) -> str:
  value = payload.get( key )
  if not isinstance( value, str ) or not value.strip():
    raise ValueError( f"{key} is required." )
  return value.strip()


def optional_string( payload: dict[ str, Any ], key: str ) -> str | None:
  value = payload.get( key )
  if value is None or value == "":
    return None
  if not isinstance( value, str ):
    raise ValueError( f"{key} must be a string." )
  return value


def point_value( payload: dict[ str, Any ], key: str ) -> Point2D:
  value = payload.get( key )
  if not isinstance( value, dict ):
    raise ValueError( f"{key} must contain x and y coordinates." )
  x = value.get( "x" )
  y = value.get( "y" )
  if isinstance( x, bool ) or not isinstance( x, ( int, float ) ):
    raise ValueError( f"{key}.x must be numeric." )
  if isinstance( y, bool ) or not isinstance( y, ( int, float ) ):
    raise ValueError( f"{key}.y must be numeric." )
  return Point2D( float( x ), float( y ) )


def as_point( points: list[ Point2D ], index: int ) -> dict[ str, float ] | None:
  if index >= len( points ) or points[ index ] is None:
    return None
  return { "x": points[ index ].x, "y": points[ index ].y }
