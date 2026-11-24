"""Application entry points.

The web server imports this package without importing Tkinter. Desktop symbols
are loaded only when callers request them.
"""

from typing import Any

__all__ = [ "App", "main" ]


def __getattr__( name: str ) -> Any:
  if name == "cv2":
    import cv2

    return cv2
  if name in __all__:
    from soccer_homography.tk_app import App, main

    return { "App": App, "main": main }[ name ]
  try:
    from soccer_homography import tk_app

    return getattr( tk_app, name )
  except AttributeError as error:
    raise AttributeError( f"module {__name__!r} has no attribute {name!r}" ) from error
