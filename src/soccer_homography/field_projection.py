from itertools import pairwise

import numpy as np

from soccer_homography.pitch import SoccerPitchConfiguration

ProjectedSegment = tuple[ tuple[ float, float ], tuple[ float, float ] ]


def _project_point( inverse: np.ndarray, point: tuple[ float, float ] ) -> tuple[ float, float ] | None:
  homogeneous = np.array( [ point[ 0 ], point[ 1 ], 1.0 ] )
  image_point = inverse @ homogeneous
  scale = np.linalg.norm( inverse[ 2 ] ) * np.linalg.norm( homogeneous )
  if not np.isfinite( image_point ).all() or abs( image_point[ 2 ] ) <= np.finfo( float ).eps * scale * 16:
    return None
  image_point /= image_point[ 2 ]
  return float( image_point[ 0 ] ), float( image_point[ 1 ] )


def _clip_to_image(
    start: tuple[ float, float ],
    end: tuple[ float, float ],
    width: int,
    height: int,
) -> ProjectedSegment | None:
  if width <= 0 or height <= 0:
    return None

  x1, y1 = start
  x2, y2 = end
  dx = x2 - x1
  dy = y2 - y1
  lower = 0.0
  upper = 1.0
  for p, q in ( ( -dx, x1 ), ( dx, width - 1 - x1 ), ( -dy, y1 ), ( dy, height - 1 - y1 ) ):
    if p == 0:
      if q < 0:
        return None
      continue
    ratio = q / p
    if p < 0:
      lower = max( lower, ratio )
    else:
      upper = min( upper, ratio )
    if lower > upper:
      return None

  clipped = (
      ( x1 + lower * dx, y1 + lower * dy ),
      ( x1 + upper * dx, y1 + upper * dy ),
  )
  return tuple(
      ( min( max( x, 0.0 ), width - 1 ), min( max( y, 0.0 ), height - 1 ) )
      for x, y in clipped
  )


def project_field_lines(
    homography: np.ndarray,
    configuration: SoccerPitchConfiguration,
    image_width: int,
    image_height: int,
) -> list[ ProjectedSegment ]:
  inverse = np.linalg.inv( homography )
  pitch_segments = [
      ( configuration.vertices[ start - 1 ], configuration.vertices[ end - 1 ] )
      for start, end in configuration.edges
  ]
  radius = configuration.centre_circle_radius
  if radius > 0:
    center = ( configuration.length / 2, configuration.width / 2 )
    circle_points = [
        ( center[ 0 ] + radius * np.cos( angle ), center[ 1 ] + radius * np.sin( angle ) )
        for angle in np.linspace( 0, 2 * np.pi, 97 )
    ]
    pitch_segments.extend( pairwise( circle_points ) )

  projected_segments = []
  for start, end in pitch_segments:
    start_denominator = inverse[ 2 ] @ np.array( [ start[ 0 ], start[ 1 ], 1.0 ] )
    end_denominator = inverse[ 2 ] @ np.array( [ end[ 0 ], end[ 1 ], 1.0 ] )
    if start_denominator * end_denominator <= 0:
      continue

    image_start = _project_point( inverse, start )
    image_end = _project_point( inverse, end )
    if image_start is None or image_end is None:
      continue
    clipped = _clip_to_image( image_start, image_end, image_width, image_height )
    if clipped is not None:
      projected_segments.append( clipped )
  return projected_segments
