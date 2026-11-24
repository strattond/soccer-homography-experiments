from collections.abc import Iterator, Mapping
from copy import copy
from dataclasses import dataclass

import cv2
from PIL import Image, ImageDraw

from soccer_homography.data import ParticipationRole, Point2D, Track, heatmap
from soccer_homography.pitch import SoccerPitchImage

role_colors: dict[ ParticipationRole, str ] = {
  "home_player":        "#ff0000",
  "away_player":        "#0000ff",
  "home_goalkeeper":    "#00ff00",
  "away_goalkeeper":    "#66ccff",
  "unknown":            "#000000",
  "referee":            "#ffffff",
}


@dataclass(frozen=True, slots=True)
class HomographyMarker:
  role: ParticipationRole
  point: Point2D
  smoothed: bool = True


@dataclass(frozen=True, slots=True)
class HomographyFrame:
  frame_number: int
  markers: tuple[ HomographyMarker, ... ]
  heatmap_points: tuple[ Point2D, ... ]


class HomographyFrameSource:

  def __init__(
      self,
      tracks: Mapping[ int, Track ],
      roles_by_person: Mapping[ int, ParticipationRole ],
  ) -> None:
    self.tracks = tracks
    self.roles_by_person = dict( roles_by_person )

  def iterFrames( self, start: int, end: int ) -> Iterator[ HomographyFrame ]:
    for frame_number in range( start, end ):
      markers: list[ HomographyMarker ] = []
      heatmap_points: list[ Point2D ] = []
      for track in self.tracks.values():
        index = track.getListIndex( frame_number )
        if index is None or index >= len( track.raw_position ) or index >= len( track.filtered_position ):
          continue
        role = track.roleAt( frame_number, self.roles_by_person )
        smooth_point = track.filtered_position[ index ]
        markers.extend( (
            HomographyMarker( role, track.raw_position[ index ], False ),
            HomographyMarker( role, smooth_point, True ),
        ) )
        heatmap_points.append( smooth_point )
      yield HomographyFrame( frame_number, tuple( markers ), tuple( heatmap_points ) )


class HomographyFrameRenderer:

  def __init__(
      self,
      pitch: SoccerPitchImage,
      width: int,
      height: int,
      include_heatmap: bool = True,
      scale: int = 1,
  ) -> None:
    if not isinstance( scale, int ) or scale < 1:
      raise ValueError( "Render scale must be a positive integer." )
    self.scale = scale
    self.pitch = pitch if scale == 1 else copy( pitch )
    if scale > 1:
      self.pitch.width = pitch.width * scale
      self.pitch.height = pitch.height * scale
      self.pitch.padding = pitch.padding * scale
      self.pitch.line_thickness = pitch.line_thickness * scale
      self.pitch.point_radius = pitch.point_radius * scale
      self.pitch.makeEmptyPitch()
    self.width = width * scale
    self.height = height * scale
    self.include_heatmap = include_heatmap
    self.scale_width, self.scale_length = self.pitch.get_pitch_scale
    self.heatmap = heatmap(
        1.0,
        int( pitch.cfg.STD_PITCH_WIDTH ),
        int( pitch.cfg.STD_PITCH_LENGTH ),
    )
    margin = 10 * scale
    self.heatmap_width = max( 1, self.width - 2 * margin )
    self.heatmap_height = max( 1, self.height - 2 * margin )
    self.heatmap_offset = ( margin, margin )

  def render( self, frame: HomographyFrame ) -> Image.Image:
    image = Image.fromarray( self.pitch.empty ).crop( ( 0, 0, self.width, self.height ) )
    image = image.convert( "RGBA" )
    if self.include_heatmap:
      for point in frame.heatmap_points:
        self.heatmap.accumulate( int( point.x ), int( point.y ) )
      heatmap_image = self.heatmap.get_display_image()
      heatmap_image = cv2.resize(
          heatmap_image,
          ( self.heatmap_width, self.heatmap_height ),
          interpolation=cv2.INTER_CUBIC,
      )
      overlay = Image.fromarray( heatmap_image )
      image.alpha_composite( overlay, self.heatmap_offset )
    raw_overlay = Image.new( "RGBA", image.size, ( 0, 0, 0, 0 ) )
    raw_draw = ImageDraw.Draw( raw_overlay )
    radius = 6 * self.scale
    for marker in frame.markers:
      x = int( marker.point.x * self.scale_width + self.pitch.padding )
      y = int( marker.point.y * self.scale_length + self.pitch.padding )
      if not marker.smoothed:
        color = role_colors.get( marker.role, "#000000" )
        raw_draw.ellipse(
            ( x - radius, y - radius, x + radius, y + radius ),
            fill=( *tuple( bytes.fromhex( color.lstrip( "#" ) ) ), 128 ),
            outline=( 0, 0, 0, 128 ),
            width=self.scale,
        )
    image.alpha_composite( raw_overlay )
    draw = ImageDraw.Draw( image )
    for marker in frame.markers:
      if not marker.smoothed:
        continue
      x = int( marker.point.x * self.scale_width + self.pitch.padding )
      y = int( marker.point.y * self.scale_length + self.pitch.padding )
      draw.ellipse(
          ( x - radius, y - radius, x + radius, y + radius ),
          fill=role_colors.get( marker.role, "#000000" ),
          outline="black",
          width=self.scale,
      )
    return image.convert( "RGB" )
