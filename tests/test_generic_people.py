from collections import Counter
from soccer_homography.db import (
  Camera,
  ClipDB,
  Match,
  Video,
  listClipParticipants,
  upsertCamera,
  upsertClip,
  upsertMatch,
  upsertVideo,
)
from soccer_homography.core.workspace import ApplicationWorkspace


def test_add_generic_people_to_current_clip_assigns_them_to_clip_match( conn ):
  video = upsertVideo( conn, Video( id=0, file="generic-people.mp4" ) )
  match = upsertMatch( conn, Match( id=0, date=None, home="Home", away="Away", division="D" ) )
  camera = upsertCamera( conn, Camera( id=0, name="Generic test camera" ) )
  clip = upsertClip( conn, ClipDB( id=0, video_id=video.id, match_id=match.id, camera_id=camera.id, sequence=1 ) )
  workspace = ApplicationWorkspace( db=conn )
  workspace.state.curClipID = clip.id
  workspace.state.tracks = {}

  workspace.add_generic_people()

  participants = listClipParticipants( conn, clip.id )
  assert len( participants ) == 47
  assert Counter( participant.role for participant in participants ) == {
      "referee": 3,
      "home_goalkeeper": 2,
      "home_player": 20,
      "away_goalkeeper": 2,
      "away_player": 20,
  }
  assert all( participant.is_placeholder for participant in participants )
