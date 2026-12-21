from soccer_homography.data import ParticipationRole, roles

ROLE_VALUES: tuple[ ParticipationRole, ...] = roles
DETECTOR_PROFILES = {
    "quality": ( "x", "engine", ( 1280, 1280 ), 1 ),
    "balanced": ( "m", "pt", ( 640, 640 ), 8 ),
    "fast": ( "m", "pt", ( 320, 320 ), 8 ),
}
UNSAFE_METHODS = { "POST", "PUT", "PATCH", "DELETE" }
