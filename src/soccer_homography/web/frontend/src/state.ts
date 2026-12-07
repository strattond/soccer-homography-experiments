import { reactive } from "vue";
import { fetchAppState, fetchClips } from "./api";
import type {
  AppSnapshot,
  BoundingBox,
  ClipSummary,
  FrameSnapshot,
  ImageOptions,
  ModelOptions,
  Participant,
  PitchMetadata,
  Point2D,
  SelectionPoint,
  TrackSnapshot,
  VideoMetadata,
} from "./types";

export const appState = reactive({
  snapshot: null as AppSnapshot | null,
  application: {
    clipId: null as number | null,
    videoPath: null as string | null,
  },
  playback: {
    frame: 0,
    boxes: [] as BoundingBox[],
    processedRanges: [] as [number, number][],
  },
  videoMetadata: null as VideoMetadata | null,
  tracks: [] as TrackSnapshot[],
  participants: [] as Participant[],
  homography: {
    valid: false,
    matrix: null as number[][] | null,
  },
  calibration: {
    imagePoints: [] as SelectionPoint[],
    worldPoints: [] as SelectionPoint[],
    pendingImagePoint: null as Point2D | null,
  },
  options: {
    image: null as ImageOptions | null,
    model: null as ModelOptions | null,
    smoother: "",
  },
  visualization: {
    pitch: null as PitchMetadata | null,
    projectedFieldLines: [] as AppSnapshot["projected_field_lines"],
  },
  selection: {
    selectedTrackId: null as number | null,
    rangeStart: 0,
    rangeEnd: 0,
  },
  clips: [] as ClipSummary[],
  selectedClipId: null as number | null,
  status: {
    ready: false,
    loadingClip: false,
    error: "",
  },
});

export function applyAppSnapshot(snapshot: AppSnapshot): void {
  appState.snapshot = snapshot;
  appState.application.clipId = snapshot.clip_id;
  appState.application.videoPath = snapshot.video;
  appState.playback.frame = snapshot.frame;
  appState.playback.boxes = snapshot.boxes;
  appState.playback.processedRanges = snapshot.processed_ranges;
  appState.videoMetadata = snapshot.video_info;
  appState.tracks = snapshot.tracks;
  appState.participants = snapshot.participants;
  appState.homography.valid = snapshot.homography.valid;
  appState.homography.matrix = snapshot.homography.matrix;
  appState.calibration.imagePoints = snapshot.homography.image_points;
  appState.calibration.worldPoints = snapshot.homography.world_points;
  appState.options.image = snapshot.options.image;
  appState.options.model = snapshot.options.model;
  appState.options.smoother = snapshot.options.smoother;
  appState.visualization.pitch = snapshot.pitch;
  appState.visualization.projectedFieldLines = snapshot.projected_field_lines;

  if (appState.selectedClipId === null && snapshot.clip_id !== null) {
    appState.selectedClipId = snapshot.clip_id;
  }
}

export function applyFrameSnapshot(frameSnapshot: FrameSnapshot): void {
  const previousTracks = new Map((appState.snapshot?.tracks ?? []).map((track) => [track.id, track]));
  const tracks = frameSnapshot.tracks.map((frameTrack) => {
    const previous = previousTracks.get(frameTrack.id);
    return previous
      ? { ...previous, ...frameTrack }
      : { ...frameTrack, box_count: 0, segments: [] };
  });
  const snapshot = appState.snapshot;
  if (!snapshot) return;

  applyAppSnapshot({
    ...snapshot,
    frame: frameSnapshot.frame,
    boxes: frameSnapshot.boxes,
    tracks,
  });
}

export async function refreshClips(): Promise<void> {
  appState.clips = await fetchClips();
}

export async function initializeFrontend(): Promise<AppSnapshot> {
  try {
    const [clips, snapshot] = await Promise.all([fetchClips(), fetchAppState()]);
    appState.clips = clips;
    applyAppSnapshot(snapshot);
    appState.status.ready = true;
    return snapshot;
  } catch (error) {
    appState.status.error = errorMessage(error);
    throw error;
  }
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}
