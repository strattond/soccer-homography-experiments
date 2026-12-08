export type ParticipationRole =
  | "home_player"
  | "home_goalkeeper"
  | "away_player"
  | "away_goalkeeper"
  | "referee"
  | "unknown";

export interface Point2D {
  x: number;
  y: number;
}

export interface SelectionPoint {
  index: number | null;
  coords: Point2D;
}

export interface VideoMetadata {
  width: number;
  height: number;
  fourcc: number;
  fps: number;
  frames: number;
}

export interface BoundingBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  conf: number;
  cls: number;
  frame: number;
}

export interface TrackSegment {
  frame_start: number;
  frame_end: number;
  person_id: number | null;
}

export interface TrackSnapshot {
  id: number;
  box_count: number;
  boxes: BoundingBox | null;
  segments: TrackSegment[];
  person_id: number | null;
  role: ParticipationRole;
  raw_position: Point2D | null;
  filtered_position: Point2D | null;
}

export interface FrameTrackSnapshot {
  id: number;
  boxes: BoundingBox | null;
  person_id: number | null;
  role: ParticipationRole;
  raw_position: Point2D | null;
  filtered_position: Point2D | null;
}

export interface FrameSnapshot {
  frame: number;
  boxes: BoundingBox[];
  tracks: FrameTrackSnapshot[];
}

export interface CropItem {
  track_id: number;
  segment_start: number;
  frame: number;
  role: string | null;
  confidence?: number | null;
}

export interface IdentificationResult {
  track_id?: number;
  segment_start?: number | null;
  role: string | null;
  votes?: Record<string, number>;
}

export interface PlotFrame {
  frame: number;
  raw_position: Point2D | null;
  raw_velocity: Point2D | null;
  filtered_position: Point2D | null;
  filtered_velocity: Point2D | null;
}

export interface Participant {
  person_id: number;
  first_name: string;
  last_name: string;
  shirt_number: number | null;
  role: ParticipationRole;
  is_placeholder: boolean;
}

export interface ClipSummary {
  id: number;
  video: string;
  match: string;
  date: string;
  camera: string;
  sequence: number;
}

export interface ImageOptions {
  showHough: boolean;
  showProjectedField: boolean;
  fitAllHomographyPoints: boolean;
  preBlur: boolean;
  removeSky: boolean;
  edgeEnhance: boolean;
  closeEdges: boolean;
  edgeType: "Canny" | "Scharr";
  lineType: "LineSegmentDetector" | "Hough";
}

export interface ModelOptions {
  withReID: boolean;
  size: string;
  imgSz: number[];
  engine: string;
  batchSize: number;
  cropsPerSegment: number;
  identificationModel: "CLIP" | "VLM";
}

export interface SettingsDraft {
  image: ImageOptions;
  detectorProfile: "quality" | "balanced" | "fast";
  smoother: string;
  cropsPerSegment: number;
  identificationModel: "CLIP" | "VLM";
  identificationPrompt: string;
}

export interface PitchMetadata {
  width: number;
  length: number;
  vertices: [number, number][];
  edges: [number, number][];
  labels: number[];
  scale_x: number;
  scale_y: number;
  padding: number;
}

export interface AppSnapshot {
  clip_id: number | null;
  video: string | null;
  frame: number;
  video_info: VideoMetadata | null;
  homography: {
    image_points: SelectionPoint[];
    world_points: SelectionPoint[];
    valid: boolean;
    matrix: number[][] | null;
  };
  boxes: BoundingBox[];
  tracks: TrackSnapshot[];
  processed_ranges: [number, number][];
  participants: Participant[];
  options: {
    image: ImageOptions;
    model: ModelOptions;
    smoother: string;
  };
  pitch: PitchMetadata;
  projected_field_lines: [[number, number], [number, number]][];
  csrf_token?: string;
}

