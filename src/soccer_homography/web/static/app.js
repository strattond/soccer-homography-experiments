const csrfToken = document.querySelector('meta[name="csrf-token"]').content;
const roles = ["home_player", "home_goalkeeper", "away_player", "away_goalkeeper", "referee", "unknown"];
const state = {
  app: null,
  clips: [],
  maintenance: null,
  selectedTrack: null,
  pendingImage: null,
  drag: null,
  videoViewport: { scale: 1, panX: 0, panY: 0 },
  videoPanDrag: null,
  panMode: false,
  spacePressed: false,
  houghRequestId: 0,
  jobId: null,
  playbackController: null,
  displayedFrame: null,
  drawnJob: null,
  latestLogId: 0,
};
const videoCanvas = document.getElementById("video-canvas");
const videoContext = videoCanvas.getContext("2d");
const pitchCanvas = document.getElementById("pitch-canvas");
const pitchContext = pitchCanvas.getContext("2d");
const radarCanvas = document.getElementById("radar-canvas");
const radarContext = radarCanvas.getContext("2d");
const pitchImage = new Image();
pitchImage.src = "/api/pitch.png";

function friendly(value) {
  return String(value ?? "").replaceAll("_", " ").replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function notice(message, kind = "success") {
  const element = document.getElementById("notice");
  element.textContent = message;
  element.className = `notice visible ${kind}`;
  if (kind !== "error") window.setTimeout(() => element.classList.remove("visible"), 4500);
}

async function requestJson(path, options = {}) {
  const headers = new Headers(options.headers || {});
  if (options.method && options.method !== "GET") headers.set("X-CSRF-Token", csrfToken);
  if (options.body && !(options.body instanceof FormData)) headers.set("Content-Type", "application/json");
  const response = await fetch(path, { ...options, headers });
  const contentType = response.headers.get("content-type") || "";
  const body = contentType.includes("application/json") ? await response.json() : await response.text();
  if (!response.ok) throw new Error(body?.error || body || `Request failed (${response.status}).`);
  return body;
}

function jsonBody(value) { return JSON.stringify(value); }

async function refreshClips() {
  state.clips = await requestJson("/api/clips");
  const select = document.getElementById("clip-select");
  select.replaceChildren(new Option("Select a clip", ""));
  for (const clip of state.clips) {
    select.add(new Option(`${clip.id} · ${clip.date} · ${clip.match} · ${clip.camera} · #${clip.sequence}`, clip.id));
  }
}

async function loadClip() {
  const clipId = document.getElementById("clip-select").value;
  if (!clipId) throw new Error("Choose a registered clip first.");
  state.app = await requestJson("/api/clips/load", { method: "POST", body: jsonBody({ clip_id: Number(clipId) }) });
  state.selectedTrack = null;
  state.pendingImage = null;
  state.videoImage = null;
  state.displayedFrame = null;
  resetVideoView();
  syncControls();
  await setFrame(0);
  await loadMaintenance();
  notice(`Loaded clip ${clipId}.`);
}

async function refreshState() {
  state.app = await requestJson("/api/state");
  syncControls();
  await drawCurrentFrame();
  renderPitch();
  renderRadar();
  renderSegmentMinimap();
}

function syncControls() {
  if (!state.app) return;
  const app = state.app;
  const video = app.video_info;
  const maxFrame = video ? Math.max(0, video.frames - 1) : 0;
  const slider = document.getElementById("frame-slider");
  slider.max = String(maxFrame);
  slider.value = String(app.frame || 0);
  document.getElementById("frame-input").max = String(maxFrame);
  document.getElementById("frame-input").value = String(app.frame || 0);
  document.getElementById("range-start").max = String(maxFrame);
  document.getElementById("range-end").max = String(maxFrame);
  document.getElementById("range-end").value = String(maxFrame);
  document.getElementById("video-label").textContent = app.video_info
    ? `${app.video} · ${video.width}×${video.height} · ${video.fps} fps · ${video.frames} frames`
    : "Load a clip to begin";
  document.getElementById("homography-status").textContent = app.homography.valid
    ? "Homography computed"
    : `${app.homography.image_points.length} paired calibration point(s); at least 4 required`;
  document.getElementById("fit-all").checked = app.options.image.fitAllHomographyPoints;
  document.getElementById("show-hough").checked = app.options.image.showHough;
  document.getElementById("show-projected").checked = app.options.image.showProjectedField;
  document.getElementById("pre-blur").checked = app.options.image.preBlur;
  document.getElementById("remove-sky").checked = app.options.image.removeSky;
  document.getElementById("edge-enhance").checked = app.options.image.edgeEnhance;
  document.getElementById("close-edges").checked = app.options.image.closeEdges;
  document.getElementById("edge-type").value = app.options.image.edgeType;
  document.getElementById("line-type").value = app.options.image.lineType;
  document.getElementById("smoother").value = app.options.smoother;
  document.getElementById("crop-count").value = String(app.options.model.cropsPerSegment);
  document.getElementById("identification-model").value = app.options.model.identificationModel;
  document.getElementById("detector-profile").value = app.options.model.size === "x"
    ? "quality"
    : app.options.model.imgSz[0] <= 320 ? "fast" : "balanced";
  renderTracks();
  renderParticipants();
  renderCalibrationList();
  renderPitch();
  renderRadar();
  renderSegmentMinimap();
}

function syncTrackSelection() {
  const trackSelect = document.getElementById("track-select");
  const old = state.selectedTrack;
  trackSelect.replaceChildren(new Option("None", ""));
  for (const track of state.app?.tracks || []) {
    trackSelect.add(new Option(`Track ${track.id} (${track.box_count} boxes)`, track.id));
  }
  if (old !== null && state.app?.tracks.some((track) => track.id === old)) {
    trackSelect.value = String(old);
  } else {
    state.selectedTrack = null;
  }
}

function renderTracks({ loadCropImages = true } = {}) {
  const tracks = state.app?.tracks || [];
  document.getElementById("track-count").textContent = `${tracks.length} track(s)`;
  syncTrackSelection();
  const tbody = document.getElementById("track-rows");
  tbody.replaceChildren();
  for (const track of tracks) {
    const row = document.createElement("tr");
    if (track.id === state.selectedTrack) row.classList.add("selected");
    row.addEventListener("click", () => selectTrack(track.id));
    const values = [track.id, track.box_count, track.person_id ? participantName(track.person_id) : "Unknown"];
    for (const value of values) {
      const cell = document.createElement("td");
      cell.textContent = String(value);
      row.append(cell);
    }
    tbody.append(row);
  }
  if (loadCropImages) renderCropGallery();
}

function renderCropGallery() {
  const gallery = document.getElementById("crop-gallery");
  if (state.selectedTrack === null) {
    gallery.replaceChildren();
    return;
  }
  loadCrops().catch(() => gallery.replaceChildren());
}

function participantName(personId) {
  const participant = state.app?.participants.find((item) => item.person_id === personId);
  if (!participant) return `Person #${personId}`;
  const name = `${participant.first_name} ${participant.last_name}`.trim();
  return participant.shirt_number === null ? name : `${name} (#${participant.shirt_number})`;
}

function renderParticipants() {
  const participants = state.app?.participants || [];
  const select = document.getElementById("person-select");
  const previous = select.value;
  select.replaceChildren(new Option("Unknown", ""));
  for (const participant of participants) {
    select.add(new Option(`${participantName(participant.person_id)} · ${friendly(participant.role)}`, participant.person_id));
  }
  select.value = previous;
  const tbody = document.getElementById("participant-rows");
  tbody.replaceChildren();
  for (const participant of participants) {
    const row = document.createElement("tr");
    const person = document.createElement("td");
    person.textContent = participantName(participant.person_id);
    const role = document.createElement("td");
    role.textContent = friendly(participant.role);
    const edit = document.createElement("td");
    const roleSelect = document.createElement("select");
    for (const roleValue of roles) roleSelect.add(new Option(friendly(roleValue), roleValue));
    roleSelect.value = participant.role;
    roleSelect.addEventListener("change", async () => {
      try {
        state.app = await requestJson(`/api/participants/${participant.person_id}`, {
          method: "PATCH", body: jsonBody({ role: roleSelect.value }),
        });
        syncControls();
        renderVideoFrame();
      } catch (error) { notice(error.message, "error"); }
    });
    edit.append(roleSelect);
    row.append(person, role, edit);
    tbody.append(row);
  }
  syncParticipantSelection();
}

function syncParticipantSelection() {
  const frame = state.app?.frame;
  const track = state.app?.tracks?.find((item) => item.id === state.selectedTrack);
  const segment = track?.segments?.find((item) => item.frame_start <= frame && frame <= item.frame_end);
  const personId = segment?.person_id;
  document.getElementById("person-select").value = personId == null ? "" : String(personId);
}

function navigateSegment(direction) {
  const track = state.app?.tracks.find((item) => item.id === state.selectedTrack);
  if (!track?.segments.length) return;
  const frame = state.app.frame;
  const current = track.segments.find((segment) => segment.frame_start <= frame && frame <= segment.frame_end);
  let target = null;
  if (direction > 0) {
    target = current && frame < current.frame_end
      ? current.frame_end
      : track.segments.find((segment) => segment.frame_start > frame)?.frame_start ?? null;
  } else {
    const prior = [...track.segments].reverse().find((segment) => segment.frame_end < frame);
    target = current && frame > current.frame_start ? current.frame_start : prior?.frame_end ?? null;
  }
  if (target !== null) setFrame(target).catch((error) => notice(error.message, "error"));
}

function renderCalibrationList() {
  const list = document.getElementById("calibration-list");
  list.replaceChildren();
  const imagePoints = state.app?.homography.image_points || [];
  const worldPoints = state.app?.homography.world_points || [];
  imagePoints.forEach((point, index) => {
    const item = document.createElement("span");
    item.className = "calibration-entry";
    item.textContent = `${index + 1}: (${Math.round(point.coords.x)}, ${Math.round(point.coords.y)}) ↔ (${worldPoints[index].coords.x.toFixed(1)}, ${worldPoints[index].coords.y.toFixed(1)})`;
    list.append(item);
  });
}

function fitTransform() {
  const fitted = baseFitTransform();
  if (!fitted) return null;
  const viewport = state.videoViewport;
  return {
    scale: fitted.scale * viewport.scale,
    x: fitted.x * viewport.scale + viewport.panX,
    y: fitted.y * viewport.scale + viewport.panY,
  };
}

function baseFitTransform() {
  const video = state.app?.video_info;
  if (!video) return null;
  const scale = Math.min(videoCanvas.width / video.width, videoCanvas.height / video.height);
  return { scale, x: (videoCanvas.width - video.width * scale) / 2, y: (videoCanvas.height - video.height * scale) / 2 };
}

function constrainVideoPan() {
  const video = state.app?.video_info;
  if (!video || state.videoViewport.scale <= 1) {
    state.videoViewport.panX = 0;
    state.videoViewport.panY = 0;
    return;
  }
  const fitted = baseFitTransform();
  const scale = state.videoViewport.scale;
  const contentWidth = video.width * fitted.scale * scale;
  const contentHeight = video.height * fitted.scale * scale;
  const offsetX = fitted.x * scale;
  const offsetY = fitted.y * scale;
  state.videoViewport.panX = contentWidth >= videoCanvas.width
    ? Math.max(videoCanvas.width - offsetX - contentWidth, Math.min(-offsetX, state.videoViewport.panX))
    : 0;
  state.videoViewport.panY = contentHeight >= videoCanvas.height
    ? Math.max(videoCanvas.height - offsetY - contentHeight, Math.min(-offsetY, state.videoViewport.panY))
    : 0;
}

function syncVideoViewControls() {
  document.getElementById("video-zoom-level").textContent = `${Math.round(state.videoViewport.scale * 100)}%`;
  const disabled = !state.app?.video_info;
  for (const id of ["video-zoom-in", "video-zoom-out", "video-view-reset"]) {
    document.getElementById(id).disabled = disabled;
  }
  const canPan = !disabled && state.videoViewport.scale > 1;
  for (const id of ["video-pan-left", "video-pan-up", "video-pan-down", "video-pan-right"]) {
    document.getElementById(id).disabled = !canPan;
  }
  const panMode = document.getElementById("video-pan-mode");
  panMode.disabled = disabled;
  panMode.setAttribute("aria-pressed", String(state.panMode));
  panMode.textContent = state.panMode ? "Pan mode on" : "Drag to pan";
  videoCanvas.classList.toggle("pan-ready", state.panMode && !disabled);
  for (const id of ["video-pan-left", "video-pan-up", "video-pan-down", "video-pan-right"]) {
    document.getElementById(id).title = canPan ? `Pan ${id.replace("video-pan-", "")}` : "Zoom in before panning";
  }
}

function zoomVideoAt(position, factor) {
  if (!state.app?.video_info) return;
  const current = fitTransform();
  const fitted = baseFitTransform();
  const sourceX = (position.x - current.x) / current.scale;
  const sourceY = (position.y - current.y) / current.scale;
  state.videoViewport.scale = Math.max(1, Math.min(8, state.videoViewport.scale * factor));
  state.videoViewport.panX = position.x - (fitted.x + sourceX * fitted.scale) * state.videoViewport.scale;
  state.videoViewport.panY = position.y - (fitted.y + sourceY * fitted.scale) * state.videoViewport.scale;
  constrainVideoPan();
  renderVideoFrame();
}

function resetVideoView() {
  state.videoViewport = { scale: 1, panX: 0, panY: 0 };
  renderVideoFrame();
}

function panVideoBy(deltaX, deltaY) {
  if (!state.app?.video_info) return;
  state.videoViewport.panX += deltaX;
  state.videoViewport.panY += deltaY;
  constrainVideoPan();
  renderVideoFrame();
}

function renderVideoFrame() {
  videoContext.clearRect(0, 0, videoCanvas.width, videoCanvas.height);
  const video = state.app?.video_info;
  const image = state.videoImage;
  if (!video || !image) {
    syncVideoViewControls();
    return;
  }
  const transform = fitTransform();
  videoContext.drawImage(image, transform.x, transform.y, video.width * transform.scale, video.height * transform.scale);
  if (state.app.options.image.showHough) {
    videoContext.strokeStyle = "#00eaff";
    videoContext.lineWidth = 2;
    for (const [x1, y1, x2, y2] of state.houghLines || []) {
      videoContext.beginPath();
      videoContext.moveTo(transform.x + x1 * transform.scale, transform.y + y1 * transform.scale);
      videoContext.lineTo(transform.x + x2 * transform.scale, transform.y + y2 * transform.scale);
      videoContext.stroke();
    }
  }
  drawProjectedField();
  drawVideoBoxes();
  drawImageCalibration();
  syncVideoViewControls();
}

function mergeFrameSnapshot(frameSnapshot) {
  const previousTracks = new Map((state.app?.tracks || []).map((track) => [track.id, track]));
  state.app = {
    ...state.app,
    ...frameSnapshot,
    tracks: frameSnapshot.tracks.map((track) => ({
      ...previousTracks.get(track.id),
      ...track,
    })),
  };
}

async function loadFrameImage(frame, signal) {
  const image = new Image();
  const url = `/api/frame/${frame}.jpg?ts=${Date.now()}`;
  if (!signal) {
    image.src = url;
    await new Promise((resolve, reject) => {
      image.onload = resolve;
      image.onerror = () => reject(new Error("Could not load the current video frame."));
    });
    return image;
  }

  const response = await fetch(url, { signal });
  if (!response.ok) {
    const contentType = response.headers.get("content-type") || "";
    const body = contentType.includes("application/json") ? await response.json() : await response.text();
    const detail = typeof body === "object" && body !== null ? body.error || JSON.stringify(body) : body;
    throw new Error(`Could not load frame ${frame} (${response.status}): ${detail}`);
  }
  const objectUrl = URL.createObjectURL(await response.blob());
  try {
    image.src = objectUrl;
    await new Promise((resolve, reject) => {
      image.onload = resolve;
      image.onerror = () => reject(new Error("Could not load the current video frame."));
    });
    return image;
  } finally {
    URL.revokeObjectURL(objectUrl);
  }
}

async function drawCurrentFrame({ signal } = {}) {
  if (!state.app?.video_info) {
    state.videoImage = null;
    state.displayedFrame = null;
    videoContext.clearRect(0, 0, videoCanvas.width, videoCanvas.height);
    syncVideoViewControls();
    return;
  }
  const requestedFrame = state.app.frame;
  const requestId = (state.frameRequestId || 0) + 1;
  state.frameRequestId = requestId;
  const houghRequestId = ++state.houghRequestId;
  const image = await loadFrameImage(requestedFrame, signal);
  if (requestId !== state.frameRequestId) return;
  const frameSnapshot = await requestJson(`/api/frame-state/${requestedFrame}`, { signal });
  if (requestId !== state.frameRequestId) return;
  mergeFrameSnapshot(frameSnapshot);
  state.videoImage = image;
  state.displayedFrame = requestedFrame;
  state.houghLines = [];
  renderVideoFrame();
  if (state.app.options.image.showHough) {
    const detected = await requestJson(`/api/options/hough/${requestedFrame}`, { signal });
    if (houghRequestId !== state.houghRequestId || requestId !== state.frameRequestId) return;
    state.houghLines = detected.lines;
  }
  if (requestId === state.frameRequestId) renderVideoFrame();
}

async function refreshHoughOverlay() {
  const app = state.app;
  const frame = app?.frame;
  const requestId = ++state.houghRequestId;
  if (!app?.video_info || !app.options.image.showHough) {
    state.houghLines = [];
    renderVideoFrame();
    return;
  }
  state.houghLines = [];
  renderVideoFrame();
  const detected = await requestJson(`/api/options/hough/${frame}`);
  if (requestId !== state.houghRequestId || state.app?.frame !== frame || !state.app.options.image.showHough) return;
  state.houghLines = detected.lines;
  renderVideoFrame();
}

function drawVideoBoxes() {
  if (!state.app?.video_info) return;
  const transform = fitTransform();
  for (const box of state.app.boxes || []) {
    videoContext.strokeStyle = "#35a6ff";
    videoContext.lineWidth = 2;
    videoContext.strokeRect(
      transform.x + box.x1 * transform.scale,
      transform.y + box.y1 * transform.scale,
      (box.x2 - box.x1) * transform.scale,
      (box.y2 - box.y1) * transform.scale,
    );
  }
  for (const track of state.app.tracks || []) {
    const box = track.boxes;
    if (!box) continue;
    videoContext.strokeStyle = track.id === state.selectedTrack ? "#ffdf42" : "#ff7043";
    videoContext.lineWidth = track.id === state.selectedTrack ? 4 : 2;
    const x = transform.x + box.x1 * transform.scale;
    const y = transform.y + box.y1 * transform.scale;
    const width = (box.x2 - box.x1) * transform.scale;
    const height = (box.y2 - box.y1) * transform.scale;
    videoContext.strokeRect(x, y, width, height);
    videoContext.fillStyle = "#101820";
    videoContext.fillRect(x, Math.max(0, y - 20), 70, 19);
    videoContext.fillStyle = "#fff";
    videoContext.font = "14px Segoe UI";
    videoContext.fillText(`#${track.id}`, x + 5, Math.max(14, y - 5));
  }
}

function projectPoint(matrix, x, y) {
  const denominator = matrix[2][0] * x + matrix[2][1] * y + matrix[2][2];
  if (Math.abs(denominator) < 1e-8) return null;
  return {
    x: (matrix[0][0] * x + matrix[0][1] * y + matrix[0][2]) / denominator,
    y: (matrix[1][0] * x + matrix[1][1] * y + matrix[1][2]) / denominator,
  };
}

function invert3(matrix) {
  const [a, b, c] = matrix[0], [d, e, f] = matrix[1], [g, h, i] = matrix[2];
  const determinant = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
  if (Math.abs(determinant) < 1e-12) return null;
  return [
    [(e * i - f * h) / determinant, (c * h - b * i) / determinant, (b * f - c * e) / determinant],
    [(f * g - d * i) / determinant, (a * i - c * g) / determinant, (c * d - a * f) / determinant],
    [(d * h - e * g) / determinant, (b * g - a * h) / determinant, (a * e - b * d) / determinant],
  ];
}

function drawProjectedField() {
  const app = state.app;
  if (!app?.homography.matrix || !app.options.image.showProjectedField) return;
  const inverse = invert3(app.homography.matrix);
  if (!inverse) return;
  const transform = fitTransform();
  const vertices = app.pitch.vertices;
  videoContext.strokeStyle = "rgba(40, 255, 125, .8)";
  videoContext.lineWidth = 2;
  for (const [start, end] of app.pitch.edges) {
    const first = projectPoint(inverse, ...vertices[start - 1]);
    const second = projectPoint(inverse, ...vertices[end - 1]);
    if (!first || !second) continue;
    videoContext.beginPath();
    videoContext.moveTo(transform.x + first.x * transform.scale, transform.y + first.y * transform.scale);
    videoContext.lineTo(transform.x + second.x * transform.scale, transform.y + second.y * transform.scale);
    videoContext.stroke();
  }
}

function drawImageCalibration() {
  const transform = fitTransform();
  for (const [index, item] of (state.app?.homography.image_points || []).entries()) {
    const point = item.coords;
    const x = transform.x + point.x * transform.scale;
    const y = transform.y + point.y * transform.scale;
    videoContext.beginPath();
    videoContext.fillStyle = "#52e28a";
    videoContext.strokeStyle = "#101820";
    videoContext.lineWidth = 2;
    videoContext.arc(x, y, 7, 0, Math.PI * 2);
    videoContext.fill();
    videoContext.stroke();
    videoContext.fillStyle = "#101820";
    videoContext.font = "bold 14px Segoe UI";
    videoContext.fillText(String(index + 1), x + 8, y - 8);
  }
  if (state.pendingImage) {
    videoContext.beginPath();
    videoContext.fillStyle = "#ffe34a";
    videoContext.arc(transform.x + state.pendingImage.x * transform.scale, transform.y + state.pendingImage.y * transform.scale, 7, 0, Math.PI * 2);
    videoContext.fill();
  }
}

function pitchTransform() {
  const pitch = state.app?.pitch;
  return pitch ? { scaleX: pitch.scale_x, scaleY: pitch.scale_y, padding: pitch.padding } : null;
}

function worldToPitch(point) {
  const transform = pitchTransform();
  return { x: point.x * transform.scaleX + transform.padding, y: point.y * transform.scaleY + transform.padding };
}

function pitchToWorld(x, y) {
  const transform = pitchTransform();
  return { x: (x - transform.padding) / transform.scaleX, y: (y - transform.padding) / transform.scaleY };
}

function pitchPointAtCursor(x, y) {
  const pitch = state.app?.pitch;
  if (!pitch) return null;
  const thresholdSquared = 12 ** 2;
  let nearestVertex = null;
  let nearestVertexDistance = thresholdSquared;
  for (const [index, [worldX, worldY]] of pitch.vertices.entries()) {
    const point = worldToPitch({ x: worldX, y: worldY });
    const distance = (x - point.x) ** 2 + (y - point.y) ** 2;
    if (distance <= nearestVertexDistance) {
      nearestVertexDistance = distance;
      nearestVertex = { x: worldX, y: worldY };
    }
  }
  if (nearestVertex) return nearestVertex;

  let nearestLinePoint = null;
  let nearestLineDistance = Number.POSITIVE_INFINITY;
  for (const [start, end] of pitch.edges) {
    const first = worldToPitch({ x: pitch.vertices[start - 1][0], y: pitch.vertices[start - 1][1] });
    const second = worldToPitch({ x: pitch.vertices[end - 1][0], y: pitch.vertices[end - 1][1] });
    const dx = second.x - first.x;
    const dy = second.y - first.y;
    const lengthSquared = dx * dx + dy * dy;
    const ratio = lengthSquared === 0
      ? 0
      : Math.max(0, Math.min(1, ((x - first.x) * dx + (y - first.y) * dy) / lengthSquared));
    const point = { x: first.x + ratio * dx, y: first.y + ratio * dy };
    const distance = (x - point.x) ** 2 + (y - point.y) ** 2;
    if (distance < nearestLineDistance) {
      nearestLineDistance = distance;
      nearestLinePoint = point;
    }
  }
  if (nearestLinePoint && nearestLineDistance <= thresholdSquared) {
    return pitchToWorld(nearestLinePoint.x, nearestLinePoint.y);
  }

  const minX = pitch.padding;
  const minY = pitch.padding;
  const maxX = minX + pitch.length * pitch.scale_x;
  const maxY = minY + pitch.width * pitch.scale_y;
  if (x < minX || x > maxX || y < minY || y > maxY) return null;
  return pitchToWorld(x, y);
}

function renderPitch() {
  pitchContext.clearRect(0, 0, pitchCanvas.width, pitchCanvas.height);
  if (pitchImage.complete && pitchImage.naturalWidth) pitchContext.drawImage(pitchImage, 0, 0, pitchCanvas.width, pitchCanvas.height);
  drawPitchCandidates(pitchContext);
  const worldPoints = state.app?.homography.world_points || [];
  worldPoints.forEach((item, index) => drawPoint(pitchContext, worldToPitch(item.coords), index + 1, "#52e28a"));
}

function drawPitchCandidates(context) {
  const pitch = state.app?.pitch;
  if (!pitch) return;
  pitch.vertices.forEach(([x, y], index) => {
    drawPoint(
      context,
      worldToPitch({ x, y }),
      pitch.labels?.[index] ?? index + 1,
      "#ffe34a",
    );
  });
}

function drawPoint(context, point, label, color, selected = false) {
  context.beginPath();
  context.fillStyle = color;
  context.strokeStyle = selected ? "#ffdf42" : "#102030";
  context.lineWidth = selected ? 3 : 1;
  context.arc(point.x, point.y, 6, 0, Math.PI * 2);
  context.fill();
  context.stroke();
  context.fillStyle = "#102030";
  context.font = "12px Segoe UI";
  context.fillText(String(label), point.x + 7, point.y - 6);
}

function roleColor(role) {
  return {
    home_player: "#e63946",
    home_goalkeeper: "#ff9f1c",
    away_player: "#2979ff",
    away_goalkeeper: "#6c5ce7",
    referee: "#ffd60a",
    unknown: "#222222",
  }[role] || "#222222";
}

function renderRadar() {
  radarContext.clearRect(0, 0, radarCanvas.width, radarCanvas.height);
  if (pitchImage.complete && pitchImage.naturalWidth) radarContext.drawImage(pitchImage, 0, 0, radarCanvas.width, radarCanvas.height);
  for (const track of state.app?.tracks || []) {
    if (!track.filtered_position) continue;
    const transform = pitchTransform();
    const point = { x: track.filtered_position.x * transform.scaleX + transform.padding, y: track.filtered_position.y * transform.scaleY + transform.padding };
    radarContext.beginPath();
    radarContext.fillStyle = roleColor(track.role);
    radarContext.arc(point.x, point.y, track.id === state.selectedTrack ? 8 : 5, 0, Math.PI * 2);
    radarContext.fill();
  }
}

function renderSegmentMinimap() {
  const canvas = document.getElementById("segment-minimap");
  const context = canvas.getContext("2d");
  const width = canvas.width;
  const height = canvas.height;
  const totalFrames = state.app?.video_info?.frames || 0;
  context.clearRect(0, 0, width, height);
  context.fillStyle = "#404040";
  context.fillRect(0, 0, width, height);
  if (totalFrames <= 0) {
    document.getElementById("segment-minimap-label").textContent = "Load a clip to view processed frames and segments";
    return;
  }

  const frameWidth = width / totalFrames;
  for (const [start, end] of state.app.processed_ranges || []) {
    context.fillStyle = "#38845a";
    context.fillRect(start * frameWidth, 0, Math.max(frameWidth, (end - start + 1) * frameWidth), height);
  }
  const track = state.app.tracks.find((item) => item.id === state.selectedTrack);
  for (const segment of track?.segments || []) {
    context.fillStyle = segment.person_id === null ? "#e44848" : "#357ee8";
    context.fillRect(
      segment.frame_start * frameWidth,
      6,
      Math.max(2, (segment.frame_end - segment.frame_start + 1) * frameWidth),
      height - 12,
    );
  }
  const frameX = state.app.frame / Math.max(1, totalFrames - 1) * width;
  context.fillStyle = "#ffe34a";
  context.fillRect(Math.min(width - 2, frameX), 0, 2, height);
  document.getElementById("segment-minimap-label").textContent = track
    ? `Track ${track.id} · ${track.segments.length} segment(s) · red unassigned / blue assigned · yellow current`
    : "Select a track · green processed frames · yellow current frame";
}

function canvasPoint(canvas, event) {
  const rect = canvas.getBoundingClientRect();
  return { x: (event.clientX - rect.left) * canvas.width / rect.width, y: (event.clientY - rect.top) * canvas.height / rect.height };
}

function imagePointAt(event) {
  const position = canvasPoint(videoCanvas, event);
  const transform = fitTransform();
  if (!transform || !state.app?.video_info) return null;
  const x = (position.x - transform.x) / transform.scale;
  const y = (position.y - transform.y) / transform.scale;
  if (x < 0 || y < 0 || x >= state.app.video_info.width || y >= state.app.video_info.height) return null;
  return { x, y };
}

function nearestCalibration(canvas, event, coordinate) {
  const point = canvasPoint(canvas, event);
  const points = coordinate === "image" ? state.app?.homography.image_points : state.app?.homography.world_points;
  let best = null;
  for (const [index, item] of (points || []).entries()) {
    const projected = coordinate === "image"
      ? (() => { const transform = fitTransform(); return { x: transform.x + item.coords.x * transform.scale, y: transform.y + item.coords.y * transform.scale }; })()
      : worldToPitch(item.coords);
    const distance = (projected.x - point.x) ** 2 + (projected.y - point.y) ** 2;
    if (distance < 12 ** 2 && (!best || distance < best.distance)) best = { index, distance };
  }
  return best;
}

async function setFrame(frame, { signal } = {}) {
  if (!state.app?.video_info) return;
  const max = state.app.video_info.frames - 1;
  const value = Math.max(0, Math.min(max, Number(frame) || 0));
  const previousFrame = state.app.frame;
  state.app.frame = value;
  document.getElementById("frame-input").value = String(value);
  document.getElementById("frame-slider").value = String(value);
  try {
    await drawCurrentFrame({ signal });
  } catch (error) {
    const restoredFrame = state.displayedFrame ?? previousFrame;
    state.app.frame = restoredFrame;
    document.getElementById("frame-input").value = String(restoredFrame);
    document.getElementById("frame-slider").value = String(restoredFrame);
    throw error;
  }
  renderTracks({ loadCropImages: false });
  syncParticipantSelection();
  renderRadar();
  renderSegmentMinimap();
}

async function selectTrack(trackId) {
  state.selectedTrack = Number(trackId);
  document.getElementById("track-select").value = String(trackId);
  renderTracks({ loadCropImages: false });
  syncParticipantSelection();
  renderPitch();
  renderRadar();
  renderSegmentMinimap();
  renderVideoFrame();
  try { await drawPlot(); await loadCrops(); }
  catch (error) { notice(error.message, "error"); }
}

async function drawPlot() {
  const context = document.getElementById("plot-canvas").getContext("2d");
  const canvas = context.canvas;
  context.clearRect(0, 0, canvas.width, canvas.height);
  const minFrame = Number(document.getElementById("range-start").value || 0);
  const maxFrame = Number(document.getElementById("range-end").value || 0);
  if (state.selectedTrack === null) {
    context.fillStyle = "#555";
    context.fillText("Select a track with homography data to view plots", 12, 24);
    return;
  }
  if (minFrame > maxFrame) {
    context.fillStyle = "#821f1f";
    context.fillText("Start frame must not exceed finish frame", 12, 24);
    return;
  }
  const selectedTrack = state.selectedTrack;
  const plot = await requestJson(`/api/plots/${selectedTrack}`);
  if (state.selectedTrack !== selectedTrack) return;
  const values = plot.frames.filter((item) => item.frame >= minFrame && item.frame <= maxFrame);
  if (!values.length) {
    context.fillStyle = "#555";
    context.fillText(`No track data between frames ${minFrame} and ${maxFrame}`, 12, 24);
    return;
  }
  const seriesFor = (key, component, name, color, dashed = false) => ({
    name,
    color,
    dashed,
    points: values
      .filter((item) => Number.isFinite(item[key]?.[component]))
      .map((item) => ({ frame: item.frame, value: item[key][component] })),
  });
  const magnitudeSeries = (key, name, color, dashed = false) => ({
    name,
    color,
    dashed,
    points: values
      .filter((item) => Number.isFinite(item[key]?.x) && Number.isFinite(item[key]?.y))
      .map((item) => ({ frame: item.frame, value: Math.hypot(item[key].x, item[key].y) })),
  });
  const chartGap = 12;
  const chartHeight = (canvas.height - chartGap) / 2;
  drawPlotChart(context, {
    left: 8,
    top: 4,
    width: canvas.width - 16,
    height: chartHeight,
    title: "Position (m)",
    minFrame,
    maxFrame,
    frames: values.map((item) => item.frame),
    series: [
      seriesFor("raw_position", "x", "Raw X", "#d38b00", true),
      seriesFor("filtered_position", "x", "Smoothed X", "#d38b00"),
      seriesFor("raw_position", "y", "Raw Y", "#2864a5", true),
      seriesFor("filtered_position", "y", "Smoothed Y", "#2864a5"),
    ],
  });
  const measuredSpeed = magnitudeSeries("raw_velocity", "Measured", "#c62828", true);
  drawPlotChart(context, {
    left: 8,
    top: chartHeight + chartGap,
    width: canvas.width - 16,
    height: chartHeight,
    title: "Velocity (m/s)",
    minFrame,
    maxFrame,
    frames: values.map((item) => item.frame),
    series: [
      seriesFor("filtered_velocity", "x", "Vx", "#d38b00"),
      seriesFor("filtered_velocity", "y", "Vy", "#2864a5"),
      magnitudeSeries("filtered_velocity", "Speed", "#333333"),
      measuredSpeed,
    ],
    speedOutliers: measuredSpeed.points.length ? measuredSpeed.points : null,
  });
}

function drawPlotChart(context, { left, top, width, height, title, minFrame, maxFrame, frames, series, speedOutliers }) {
  const plotLeft = left + 52;
  const plotRight = left + width - 8;
  const plotTop = top + 44;
  const plotBottom = top + height - 23;
  context.fillStyle = "#17212b";
  context.font = "bold 12px Segoe UI";
  context.fillText(title, left + 4, top + 14);
  if (!frames.length || plotRight <= plotLeft || plotBottom <= plotTop) return;

  const samples = series.flatMap((item) => item.points.map((point) => point.value));
  if (speedOutliers) samples.push(-10, 10, ...speedOutliers.map((point) => point.value));
  if (!samples.length) {
    context.fillStyle = "#555";
    context.font = "11px Segoe UI";
    context.textAlign = "left";
    context.fillText("No homography data in this frame range", plotLeft, top + height / 2);
    return;
  }
  let minValue = Math.min(...samples);
  let maxValue = Math.max(...samples);
  if (minValue === maxValue) {
    minValue -= 0.5;
    maxValue += 0.5;
  }
  const padding = (maxValue - minValue) * 0.08;
  minValue -= padding;
  maxValue += padding;
  const frameEnd = maxFrame === minFrame ? maxFrame + 0.5 : maxFrame;
  const frameStart = maxFrame === minFrame ? minFrame - 0.5 : minFrame;
  const x = (frame) => plotLeft + (frame - frameStart) / (frameEnd - frameStart) * (plotRight - plotLeft);
  const y = (value) => plotBottom - (value - minValue) / (maxValue - minValue) * (plotBottom - plotTop);

  context.font = "10px Segoe UI";
  context.textAlign = "right";
  context.textBaseline = "middle";
  context.strokeStyle = "#e5e5e5";
  context.lineWidth = 1;
  for (let tick = 0; tick <= 4; tick += 1) {
    const fraction = tick / 4;
    const tickY = plotBottom - fraction * (plotBottom - plotTop);
    const value = minValue + fraction * (maxValue - minValue);
    context.beginPath();
    context.moveTo(plotLeft, tickY);
    context.lineTo(plotRight, tickY);
    context.stroke();
    context.fillStyle = "#555";
    context.fillText(value.toFixed(1), plotLeft - 6, tickY);
  }
  context.textAlign = "left";
  context.textBaseline = "top";
  context.fillText(String(minFrame), plotLeft, plotBottom + 5);
  context.textAlign = "right";
  context.fillText(String(maxFrame), plotRight, plotBottom + 5);
  context.textAlign = "center";
  context.fillText("Frame", (plotLeft + plotRight) / 2, plotBottom + 5);
  context.textBaseline = "alphabetic";

  if (speedOutliers) {
    const thresholdY = y(10);
    context.strokeStyle = "#c62828";
    context.setLineDash([4, 3]);
    context.beginPath();
    context.moveTo(plotLeft, thresholdY);
    context.lineTo(plotRight, thresholdY);
    context.stroke();
    context.setLineDash([]);
    context.fillStyle = "#c62828";
    context.textAlign = "right";
    context.fillText("10 m/s", plotRight - 2, thresholdY - 3);
  }

  let legendX = plotLeft + 4;
  for (const item of series) {
    context.strokeStyle = item.color;
    context.lineWidth = item.dashed ? 1 : 2;
    context.setLineDash(item.dashed ? [3, 2] : []);
    context.beginPath();
    let active = false;
    for (const point of item.points) {
      if (!Number.isFinite(point.value)) {
        active = false;
        continue;
      }
      if (active) context.lineTo(x(point.frame), y(point.value));
      else context.moveTo(x(point.frame), y(point.value));
      active = true;
    }
    context.stroke();
    context.setLineDash([]);
    context.beginPath();
    context.moveTo(legendX, top + 31);
    context.lineTo(legendX + 12, top + 31);
    context.stroke();
    context.fillStyle = "#333";
    context.textAlign = "left";
    context.fillText(item.name, legendX + 16, top + 34);
    legendX += item.name.length > 9 ? 108 : 82;
  }
  if (speedOutliers) {
    context.fillStyle = "#c62828";
    for (const point of speedOutliers) {
      if (point.value > 10) {
        context.beginPath();
        context.arc(x(point.frame), y(point.value), 3, 0, Math.PI * 2);
        context.fill();
      }
    }
  }
  context.textAlign = "start";
  context.textBaseline = "alphabetic";
}

async function loadCrops() {
  const result = await requestJson(`/api/crops?track_id=${state.selectedTrack}`);
  const gallery = document.getElementById("crop-gallery");
  gallery.replaceChildren();
  for (const crop of result.crops) {
    const figure = document.createElement("figure");
    const image = document.createElement("img");
    image.src = `/api/crops/${crop.track_id}/${crop.segment_start}/${crop.frame}.png`;
    image.alt = `Track ${crop.track_id} frame ${crop.frame}`;
    const caption = document.createElement("figcaption");
    caption.textContent = `Frame ${crop.frame}: ${friendly(crop.role || "not analyzed")}`;
    figure.append(image, caption);
    gallery.append(figure);
  }
}

async function saveOptions() {
  const image = {
    showHough: document.getElementById("show-hough").checked,
    showProjectedField: document.getElementById("show-projected").checked,
    fitAllHomographyPoints: document.getElementById("fit-all").checked,
    preBlur: document.getElementById("pre-blur").checked,
    removeSky: document.getElementById("remove-sky").checked,
    edgeEnhance: document.getElementById("edge-enhance").checked,
    closeEdges: document.getElementById("close-edges").checked,
    edgeType: document.getElementById("edge-type").value,
    lineType: document.getElementById("line-type").value,
  };
  const model = {
    detector_profile: document.getElementById("detector-profile").value,
    smoother: document.getElementById("smoother").value,
    crops_per_segment: Number(document.getElementById("crop-count").value),
    identification_model: document.getElementById("identification-model").value,
    identification_prompt: document.getElementById("identification-prompt").value,
  };
  state.app = await requestJson("/api/options", { method: "POST", body: jsonBody({ image, model }) });
  syncControls();
  await refreshHoughOverlay();
  renderPitch();
  renderRadar();
  renderSegmentMinimap();
  notice("Options updated.");
}

async function startJob(path, body = {}) {
  const result = await requestJson(path, { method: "POST", body: jsonBody(body) });
  state.jobId = result.id;
  document.getElementById("job-status").textContent = `${friendly(result.kind)} running`;
  document.getElementById("cancel-job").disabled = false;
  notice(`${friendly(result.kind)} started.`);
}

document.getElementById("cancel-job").addEventListener("click", async () => {
  try {
    const job = await requestJson("/api/jobs/cancel", { method: "POST", body: "{}" });
    document.getElementById("job-status").textContent = `${friendly(job.kind)} · ${job.status}`;
    document.getElementById("cancel-job").disabled = true;
  } catch (error) { notice(error.message, "error"); }
});

async function refreshLogs() {
  const result = await requestJson(`/api/logs?after=${state.latestLogId}`);
  const output = document.getElementById("logs-content");
  if (result.records.length) {
    const lines = result.records.map((record) =>
      `${record.timestamp} ${record.level.padEnd(7)} ${record.logger}: ${record.message}`);
    output.textContent = [...output.textContent.split("\n").filter(Boolean), ...lines].slice(-300).join("\n");
    output.scrollTop = output.scrollHeight;
  }
  state.latestLogId = result.latest_id;
}

document.getElementById("refresh-logs").addEventListener("click", () => {
  state.latestLogId = 0;
  document.getElementById("logs-content").textContent = "";
  refreshLogs().catch((error) => notice(error.message, "error"));
});
document.getElementById("clear-logs").addEventListener("click", () => {
  document.getElementById("logs-content").textContent = "";
});

async function pollJob() {
  try {
    const { job } = await requestJson("/api/jobs");
    if (job) {
      const active = job.status === "running" || job.status === "cancelling";
      document.getElementById("job-status").textContent = `${friendly(job.kind)} · ${job.status}${job.error ? `: ${job.error}` : ""}`;
      document.getElementById("cancel-job").disabled = !active;
      document.getElementById("cancel-job").textContent = job.status === "cancelling" ? "Cancelling..." : "Cancel job";
      const progress = document.getElementById("job-progress");
      progress.max = Math.max(1, job.total || 1);
      progress.value = job.completed || 0;
      if (["completed", "failed", "cancelled"].includes(job.status) && state.drawnJob !== job.id) {
        state.drawnJob = job.id;
        if (job.status === "completed") {
          if (job.kind === "identification") showIdentification(job.result);
          notice(`${friendly(job.kind)} completed.`);
          await refreshState();
          if (job.kind === "crops") await loadCrops();
          if (job.kind === "heatmap") refreshHeatmap();
          if (job.kind === "export" && job.result?.filename) {
            const download = document.createElement("a");
            download.href = `/api/exports/${job.id}`;
            download.textContent = `Download ${job.result.filename}`;
            download.className = "file-button secondary";
            document.getElementById("job-status").append(" ", download);
          }
        } else if (job.status === "cancelled") {
          notice(`${friendly(job.kind)} cancelled.`);
          await refreshState();
        } else {
          notice(job.error || `${friendly(job.kind)} failed.`, "error");
        }
      }
    } else {
      document.getElementById("job-status").textContent = "No background job";
      document.getElementById("cancel-job").disabled = true;
    }
  } catch (error) { notice(error.message, "error"); }
  if (document.querySelector(".job-logs").open) {
    try { await refreshLogs(); }
    catch (error) { notice(error.message, "error"); }
  }
}

function showIdentification(result) {
  const container = document.getElementById("identification-results");
  container.replaceChildren();
  if (!result) return;
  const heading = document.createElement("p");
  heading.textContent = result.role ? `Suggested role: ${friendly(result.role)}` : "No unique role suggestion (vote tie or unknown).";
  container.append(heading);
  const votes = document.createElement("p");
  votes.textContent = Object.entries(result.votes || {}).map(([role, count]) => `${friendly(role)}: ${count}`).join(" · ");
  container.append(votes);
  if (result.role) {
    const apply = document.createElement("button");
    apply.textContent = "Apply suggested role to current segment";
    apply.addEventListener("click", async () => {
      try {
        state.app = await requestJson(`/api/tracks/${result.track_id}/identify-role`, {
          method: "POST", body: jsonBody({ role: result.role, frame: state.app.frame }),
        });
        syncControls();
        notice("Suggested role applied.");
      } catch (error) { notice(error.message, "error"); }
    });
    container.append(apply);
  }
}

async function refreshHeatmap() {
  const role = document.getElementById("heatmap-role").value;
  const image = document.getElementById("heatmap-image");
  image.src = `/api/heatmaps/${role}.png?ts=${Date.now()}`;
}

function buildHeatmapRoleOptions() {
  const select = document.getElementById("heatmap-role");
  select.replaceChildren();
  for (const role of roles) select.add(new Option(friendly(role), role));
  select.value = "home_player";
}

function displayPointerPoint(canvas, event) {
  const point = canvasPoint(canvas, event);
  const context = canvas.getContext("2d");
  context.save();
  context.fillStyle = "#ffe34a";
  context.beginPath();
  context.arc(point.x, point.y, 5, 0, Math.PI * 2);
  context.fill();
  context.restore();
}

function isVideoPanGesture(event) {
  return event.button === 1 || (event.button === 0 && (event.shiftKey || event.altKey || state.spacePressed || state.panMode));
}

videoCanvas.addEventListener("pointerdown", (event) => {
  if (!isVideoPanGesture(event)) return;
  const { panX, panY } = state.videoViewport;
  state.videoPanDrag = { pointerId: event.pointerId, button: event.button, clientX: event.clientX, clientY: event.clientY, panX, panY };
  videoCanvas.setPointerCapture(event.pointerId);
  videoCanvas.classList.remove("pan-ready");
  videoCanvas.classList.add("panning");
  event.preventDefault();
});
videoCanvas.addEventListener("pointermove", (event) => {
  const drag = state.videoPanDrag;
  if (!drag || drag.pointerId !== event.pointerId) return;
  const rect = videoCanvas.getBoundingClientRect();
  state.videoViewport.panX = drag.panX + (event.clientX - drag.clientX) * videoCanvas.width / rect.width;
  state.videoViewport.panY = drag.panY + (event.clientY - drag.clientY) * videoCanvas.height / rect.height;
  constrainVideoPan();
  renderVideoFrame();
});
videoCanvas.addEventListener("pointerup", (event) => {
  const drag = state.videoPanDrag;
  if (!drag || drag.pointerId !== event.pointerId) return;
  state.videoPanDrag = null;
  videoCanvas.classList.remove("panning");
  state.suppressClick = drag.button === 0;
  syncVideoViewControls();
  renderVideoFrame();
});
videoCanvas.addEventListener("pointercancel", () => {
  state.videoPanDrag = null;
  videoCanvas.classList.remove("panning");
  syncVideoViewControls();
});
videoCanvas.addEventListener("wheel", (event) => {
  event.preventDefault();
  zoomVideoAt(canvasPoint(videoCanvas, event), Math.exp(-event.deltaY * 0.001));
}, { passive: false });
for (const [id, factor] of [["video-zoom-in", 1.25], ["video-zoom-out", 0.8]]) {
  document.getElementById(id).addEventListener("click", () => {
    zoomVideoAt({ x: videoCanvas.width / 2, y: videoCanvas.height / 2 }, factor);
  });
}
document.getElementById("video-view-reset").addEventListener("click", resetVideoView);
for (const [id, deltaX, deltaY] of [
  ["video-pan-left", -40, 0],
  ["video-pan-up", 0, -40],
  ["video-pan-down", 0, 40],
  ["video-pan-right", 40, 0],
]) {
  document.getElementById(id).addEventListener("click", () => panVideoBy(deltaX, deltaY));
}
document.getElementById("video-pan-mode").addEventListener("click", () => {
  state.panMode = !state.panMode;
  syncVideoViewControls();
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && state.pendingImage) {
    event.preventDefault();
    state.pendingImage = null;
    syncControls();
    renderVideoFrame();
    return;
  }
  const isFormControl = event.target instanceof Element && event.target.closest("input, select, textarea, button");
  if (event.code !== "Space" || isFormControl) return;
  state.spacePressed = true;
});
document.addEventListener("keyup", (event) => {
  if (event.code === "Space") state.spacePressed = false;
});
window.addEventListener("blur", () => { state.spacePressed = false; });

videoCanvas.addEventListener("click", async (event) => {
  if (state.suppressClick) { state.suppressClick = false; return; }
  if (state.drag) return;
  const point = imagePointAt(event);
  if (!point) return;
  state.pendingImage = point;
  document.getElementById("homography-status").textContent = "Image point selected; click its pitch location.";
  renderVideoFrame();
});

pitchCanvas.addEventListener("click", async (event) => {
  if (state.suppressClick) { state.suppressClick = false; return; }
  if (state.drag) return;
  if (!state.pendingImage) {
    notice("Select a matching image point first.", "error");
    return;
  }
  const location = canvasPoint(pitchCanvas, event);
  const point = pitchPointAtCursor(location.x, location.y);
  if (!point) {
    notice("Choose a point inside the pitch.", "error");
    return;
  }
  try {
    state.app = await requestJson("/api/calibration/points", {
      method: "POST",
      body: jsonBody({ image: state.pendingImage, world: point }),
    });
    state.pendingImage = null;
    syncControls();
    renderVideoFrame();
  } catch (error) { notice(error.message, "error"); }
});

function installCalibrationDrag(canvas, coordinate) {
  canvas.addEventListener("pointerdown", (event) => {
    if (event.button !== 0) return;
    if (canvas === videoCanvas && isVideoPanGesture(event)) return;
    const candidate = nearestCalibration(canvas, event, coordinate);
    if (!candidate) return;
    state.drag = { canvas, coordinate, index: candidate.index };
    canvas.setPointerCapture(event.pointerId);
    event.preventDefault();
  });
  canvas.addEventListener("pointerup", async (event) => {
    if (!state.drag || state.drag.canvas !== canvas) return;
    const drag = state.drag;
    state.drag = null;
    state.suppressClick = true;
    try {
      const location = canvasPoint(canvas, event);
      const point = coordinate === "image" ? imagePointAt(event) : pitchToWorld(location.x, location.y);
      if (!point) return;
      state.app = await requestJson(`/api/calibration/points/${drag.index}`, {
        method: "PATCH", body: jsonBody({ coordinate, point }),
      });
      syncControls();
      renderVideoFrame();
    } catch (error) { notice(error.message, "error"); }
  });
  canvas.addEventListener("contextmenu", async (event) => {
    const candidate = nearestCalibration(canvas, event, coordinate);
    if (!candidate) return;
    event.preventDefault();
    try {
      state.app = await requestJson(`/api/calibration/points/${candidate.index}`, { method: "DELETE" });
      state.pendingImage = null;
      syncControls();
      renderVideoFrame();
    } catch (error) { notice(error.message, "error"); }
  });
}
installCalibrationDrag(videoCanvas, "image");
installCalibrationDrag(pitchCanvas, "world");

document.getElementById("load-clip").addEventListener("click", () => loadClip().catch((error) => notice(error.message, "error")));
document.getElementById("refresh-state").addEventListener("click", () => refreshState().catch((error) => notice(error.message, "error")));
document.getElementById("logout").addEventListener("click", async () => {
  try { await requestJson("/logout", { method: "POST", body: "" }); window.location.assign("/login"); }
  catch (error) { notice(error.message, "error"); }
});
document.getElementById("frame-input").addEventListener("change", (event) => setFrame(event.target.value).catch((error) => notice(error.message, "error")));
document.getElementById("frame-slider").addEventListener("input", (event) => {
  window.clearTimeout(state.frameTimer);
  state.frameTimer = window.setTimeout(() => setFrame(event.target.value).catch((error) => notice(error.message, "error")), 120);
});
document.getElementById("previous-frame").addEventListener("click", () => setFrame((state.app?.frame || 0) - 1));
document.getElementById("next-frame").addEventListener("click", () => setFrame((state.app?.frame || 0) + 1));
document.getElementById("segment-minimap").addEventListener("click", (event) => {
  const totalFrames = state.app?.video_info?.frames || 0;
  if (totalFrames <= 0) return;
  const point = canvasPoint(event.currentTarget, event);
  const frame = Math.round(point.x / event.currentTarget.width * (totalFrames - 1));
  setFrame(frame).catch((error) => notice(error.message, "error"));
});
document.getElementById("previous-segment").addEventListener("click", () => navigateSegment(-1));
document.getElementById("next-segment").addEventListener("click", () => navigateSegment(1));
document.getElementById("compute-homography").addEventListener("click", async () => {
  try {
    state.app = await requestJson("/api/calibration/compute", {
      method: "POST", body: jsonBody({ fit_all: document.getElementById("fit-all").checked }),
    });
    syncControls(); renderVideoFrame(); renderRadar();
  } catch (error) { notice(error.message, "error"); }
});
document.getElementById("fit-all").addEventListener("change", () => {
  document.getElementById("compute-homography").click();
});
document.getElementById("save-homography").addEventListener("click", async () => {
  try {
    const result = await requestJson("/api/calibration/save", { method: "POST", body: "{}" });
    notice(`Saved homography ${result.homography_id}.`);
  } catch (error) { notice(error.message, "error"); }
});
document.getElementById("export-homography").addEventListener("click", () => window.open("/api/calibration/export", "_blank", "noopener"));
document.getElementById("import-homography").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  if (!file) return;
  try {
    const imported = JSON.parse(await file.text());
    const result = await requestJson("/api/calibration/import", { method: "POST", body: jsonBody({ homography: imported }) });
    state.app = result.state; syncControls(); renderVideoFrame();
    notice(`Imported and saved homography ${result.homography_id}.`);
  } catch (error) { notice(error.message, "error"); }
  event.target.value = "";
});
document.getElementById("detect-range").addEventListener("click", () => startJob("/api/jobs/detection", {
  start: Number(document.getElementById("range-start").value), end: Number(document.getElementById("range-end").value),
}).catch((error) => notice(error.message, "error")));
document.getElementById("detect-frame").addEventListener("click", () => startJob("/api/jobs/detection", {
  start: state.app?.frame, end: state.app?.frame,
}).catch((error) => notice(error.message, "error")));
document.getElementById("track-range").addEventListener("click", () => startJob("/api/jobs/tracking", {
  start: Number(document.getElementById("range-start").value), end: Number(document.getElementById("range-end").value),
}).catch((error) => notice(error.message, "error")));
document.getElementById("collect-crops").addEventListener("click", () => startJob("/api/jobs/crops", {
  max_crops: Number(document.getElementById("crop-count").value),
}).catch((error) => notice(error.message, "error")));
document.getElementById("run-heatmap").addEventListener("click", () => startJob("/api/jobs/heatmap").catch((error) => notice(error.message, "error")));
async function playHomography() {
  if (state.playing || !state.app?.video_info) return;
  const start = Number(document.getElementById("range-start").value);
  const end = Number(document.getElementById("range-end").value);
  if (start > end) {
    notice("Start frame must not exceed finish frame.", "error");
    return;
  }

  state.playing = true;
  const controller = new AbortController();
  state.playbackController = controller;
  const playButton = document.getElementById("play-homography");
  const stopButton = document.getElementById("stop-homography-playback");
  playButton.disabled = true;
  playButton.textContent = "Playing...";
  stopButton.disabled = false;
  const fps = Number(state.app.video_info.fps) > 0 ? Number(state.app.video_info.fps) : 20;
  const frameDuration = 1000 / fps;
  let nextFrameAt = performance.now();

  try {
    for (let frame = start; frame <= end && state.playing; frame += 1) {
      await setFrame(frame, { signal: controller.signal });
      nextFrameAt += frameDuration;
      const delay = Math.max(0, nextFrameAt - performance.now());
      if (delay > 0) await new Promise((resolve) => window.setTimeout(resolve, delay));
    }
  } catch (error) {
    if (error.name !== "AbortError") notice(error.message, "error");
  } finally {
    state.playing = false;
    state.playbackController = null;
    playButton.disabled = false;
    playButton.textContent = "Play homography";
    stopButton.disabled = true;
    renderTracks();
    syncParticipantSelection();
    renderRadar();
    renderSegmentMinimap();
  }
}

document.getElementById("play-homography").addEventListener("click", () => playHomography());
document.getElementById("stop-homography-playback").addEventListener("click", () => {
  state.playing = false;
  state.playbackController?.abort();
});
async function exportHomography(format) {
  await startJob("/api/jobs/export", {
    format, start: Number(document.getElementById("range-start").value),
    end: Number(document.getElementById("range-end").value),
    include_heatmap: document.getElementById("export-heatmap").checked,
    full_clip_range: document.getElementById("export-full-clip").checked,
  });
}
document.getElementById("export-mp4").addEventListener("click", () => exportHomography("mp4").catch((error) => notice(error.message, "error")));
document.getElementById("export-gif").addEventListener("click", () => exportHomography("gif").catch((error) => notice(error.message, "error")));
document.getElementById("delete-tracks").addEventListener("click", async () => {
  if (!window.confirm("Delete track history, segments, parquet chunks and cached crops for the loaded clip?")) return;
  try { await requestJson("/api/tracks", { method: "DELETE" }); await refreshState(); notice("Tracks deleted."); }
  catch (error) { notice(error.message, "error"); }
});
document.getElementById("track-select").addEventListener("change", (event) => {
  if (event.target.value) {
    selectTrack(event.target.value);
    return;
  }
  state.selectedTrack = null;
  renderTracks();
  syncParticipantSelection();
  renderPitch();
  renderRadar();
  renderSegmentMinimap();
  renderVideoFrame();
});
document.getElementById("assign-person").addEventListener("click", async () => {
  if (state.selectedTrack === null) return notice("Select a track first.", "error");
  try {
    state.app = await requestJson(`/api/tracks/${state.selectedTrack}/person`, {
      method: "POST",
      body: jsonBody({ frame: state.app.frame, person_id: document.getElementById("person-select").value ? Number(document.getElementById("person-select").value) : null }),
    });
    syncControls(); renderVideoFrame(); renderRadar();
  } catch (error) { notice(error.message, "error"); }
});
document.getElementById("split-segment").addEventListener("click", async () => {
  if (state.selectedTrack === null) return notice("Select a track first.", "error");
  try {
    state.app = await requestJson(`/api/tracks/${state.selectedTrack}/split`, {
      method: "POST", body: jsonBody({ frame: state.app.frame }),
    });
    syncControls(); renderVideoFrame(); renderRadar();
  } catch (error) { notice(error.message, "error"); }
});
document.getElementById("identify-clip").addEventListener("click", () => startJob("/api/jobs/identification", {
  track_id: state.selectedTrack, frame: state.app?.frame, model: "CLIP",
}).catch((error) => notice(error.message, "error")));
document.getElementById("identify-vlm").addEventListener("click", () => startJob("/api/jobs/identification", {
  track_id: state.selectedTrack, frame: state.app?.frame, model: "VLM",
  prompt: document.getElementById("identification-prompt").value,
}).catch((error) => notice(error.message, "error")));
document.getElementById("save-options").addEventListener("click", () => saveOptions().catch((error) => notice(error.message, "error")));
document.getElementById("show-hough").addEventListener("change", () => saveOptions().catch((error) => notice(error.message, "error")));
for (const rangeId of ["range-start", "range-end"]) {
  document.getElementById(rangeId).addEventListener("change", () => {
    if (state.selectedTrack !== null) drawPlot().catch((error) => notice(error.message, "error"));
  });
}
for (const optionId of [
  "show-hough",
  "show-projected",
  "pre-blur",
  "remove-sky",
  "edge-enhance",
  "close-edges",
  "edge-type",
  "line-type",
  "detector-profile",
  "smoother",
  "crop-count",
  "identification-model",
]) {
  document.getElementById(optionId).addEventListener("change", () => {
    saveOptions().catch((error) => notice(error.message, "error"));
  });
}
document.getElementById("save-prompt").addEventListener("click", async () => {
  try {
    await requestJson("/api/identification-prompt", { method: "POST", body: jsonBody({ prompt: document.getElementById("identification-prompt").value }) });
    notice("Identification prompt saved.");
  } catch (error) { notice(error.message, "error"); }
});
document.getElementById("add-generic").addEventListener("click", async () => {
  try {
    const result = await requestJson("/api/participants/generic", { method: "POST", body: "{}" });
    state.app = result.state; syncControls(); notice(`${result.added} generic participants assigned.`);
  } catch (error) { notice(error.message, "error"); }
});
document.getElementById("heatmap-role").addEventListener("change", refreshHeatmap);
document.getElementById("video-form").addEventListener("submit", (event) => submitForm(event, "/api/maintenance/videos"));
document.getElementById("match-form").addEventListener("submit", (event) => submitForm(event, "/api/maintenance/matches"));
document.getElementById("camera-form").addEventListener("submit", (event) => submitForm(event, "/api/maintenance/cameras"));
document.getElementById("clip-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = event.currentTarget;
  const videoIds = Array.from(form.elements.namedItem("video_ids").selectedOptions, (option) => Number(option.value));
  const matchId = Number(form.elements.namedItem("match_id").value);
  const cameraId = Number(form.elements.namedItem("camera_id").value);
  if (!videoIds.length || !matchId || !cameraId) {
    notice("Select one or more videos, a match, and a camera.", "error");
    return;
  }
  try {
    const result = await requestJson("/api/maintenance/clips", {
      method: "POST",
      body: jsonBody({ video_ids: videoIds, match_id: matchId, camera_id: cameraId }),
    });
    await refreshClips();
    await loadMaintenance();
    notice(`Added ${result.clips.length} clip(s); skipped ${result.skipped} already registered.`);
  } catch (error) { notice(error.message, "error"); }
});
document.getElementById("squadi-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = new FormData(event.currentTarget);
  try {
    const result = await requestJson("/api/maintenance/import-squadi", { method: "POST", body: form });
    await loadMaintenance();
    notice(`Imported ${result.matches_created} match(es), ${result.persons_created} person(s).`);
  } catch (error) { notice(error.message, "error"); }
});

async function submitForm(event, endpoint) {
  event.preventDefault();
  const form = event.currentTarget;
  const values = Object.fromEntries(new FormData(form).entries());
  if ("id" in values) values.id = Number(values.id || 0);
  try {
    await requestJson(endpoint, { method: "POST", body: jsonBody(values) });
    form.reset();
    await loadMaintenance();
    await refreshClips();
    notice("Saved.");
  } catch (error) { notice(error.message, "error"); }
}

function fillMaintenanceSelect(elementId, items, label, { allLabel = null, multiple = false } = {}) {
  const select = document.getElementById(elementId);
  const selected = multiple
    ? Array.from(select.selectedOptions, (option) => option.value)
    : select.value;
  select.replaceChildren();
  if (allLabel !== null) select.add(new Option(allLabel, ""));
  else if (!multiple) select.add(new Option("Select...", ""));
  for (const item of items) select.add(new Option(label(item), item.id));
  if (multiple) {
    for (const option of select.options) option.selected = selected.includes(option.value);
  } else if (items.some((item) => String(item.id) === selected)) {
    select.value = selected;
  }
}

function renderMaintenance() {
  const data = state.maintenance;
  const videoRows = document.getElementById("maintenance-video-rows");
  videoRows.replaceChildren();
  for (const video of data.videos) {
    const row = document.createElement("tr");
    for (const value of [video.id, video.file]) {
      const cell = document.createElement("td");
      cell.textContent = String(value);
      row.append(cell);
    }
    const action = document.createElement("td");
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "danger";
    remove.textContent = "Remove";
    remove.addEventListener("click", async () => {
      if (!window.confirm(`Remove registered video ${video.id}?`)) return;
      try {
        await requestJson(`/api/maintenance/videos/${video.id}`, { method: "DELETE" });
        await refreshClips();
        await loadMaintenance();
        notice("Video removed.");
      } catch (error) { notice(error.message, "error"); }
    });
    action.append(remove);
    row.append(action);
    videoRows.append(row);
  }

  const matchRows = document.getElementById("maintenance-match-rows");
  matchRows.replaceChildren();
  for (const match of data.matches) {
    const row = document.createElement("tr");
    for (const value of [match.id, match.date, `${match.home} v ${match.away}`, match.division]) {
      const cell = document.createElement("td");
      cell.textContent = String(value);
      row.append(cell);
    }
    row.addEventListener("click", () => {
      const form = document.getElementById("match-form");
      for (const [key, value] of Object.entries(match)) {
        if (form.elements.namedItem(key)) form.elements.namedItem(key).value = value ?? "";
      }
    });
    matchRows.append(row);
  }

  const cameraRows = document.getElementById("maintenance-camera-rows");
  cameraRows.replaceChildren();
  for (const camera of data.cameras) {
    const row = document.createElement("tr");
    for (const value of [camera.id, camera.name]) {
      const cell = document.createElement("td");
      cell.textContent = String(value);
      row.append(cell);
    }
    row.addEventListener("click", () => {
      const form = document.getElementById("camera-form");
      form.elements.namedItem("id").value = camera.id;
      form.elements.namedItem("name").value = camera.name;
    });
    cameraRows.append(row);
  }

  const personRows = document.getElementById("maintenance-person-rows");
  personRows.replaceChildren();
  for (const person of data.persons) {
    const row = document.createElement("tr");
    for (const value of [person.id, person.first_name, person.last_name]) {
      const cell = document.createElement("td");
      cell.textContent = String(value);
      row.append(cell);
    }
    personRows.append(row);
  }
  renderMaintenanceClips();
}

function renderMaintenanceClips() {
  const rows = document.getElementById("maintenance-clip-rows");
  rows.replaceChildren();
  if (!state.maintenance) return;
  const matchFilter = document.getElementById("clip-filter-match").value;
  const cameraFilter = document.getElementById("clip-filter-camera").value;
  const clips = state.maintenance.clips
    .filter((clip) => (!matchFilter || clip.match_id === Number(matchFilter))
      && (!cameraFilter || clip.camera_id === Number(cameraFilter)))
    .sort((left, right) => left.sequence - right.sequence || left.id - right.id);
  for (const [index, clip] of clips.entries()) {
    const row = document.createElement("tr");
    for (const value of [clip.sequence, `${clip.video} · ${clip.match} · ${clip.camera}`]) {
      const cell = document.createElement("td");
      cell.textContent = String(value);
      row.append(cell);
    }
    const action = document.createElement("td");
    const buttons = document.createElement("div");
    buttons.className = "maintenance-action";
    for (const [label, offset] of [["Up", -1], ["Down", 1]]) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "secondary";
      button.textContent = label;
      button.disabled = !matchFilter || !cameraFilter || index + offset < 0 || index + offset >= clips.length;
      button.addEventListener("click", () => moveMaintenanceClip(clips, index, offset));
      buttons.append(button);
    }
    action.append(buttons);
    row.append(action);
    rows.append(row);
  }
}

async function moveMaintenanceClip(clips, index, offset) {
  const reordered = clips.map((clip) => clip.id);
  const target = index + offset;
  [reordered[index], reordered[target]] = [reordered[target], reordered[index]];
  try {
    await requestJson("/api/maintenance/clips/order", {
      method: "PUT",
      body: jsonBody({
        match_id: Number(document.getElementById("clip-filter-match").value),
        camera_id: Number(document.getElementById("clip-filter-camera").value),
        clip_ids: reordered,
      }),
    });
    await loadMaintenance();
    await refreshClips();
    notice("Clip order saved.");
  } catch (error) { notice(error.message, "error"); }
}

for (const filterId of ["clip-filter-match", "clip-filter-camera"]) {
  document.getElementById(filterId).addEventListener("change", renderMaintenanceClips);
}
for (const [buttonId, formId] of [["match-reset", "match-form"], ["camera-reset", "camera-form"]]) {
  document.getElementById(buttonId).addEventListener("click", () => document.getElementById(formId).reset());
}
document.getElementById("maintenance-generic-people").addEventListener("click", async () => {
  try {
    const result = await requestJson("/api/maintenance/generic-people", { method: "POST", body: "{}" });
    await loadMaintenance();
    notice(`Created or verified ${result.count} generic people.`);
  } catch (error) { notice(error.message, "error"); }
});

async function loadMaintenance() {
  state.maintenance = await requestJson("/api/maintenance");
  fillMaintenanceSelect("maintenance-video-select", state.maintenance.videos, (item) => `${item.id}: ${item.file}`, { multiple: true });
  fillMaintenanceSelect("maintenance-match-select", state.maintenance.matches, (item) => `${item.id}: ${item.date} ${item.home} v ${item.away}`);
  fillMaintenanceSelect("maintenance-camera-select", state.maintenance.cameras, (item) => `${item.id}: ${item.name}`);
  fillMaintenanceSelect("clip-filter-match", state.maintenance.matches, (item) => `${item.id}: ${item.home} v ${item.away}`, { allLabel: "All matches" });
  fillMaintenanceSelect("clip-filter-camera", state.maintenance.cameras, (item) => `${item.id}: ${item.name}`, { allLabel: "All cameras" });
  renderMaintenance();
}

async function initialize() {
  buildHeatmapRoleOptions();
  await refreshClips();
  state.app = await requestJson("/api/state");
  const prompt = await requestJson("/api/identification-prompt");
  document.getElementById("identification-prompt").value = prompt.prompt;
  syncControls();
  await loadMaintenance();
  await drawCurrentFrame();
  renderPitch();
  renderRadar();
  window.setInterval(pollJob, 900);
}
pitchImage.addEventListener("load", () => { renderPitch(); renderRadar(); });
initialize().catch((error) => notice(error.message, "error"));
