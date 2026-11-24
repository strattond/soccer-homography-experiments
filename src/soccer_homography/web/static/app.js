const csrfToken = document.querySelector('meta[name="csrf-token"]').content;
const roles = ["home_player", "home_goalkeeper", "away_player", "away_goalkeeper", "referee", "unknown"];
const state = { app: null, clips: [], maintenance: null, selectedTrack: null, pendingImage: null, drag: null, jobId: null, drawnJob: null };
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

function renderTracks() {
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
  renderCropGallery();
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
        await drawCurrentFrame();
      } catch (error) { notice(error.message, "error"); }
    });
    edit.append(roleSelect);
    row.append(person, role, edit);
    tbody.append(row);
  }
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
  const video = state.app?.video_info;
  if (!video) return null;
  const scale = Math.min(videoCanvas.width / video.width, videoCanvas.height / video.height);
  return { scale, x: (videoCanvas.width - video.width * scale) / 2, y: (videoCanvas.height - video.height * scale) / 2 };
}

async function drawCurrentFrame() {
  videoContext.clearRect(0, 0, videoCanvas.width, videoCanvas.height);
  if (!state.app?.video_info) return;
  const requestedFrame = state.app.frame;
  const requestId = (state.frameRequestId || 0) + 1;
  state.frameRequestId = requestId;
  const image = new Image();
  image.src = `/api/frame/${requestedFrame}.jpg?ts=${Date.now()}`;
  await new Promise((resolve, reject) => {
    image.onload = resolve;
    image.onerror = () => reject(new Error("Could not load the current video frame."));
  });
  if (requestId !== state.frameRequestId) return;
  state.app = await requestJson(`/api/state?frame=${requestedFrame}`);
  if (requestId !== state.frameRequestId) return;
  const transform = fitTransform();
  videoContext.drawImage(image, transform.x, transform.y, state.app.video_info.width * transform.scale, state.app.video_info.height * transform.scale);
  if (state.app.options.image.showHough) {
    const detected = await requestJson(`/api/options/hough/${requestedFrame}`);
    videoContext.strokeStyle = "#00eaff";
    videoContext.lineWidth = 2;
    for (const [x1, y1, x2, y2] of detected.lines) {
      videoContext.beginPath();
      videoContext.moveTo(transform.x + x1 * transform.scale, transform.y + y1 * transform.scale);
      videoContext.lineTo(transform.x + x2 * transform.scale, transform.y + y2 * transform.scale);
      videoContext.stroke();
    }
  }
  drawProjectedField();
  drawVideoBoxes();
  drawImageCalibration();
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
  drawPitchKeypoints(pitchContext);
  const worldPoints = state.app?.homography.world_points || [];
  worldPoints.forEach((item, index) => drawPoint(pitchContext, worldToPitch(item.coords), index + 1, "#52e28a"));
  if (state.pendingImage) {
    pitchContext.fillStyle = "#ffe34a";
    pitchContext.beginPath();
    pitchContext.arc(pitchCanvas.width - 14, 14, 7, 0, Math.PI * 2);
    pitchContext.fill();
  }
  for (const track of state.app?.tracks || []) {
    if (!track.filtered_position) continue;
    const point = worldToPitch(track.filtered_position);
    drawPoint(pitchContext, point, track.id, roleColor(track.role), track.id === state.selectedTrack);
  }
}

function drawPitchKeypoints(context) {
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
  drawPitchKeypoints(radarContext);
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

async function setFrame(frame) {
  if (!state.app?.video_info) return;
  const max = state.app.video_info.frames - 1;
  const value = Math.max(0, Math.min(max, Number(frame) || 0));
  state.app.frame = value;
  document.getElementById("frame-input").value = String(value);
  document.getElementById("frame-slider").value = String(value);
  await drawCurrentFrame();
  renderTracks();
  renderPitch();
  renderRadar();
  renderSegmentMinimap();
}

async function selectTrack(trackId) {
  state.selectedTrack = Number(trackId);
  document.getElementById("track-select").value = String(trackId);
  renderTracks();
  renderPitch();
  renderRadar();
  renderSegmentMinimap();
  await drawCurrentFrame();
  try { await drawPlot(); await loadCrops(); }
  catch (error) { notice(error.message, "error"); }
}

async function drawPlot() {
  const context = document.getElementById("plot-canvas").getContext("2d");
  const canvas = context.canvas;
  context.clearRect(0, 0, canvas.width, canvas.height);
  if (state.selectedTrack === null) return;
  const plot = await requestJson(`/api/plots/${state.selectedTrack}`);
  const values = plot.frames.filter((item) => item.filtered_position);
  if (!values.length) return;
  const xs = values.map((item) => item.filtered_position.x);
  const ys = values.map((item) => item.filtered_position.y);
  const minX = Math.min(...xs), maxX = Math.max(...xs);
  const minY = Math.min(...ys), maxY = Math.max(...ys);
  const frameMin = Math.min(...values.map((item) => item.frame));
  const frameMax = Math.max(...values.map((item) => item.frame));
  const points = (key) => values.filter((item) => item[key]).map((item) => ({
    x: 30 + (item.frame - frameMin) / Math.max(1, frameMax - frameMin) * (canvas.width - 50),
    y: canvas.height - 18 - (item[key].x - minX) / Math.max(.001, maxX - minX) * (canvas.height - 36),
  }));
  for (const [key, color] of [["raw_position", "#f29335"], ["filtered_position", "#2c7be5"]]) {
    const line = points(key);
    context.strokeStyle = color;
    context.lineWidth = key === "filtered_position" ? 2 : 1;
    context.beginPath();
    line.forEach((point, index) => index ? context.lineTo(point.x, point.y) : context.moveTo(point.x, point.y));
    context.stroke();
  }
  context.fillStyle = "#3e4b55";
  context.font = "12px Segoe UI";
  context.fillText("Position X over frame · raw orange · smoothed blue", 8, 15);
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
  await drawCurrentFrame();
  renderPitch();
  renderRadar();
  renderSegmentMinimap();
  notice("Options updated.");
}

async function startJob(path, body = {}) {
  const result = await requestJson(path, { method: "POST", body: jsonBody(body) });
  state.jobId = result.id;
  document.getElementById("job-status").textContent = `${friendly(result.kind)} running`;
  notice(`${friendly(result.kind)} started.`);
}

async function pollJob() {
  try {
    const { job } = await requestJson("/api/jobs");
    if (job) {
      document.getElementById("job-status").textContent = `${friendly(job.kind)} · ${job.status}${job.error ? `: ${job.error}` : ""}`;
      const progress = document.getElementById("job-progress");
      progress.max = Math.max(1, job.total || 1);
      progress.value = job.completed || 0;
      if (job.status !== "running" && state.drawnJob !== job.id) {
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
        } else {
          notice(job.error || `${friendly(job.kind)} failed.`, "error");
        }
      }
    }
  } catch (error) { notice(error.message, "error"); }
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

videoCanvas.addEventListener("click", async (event) => {
  if (state.suppressClick) { state.suppressClick = false; return; }
  if (state.drag) return;
  const point = imagePointAt(event);
  if (!point) return;
  state.pendingImage = point;
  document.getElementById("homography-status").textContent = "Image point selected; click its pitch location.";
  await drawCurrentFrame();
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
    await drawCurrentFrame();
    renderPitch();
  } catch (error) { notice(error.message, "error"); }
});

function installCalibrationDrag(canvas, coordinate) {
  canvas.addEventListener("pointerdown", (event) => {
    if (event.button !== 0) return;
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
      await drawCurrentFrame();
      renderPitch();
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
      await drawCurrentFrame();
      renderPitch();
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
    syncControls(); await drawCurrentFrame(); renderPitch(); renderRadar();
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
    state.app = result.state; syncControls(); await drawCurrentFrame(); renderPitch();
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
document.getElementById("play-homography").addEventListener("click", async () => {
  if (state.playing) return;
  state.playing = true;
  const start = Number(document.getElementById("range-start").value);
  const end = Number(document.getElementById("range-end").value);
  try {
    for (let frame = start; frame <= end && state.playing; frame += 1) {
      await setFrame(frame);
      await new Promise((resolve) => window.setTimeout(resolve, 50));
    }
  } catch (error) { notice(error.message, "error"); }
  finally { state.playing = false; }
});
async function exportHomography(format) {
  await startJob("/api/jobs/export", {
    format, start: Number(document.getElementById("range-start").value),
    end: Number(document.getElementById("range-end").value),
    include_heatmap: true, full_clip_range: false,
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
  renderPitch();
  renderRadar();
  renderSegmentMinimap();
});
document.getElementById("assign-person").addEventListener("click", async () => {
  if (state.selectedTrack === null) return notice("Select a track first.", "error");
  try {
    state.app = await requestJson(`/api/tracks/${state.selectedTrack}/person`, {
      method: "POST",
      body: jsonBody({ frame: state.app.frame, person_id: document.getElementById("person-select").value ? Number(document.getElementById("person-select").value) : null }),
    });
    syncControls(); renderPitch(); renderRadar();
  } catch (error) { notice(error.message, "error"); }
});
document.getElementById("split-segment").addEventListener("click", async () => {
  if (state.selectedTrack === null) return notice("Select a track first.", "error");
  try {
    state.app = await requestJson(`/api/tracks/${state.selectedTrack}/split`, {
      method: "POST", body: jsonBody({ frame: state.app.frame }),
    });
    syncControls(); renderPitch(); renderRadar();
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
  const form = Object.fromEntries(new FormData(event.currentTarget).entries());
  try {
    await requestJson("/api/maintenance/clips", { method: "POST", body: jsonBody({
      video_id: Number(form.video_id), match_id: Number(form.match_id), camera_id: Number(form.camera_id),
    }) });
    await refreshClips(); await loadMaintenance(); notice("Clip registered.");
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
  const values = Object.fromEntries(new FormData(event.currentTarget).entries());
  try {
    await requestJson(endpoint, { method: "POST", body: jsonBody(values) });
    event.currentTarget.reset();
    await loadMaintenance();
    await refreshClips();
    notice("Saved.");
  } catch (error) { notice(error.message, "error"); }
}

async function loadMaintenance() {
  state.maintenance = await requestJson("/api/maintenance");
  const mapping = [
    ["maintenance-video-select", state.maintenance.videos, (item) => `${item.id}: ${item.file}`],
    ["maintenance-match-select", state.maintenance.matches, (item) => `${item.id}: ${item.home} v ${item.away}`],
    ["maintenance-camera-select", state.maintenance.cameras, (item) => `${item.id}: ${item.name}`],
  ];
  for (const [elementId, items, label] of mapping) {
    const select = document.getElementById(elementId);
    select.replaceChildren();
    for (const item of items) select.add(new Option(label(item), item.id));
  }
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
