"""WebSocket endpoint for job progress, notifications and state changes.

Thin adapter over the framework-free EventHub: each event published by the job
manager is forwarded to connected socket clients as a JSON object ({"event": "job", ...}).
The legacy SSE stream (/api/jobs/events) stays available for compatibility during migration.
"""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Iterator

from fastapi import APIRouter, WebSocket, WebSocketDisconnect, status

from soccer_homography.web.session import decode_session

router = APIRouter()

_STOP = object()


def _parse_event_frame(frame: str) -> dict | None:
  """Convert one SSE wire frame into a JSON-serializable payload dict.

  Frames look like ``event: job\ndata: {"event": "job", ...}\n\n`` or comment
  frames such as ``: keep-alive\n\n``. Returns None for empty/comment frames.
  """
  event_name = None
  data_lines: list[str] = []
  raw_json_lines: list[str] = []
  has_payload_line = False

  for line in frame.splitlines():
    stripped = line.strip()
    if not stripped:
      continue
    if stripped.startswith(":"):
      # SSE comment (keep-alive / connect marker); carries no payload.
      continue
    if stripped.startswith("event:"):
      event_name = stripped[len("event:"):].strip() or None
      has_payload_line = True
      continue
    if stripped.startswith("data:"):
      data_lines.append(stripped[len("data:"):].strip())
      has_payload_line = True
      continue
    # Non-comment, non-event line: treated as bare JSON (e.g. the raw job-snapshot
    # frames replayed at connect time) rather than being discarded like comments.
    raw_json_lines.append(stripped)
    has_payload_line = True

  if not has_payload_line and raw_json_lines == [] and data_lines == []:
    return None

  payload: dict | None = None
  candidates = [data_lines] if data_lines else [raw_json_lines]
  for lines in candidates:
    try:
      parsed = json.loads("\n".join(lines))
    except json.JSONDecodeError:
      continue
    payload = parsed if isinstance(parsed, dict) else {"event": event_name or "message", "data": parsed}
    break

  if payload is None:
    return {
      "event": event_name or "message",
      "data": "\n".join(data_lines or raw_json_lines),
    }

  # Prefer the explicit event line over any embedded key.
  if event_name is not None:
    payload["event"] = event_name
  return payload


def _iter_job_events(app, stop: threading.Event) -> Iterator[dict]:
  """Yield JSON payloads from the shared hub, replaying the current job snapshot.

  ``stop`` lets the pump unwind promptly once its client is gone; the hub's
  idle prune (EventHub publish/subscribe) also retires abandoned subscribers.
  """
  events = app.state.events
  jobs = app.state.jobs
  initial_frames: list[str] = []
  snapshot = jobs.status()
  if snapshot is not None:
    wire = dict(snapshot)
    wire.pop("result", None)
    initial_frames.append(json.dumps({"event": "job", "job": wire}, separators=(",", ":")))
  for frame in events.subscribe(initial_frames=initial_frames):
    if stop.is_set():
      break
    payload = _parse_event_frame(frame)
    if payload is not None:
      yield payload


@router.websocket("/ws/jobs")
async def ws_jobs(websocket: WebSocket):
  app = websocket.scope["app"]
  session = decode_session(websocket.cookies.get("sh_session"), app.state.secret_key) or {}
  if not session.get("authenticated"):
    await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
    return

  await websocket.accept()
  loop = asyncio.get_running_loop()
  stop = threading.Event()
  queue: asyncio.Queue[object] = asyncio.Queue(maxsize=64)

  def _offer(item: object) -> None:
    try:
      queue.put_nowait(item)
    except asyncio.QueueFull:
      # A slow client is bounded by the hub's idle prune; never block the pump.
      pass

  def _pump() -> None:
    try:
      for payload in _iter_job_events(app, stop):
        loop.call_soon_threadsafe(_offer, payload)
    finally:
      # Always deliver the sentinel so the handler loop can exit even on errors.
      loop.call_soon_threadsafe(_offer, _STOP)

  threading.Thread(target=_pump, daemon=True, name="ws-jobs-pump").start()

  async def _watch_disconnect():
    """Exit as soon as the peer disconnects or the server closes this socket.

    Uvicorn queues a ``websocket.disconnect`` event during graceful shutdown; without
    someone draining it, the send loop below stays blocked on the internal queue until
    the task-cancel grace period expires (and cancels mid-flight).
    """
    try:
      while True:
        await websocket.receive_text()
    except Exception:  # includes WebSocketDisconnect and post-close transport errors
      pass
    finally:
      loop.call_soon_threadsafe(_offer, _STOP)

  watcher = asyncio.create_task(_watch_disconnect())
  try:
    while True:
      item = await queue.get()
      if item is _STOP:
        return
      await websocket.send_json(item)
  except (WebSocketDisconnect, RuntimeError):
    pass
  finally:
    stop.set()
    watcher.cancel()