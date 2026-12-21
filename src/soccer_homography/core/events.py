"""Server-Sent Events hub for pushing job state changes to browser clients.

Publishers (such as :class:`soccer_homography.core.jobs.WebJobManager`) call
:meth:`EventHub.publish` from any thread; each connected SSE stream drains its
own queue, so publishing is non-blocking and never back-pressures producers.
Subscribers that have been idle for a while are pruned to keep the server
thread budget bounded, and live streams receive keep-alive comments so
proxies do not drop idle connections.
"""

import json
import queue
import threading
import time
from collections.abc import Iterator

# Drop subscribers that stop reading for longer than this.
_IDLE_TIMEOUT = 30.0
# Send a keep-alive comment frame at least this often on open streams.
_KEEPALIVE_SECONDS = 15.0


class _Subscriber:
  """One SSE connection with its own outbound queue."""

  def __init__( self ) -> None:
    self.lock = threading.Lock()
    self.frames: queue.Queue[ str ] = queue.Queue( maxsize=64 )
    self.last_active = time.monotonic()

  def publish( self, payload: dict ) -> None:
    event = payload.get( "event" )
    with self.lock:
      try:
        # An SSE listener registered for an event name receives it via the
        # event line; a bare data frame would only reach `onmessage`.
        lines = []
        if event:
          lines.append( f"event: {event}\n" )
        lines.append( f"data: {json.dumps( payload, separators=( ', ', ':' ) )}\n\n" )
        self.frames.put_nowait( "".join( lines ) )
      except queue.Full:
        # A subscriber that is not keeping up should be pruned by the idle timeout.
        pass

  def publish_frames( self, frames: list[ str ] | None = None ) -> None:
    if frames is None:
      return
    with self.lock:
      for frame in frames:
        try:
          self.frames.put_nowait( frame )
        except queue.Full:
          pass

  def next_frame( self, timeout: float = 0.1 ) -> str | None:
    # Block until a frame arrives or the deadline passes. The generator uses a
    # long wait when idle and only drops into short polls right after emitting a
    # frame, so an open stream parks on its own queue instead of pegging a Flask
    # worker thread (or a WSGI server) in a 1-second spin loop while other
    # requests wait.
    try:
      frame = self.frames.get( block=True, timeout=timeout )
    except queue.Empty:
      return None
    with self.lock:
      self.last_active = time.monotonic()
    return frame


class EventHub:

  def __init__( self ) -> None:
    self._lock = threading.Lock()
    self._subscribers: list[ _Subscriber ] = []

  def publish( self, payload: dict ) -> None:
    now = time.monotonic()
    with self._lock:
      # Drop subscribers that stopped reading — including ones whose client
      # connected but never opened the stream — so the list stays bounded.
      self._subscribers = [ s for s in self._subscribers if self._is_active( s, now ) ]
      subscribers = list( self._subscribers )
    for subscriber in subscribers:
      subscriber.publish( payload )

  def _is_active( self, subscriber: _Subscriber, now: float | None = None ) -> bool:
    return ( now if now is not None else time.monotonic() ) - subscriber.last_active < _IDLE_TIMEOUT

  def subscribe( self, initial_frames: list[ str ] | None = None ) -> Iterator[ str ]:
    # Register eagerly (when the route calls this) rather than inside the
    # generator: Flask only consumes generators when streaming starts, and an
    # event published in that gap would otherwise be dropped. The idle prune
    # in publish() cleans up registrations for clients that never read.
    subscriber = _Subscriber()
    with self._lock:
      self._subscribers.append( subscriber )
    try:
      yield ": connected\n\n"
      for frame in initial_frames or []:
        # Frames replayed at connect time bypass the idle timeout, so update
        # liveness too.
        subscriber.last_active = time.monotonic()
        yield frame
      last_keepalive = time.monotonic()
      just_emitted = False
      while True:
        # Block directly on the subscriber queue instead of spinning through it
        # (a spin loop would peg a worker thread with no work and starve every
        # other request). While idle, wait at most until just before an idle
        # prune could return the generator; right after emitting a frame, poll
        # briefly so cancellations and follow-up events racing in behind an
        # emit are caught quickly.
        wait = 1.0 if not just_emitted else 0.25
        if not just_emitted:
          prune_deadline = last_keepalive + _IDLE_TIMEOUT
          remaining = prune_deadline - time.monotonic()
          wait = min( wait, max( remaining - 1.0, 0.1 ) )
        frame = subscriber.next_frame( timeout=wait )

        now = time.monotonic()
        # Only truly idle registrations (never yielding keep-alive) may be
        # pruned; a live generator's own liveness refresh keeps them here.
        if now - subscriber.last_active >= _IDLE_TIMEOUT and now > last_keepalive + _KEEPALIVE_SECONDS:
          return

        if frame is None:
          if now - last_keepalive >= _KEEPALIVE_SECONDS:
            subscriber.last_active = now
            yield ": keep-alive\n\n"
            last_keepalive = now
          continue

        just_emitted = True
        yield frame
    finally:
      with self._lock:
        try:
          self._subscribers.remove( subscriber )
        except ValueError:
          pass


event_hub = EventHub()
