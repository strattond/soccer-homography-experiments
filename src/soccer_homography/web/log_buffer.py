import collections
import logging
import threading
import time
from typing import Any

_WEB_LOG_BUFFER_SIZE = 500


class WebLogHandler( logging.Handler ):

  def __init__( self ) -> None:
    super().__init__( level=logging.INFO )
    self._lock = threading.Lock()
    self._next_id = 1
    self._records: collections.deque[ dict[ str, Any ] ] = collections.deque( maxlen=_WEB_LOG_BUFFER_SIZE )

  def emit( self, record: logging.LogRecord ) -> None:
    with self._lock:
      self._records.append( {
          "id": self._next_id,
          "timestamp": time.strftime( "%Y-%m-%d %H:%M:%S", time.localtime( record.created ) ),
          "level": record.levelname,
          "logger": record.name,
          "message": self.format( record ),
      } )
      self._next_id += 1

  def after( self, record_id: int ) -> tuple[ list[ dict[ str, Any ] ], int ]:
    with self._lock:
      return (
          [ dict( item ) for item in self._records if item[ "id" ] > record_id ],
          self._next_id - 1,
      )


web_log_handler = WebLogHandler()
