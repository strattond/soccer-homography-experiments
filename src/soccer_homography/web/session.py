"""Signed session-cookie helpers (stdlib only, mirrors the Flask session design).

The cookie value is ``{hmac_hex}.{payload_hex}`` where the payload is a JSON
object encoded as hex. Keeping our own encoder avoids pulling itsdangerous back
in after Flask is removed and keeps session semantics identical to the old app:
``authenticated`` plus the per-login ``csrf_token``.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json


def _signature(secret_key: str, data: bytes) -> bytes:
  return hmac.new( secret_key.encode( "utf-8" ), data, hashlib.sha256 ).digest()


def encode_session(payload: dict, secret_key: str) -> str:
  raw = json.dumps( payload, separators=( ",", ":" ) ).encode( "utf-8" )
  token = base64.urlsafe_b64encode( raw ).decode( "ascii" ).rstrip( "=" )
  signature = base64.urlsafe_b64encode( _signature( secret_key, raw ) ).decode( "ascii" ).rstrip( "=" )
  return f"{signature}.{token}"


def decode_session(raw_cookie: str | None, secret_key: str) -> dict | None:
  if not raw_cookie or "." not in raw_cookie:
    return None
  signature, _, token = raw_cookie.partition( "." )
  try:
    padded = token + "=" * ( -len( token ) % 4 )
    expected = base64.urlsafe_b64encode( _signature( secret_key, base64.urlsafe_b64decode( padded ) ) ).decode( "ascii" ).rstrip( "=" )
    if not hmac.compare_digest( signature, expected ):
      return None
    return json.loads( base64.urlsafe_b64decode( padded ) )
  except Exception:
    return None