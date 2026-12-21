"""Request-payload validation helpers for the FastAPI routers.

Mirrors the dict-level checks in `web/request_utils.py` (Flask) so ported routes keep
identical validation messages and error semantics; only Flask-specific parsing is dropped.
"""

from __future__ import annotations

import json
import math
from typing import Any

from fastapi import Request

from soccer_homography.data.dataTypes import Point2D


def integer(
    payload: Any,
    key: str,
    *,
    minimum: int,
    default: int | None = None,
) -> int:
  value = payload.get(key, default) if hasattr(payload, "get") else default
  if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
    raise ValueError(f"{key} must be an integer greater than or equal to {minimum}.")
  return value


def required_string(payload: dict[str, Any], key: str) -> str:
  value = payload.get(key)
  if not isinstance(value, str) or not value.strip():
    raise ValueError(f"{key} is required.")
  return value.strip()


def optional_string(payload: dict[str, Any], key: str) -> str | None:
  value = payload.get(key)
  if value is None or value == "":
    return None
  if not isinstance(value, str):
    raise ValueError(f"{key} must be a string.")
  return value


def finite_number(payload: dict[str, Any], key: str, coordinate: str, value: Any):
  """Numeric coordinate validation rejecting booleans and non-finite floats."""
  if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
    raise ValueError(f"{key}.{coordinate} must be a finite number.")
  return float(value)


def point_value(payload: dict[str, Any], key: str) -> Point2D:
  value = payload.get(key)
  if not isinstance(value, dict):
    raise ValueError(f"{key} must contain x and y coordinates.")
  x = value.get("x")
  y = value.get("y")
  return Point2D(
      finite_number(payload, key, "x", x),
      finite_number(payload, key, "y", y),
  )


def as_point(points: list[Point2D], index: int) -> dict[str, float] | None:
  if index >= len(points) or points[index] is None:
    return None
  return {"x": points[index].x, "y": points[index].y}


async def json_object(request: Request) -> dict[str, Any]:
  """Parse a JSON request body that must be an object (parity with object_payload)."""
  try:
    payload = await request.json()
  except ValueError as exc:
    raise ValueError("A JSON object is required.") from exc
  if not isinstance(payload, dict):
    raise ValueError("A JSON object is required.")
  return payload


def json_dumps_safe(obj: Any) -> str:
  """Compact JSON serialization matching Flask's separators for SSE frames."""
  return json.dumps(obj, separators=(", ", ":"))