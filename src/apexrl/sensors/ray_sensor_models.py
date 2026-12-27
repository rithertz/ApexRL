"""Immutable result models for ApexRL ray-based range sensors."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isclose, isfinite, pi
from numbers import Integral, Real
from typing import Literal

from apexrl.track.geometry import Point2D

BoundarySide = Literal["left", "right"]


def _finite_float(value: object, name: str) -> float:
    """Return a finite real scalar as float, rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number.")
    try:
        result = float(value)
    except (OverflowError, TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite real number.") from error
    if not isfinite(result):
        raise ValueError(f"{name} must be a finite real number.")
    return result


def _validated_point(value: object, name: str) -> Point2D:
    """Validate a geometry point and its coordinates."""
    if not isinstance(value, Point2D):
        raise ValueError(f"{name} must be a Point2D instance.")
    _finite_float(value.x, f"{name}.x")
    _finite_float(value.y, f"{name}.y")
    return value


@dataclass(frozen=True, slots=True)
class RayHit:
    """The nearest intersection between one ray and a track boundary."""

    point: Point2D
    boundary: BoundarySide
    segment_index: int
    distance: float

    def __post_init__(self) -> None:
        _validated_point(self.point, "point")
        if self.boundary not in ("left", "right"):
            raise ValueError("boundary must be either 'left' or 'right'.")
        if isinstance(self.segment_index, bool) or not isinstance(self.segment_index, Integral):
            raise ValueError("segment_index must be a non-negative integer.")
        if self.segment_index < 0:
            raise ValueError("segment_index must be a non-negative integer.")
        distance = _finite_float(self.distance, "distance")
        if distance < 0.0:
            raise ValueError("distance must be non-negative.")
        object.__setattr__(self, "segment_index", int(self.segment_index))
        object.__setattr__(self, "distance", distance)


@dataclass(frozen=True, slots=True)
class RangeReading:
    """One ray's physical range measurement and optional intersection data.

    A hit must contain consistent RayHit metadata. The hit point must agree
    with origin + direction * distance within a small floating-point
    tolerance. A no-hit reading must not contain hit metadata.
    """

    relative_angle: float
    origin: Point2D
    direction: Point2D
    distance: float
    hit: bool
    hit_details: RayHit | None = None

    def __post_init__(self) -> None:
        relative_angle = _finite_float(self.relative_angle, "relative_angle")
        if not -pi <= relative_angle <= pi:
            raise ValueError("relative_angle must be within [-pi, pi].")

        origin = _validated_point(self.origin, "origin")
        direction = _validated_point(self.direction, "direction")
        direction_length = hypot(direction.x, direction.y)
        if not isclose(direction_length, 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("direction must be a unit vector.")

        distance = _finite_float(self.distance, "distance")
        if distance < 0.0:
            raise ValueError("distance must be non-negative.")
        if not isinstance(self.hit, bool):
            raise ValueError("hit must be a boolean.")

        if self.hit:
            if not isinstance(self.hit_details, RayHit):
                raise ValueError("A hit reading must include RayHit hit_details.")
            detail = self.hit_details
            consistency_tolerance = max(
                1e-9,
                1e-12 * max(1.0, abs(distance), abs(detail.distance)),
            )
            if abs(distance - detail.distance) > consistency_tolerance:
                raise ValueError("distance must agree with hit_details.distance for a hit reading.")

            expected_x = origin.x + direction.x * distance
            expected_y = origin.y + direction.y * distance
            point_error = hypot(
                detail.point.x - expected_x,
                detail.point.y - expected_y,
            )
            if point_error > consistency_tolerance:
                raise ValueError(
                    "hit_details.point must agree with origin + direction * distance."
                )
        elif self.hit_details is not None:
            raise ValueError("A no-hit reading must not include hit_details.")

        object.__setattr__(self, "relative_angle", relative_angle)
        object.__setattr__(self, "distance", distance)
