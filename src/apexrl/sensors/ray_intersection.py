"""Robust intersection between finite rays and line segments."""

from dataclasses import dataclass
from math import hypot, isclose, isfinite
from numbers import Real
from sys import float_info

from apexrl.track.geometry import Point2D


def _finite_float(value: object, name: str) -> float:
    """Validate a real scalar and return it as a finite float."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number.")
    try:
        result = float(value)
    except (OverflowError, TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite real number.") from error
    if not isfinite(result):
        raise ValueError(f"{name} must be a finite real number.")
    return result


def _validate_point(value: object, name: str) -> Point2D:
    """Validate a geometry point and its coordinates."""
    if not isinstance(value, Point2D):
        raise ValueError(f"{name} must be a Point2D instance.")
    return value


def _dot(ax: float, ay: float, bx: float, by: float) -> float:
    return ax * bx + ay * by


def _cross(ax: float, ay: float, bx: float, by: float) -> float:
    return ax * by - ay * bx


@dataclass(frozen=True, slots=True)
class RaySegmentIntersection:
    """An intersection between a finite ray and a line segment."""

    point: Point2D
    distance: float
    segment_parameter: float

    def __post_init__(self) -> None:
        _validate_point(self.point, "point")
        distance = _finite_float(self.distance, "distance")
        parameter = _finite_float(self.segment_parameter, "segment_parameter")
        if distance < 0.0:
            raise ValueError("distance must be non-negative.")
        if not 0.0 <= parameter <= 1.0:
            raise ValueError("segment_parameter must be within [0, 1].")
        object.__setattr__(self, "distance", distance)
        object.__setattr__(self, "segment_parameter", parameter)


def intersect_ray_segment(
    origin: Point2D,
    direction: Point2D,
    segment_start: Point2D,
    segment_end: Point2D,
    max_range: float,
    tolerance: float = 1e-9,
) -> RaySegmentIntersection | None:
    """Return the nearest intersection of a finite ray and a segment.

    The ray is origin + t * direction for 0 <= t <= max_range. Direction
    must be a unit vector. Geometric tolerance is measured in metres.

    Parallel/collinear classification uses a floating-point roundoff
    threshold, not the user-space geometric tolerance. This distinction
    is essential: a shallow segment can cross the ray while both endpoints
    are individually within the geometric tolerance of its supporting line.
    Such a segment must be solved as a true intersection, not approximated
    as collinear.
    """
    origin = _validate_point(origin, "origin")
    direction = _validate_point(direction, "direction")
    segment_start = _validate_point(segment_start, "segment_start")
    segment_end = _validate_point(segment_end, "segment_end")
    max_range = _finite_float(max_range, "max_range")
    tolerance = _finite_float(tolerance, "tolerance")

    if max_range <= 0.0:
        raise ValueError("max_range must be positive.")
    if tolerance <= 0.0:
        raise ValueError("tolerance must be positive.")
    if tolerance >= max_range:
        raise ValueError("tolerance must be smaller than max_range.")

    direction_length = hypot(direction.x, direction.y)
    if not isclose(direction_length, 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("direction must be a unit vector.")
    dx = direction.x / direction_length
    dy = direction.y / direction_length

    ax, ay = segment_start.x, segment_start.y
    bx, by = segment_end.x, segment_end.y
    sx, sy = bx - ax, by - ay
    segment_length = hypot(sx, sy)
    if not isfinite(segment_length):
        raise ValueError("Segment coordinates produce an invalid length.")
    if segment_length == 0.0:
        raise ValueError("The segment must have non-zero length.")

    qx, qy = ax - origin.x, ay - origin.y
    end_qx, end_qy = bx - origin.x, by - origin.y
    if not all(isfinite(value) for value in (qx, qy, end_qx, end_qy)):
        raise ValueError("Coordinates produce an invalid displacement.")

    denominator = _cross(dx, dy, sx, sy)
    start_offset = _cross(qx, qy, dx, dy)
    end_offset = _cross(end_qx, end_qy, dx, dy)

    # The cross product has units of metres here. Its roundoff scale is
    # proportional to segment length; it must not be compared directly to
    # the caller's geometric tolerance.
    parallel_roundoff = 16.0 * float_info.epsilon * segment_length
    numerically_parallel = abs(denominator) <= parallel_roundoff

    # Opposite signed offsets prove that the segment crosses the ray's
    # supporting line. Even a very shallow crossing must use the exact
    # parametric solution rather than the collinear overlap approximation.
    crosses_supporting_line = (
        (start_offset <= 0.0 <= end_offset)
        or (end_offset <= 0.0 <= start_offset)
    ) and (start_offset != 0.0 or end_offset != 0.0)
    within_collinear_tolerance = (
        abs(start_offset) <= tolerance and abs(end_offset) <= tolerance
    )

    if not crosses_supporting_line and (
        numerically_parallel or within_collinear_tolerance
    ):
        # For a genuinely parallel segment, both endpoints must be within
        # the geometric tolerance of the ray's supporting line.
        if abs(start_offset) > tolerance or abs(end_offset) > tolerance:
            return None

        start_distance = _dot(qx, qy, dx, dy)
        end_distance = _dot(end_qx, end_qy, dx, dy)
        if not isfinite(start_distance) or not isfinite(end_distance):
            raise ValueError("Coordinates produce invalid projected distances.")

        nearest_distance = max(0.0, min(start_distance, end_distance))
        farthest_distance = min(max_range, max(start_distance, end_distance))
        if nearest_distance > farthest_distance + tolerance:
            return None

        hit_distance = min(nearest_distance, max_range)
        projected_span = end_distance - start_distance
        parameter = (
            0.0 if projected_span == 0.0 else (hit_distance - start_distance) / projected_span
        )
        parameter = min(1.0, max(0.0, parameter))
        point = Point2D(
            origin.x + hit_distance * dx,
            origin.y + hit_distance * dy,
        )
        return RaySegmentIntersection(point, hit_distance, parameter)

    # Non-parallel (including numerically shallow) case: solve the exact
    # parametric equations O + t*d = A + u*(B-A).
    if denominator == 0.0:
        return None

    ray_distance = _cross(qx, qy, sx, sy) / denominator
    segment_parameter = _cross(qx, qy, dx, dy) / denominator
    if not isfinite(ray_distance) or not isfinite(segment_parameter):
        return None

    parameter_tolerance = tolerance / segment_length
    if segment_parameter < -parameter_tolerance or segment_parameter > 1.0 + parameter_tolerance:
        return None
    if ray_distance < -tolerance or ray_distance > max_range + tolerance:
        return None

    ray_distance = min(max_range, max(0.0, ray_distance))
    segment_parameter = min(1.0, max(0.0, segment_parameter))
    point = Point2D(
        origin.x + ray_distance * dx,
        origin.y + ray_distance * dy,
    )
    return RaySegmentIntersection(point, ray_distance, segment_parameter)
