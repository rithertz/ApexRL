
"""Robust intersection between finite rays and line segments."""

from dataclasses import dataclass
from math import hypot, isclose, isfinite
from numbers import Real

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
    """Validate a geometry point."""

    if not isinstance(value, Point2D):
        raise ValueError(f"{name} must be a Point2D instance.")

    return value


def _dot(ax: float, ay: float, bx: float, by: float) -> float:
    return ax * bx + ay * by


def _cross(ax: float, ay: float, bx: float, by: float) -> float:
    return ax * by - ay * bx


@dataclass(frozen=True, slots=True)
class RaySegmentIntersection:
    """An intersection between a finite ray and a line segment.

    Attributes:
        point:
            Intersection point in world coordinates.
        distance:
            Distance from the ray origin, in metres.
        segment_parameter:
            Position along the segment, where 0 is its start and 1 is
            its end.
    """

    point: Point2D
    distance: float
    segment_parameter: float

    def __post_init__(self) -> None:
        _validate_point(self.point, "point")

        distance = _finite_float(self.distance, "distance")
        parameter = _finite_float(
            self.segment_parameter,
            "segment_parameter",
        )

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
    """Find the nearest intersection of a finite ray and a segment.

    The ray is defined by:

        origin + t * direction, where 0 <= t <= max_range

    Direction must be a unit vector. The segment includes both endpoints.

    Parallel segments are checked for collinearity. If collinear, the
    nearest point in the forward ray/segment overlap is returned.

    Numerical tolerance is expressed in metres and is used for parallel
    classification, collinearity, endpoint acceptance, and range limits.

    Args:
        origin: Ray origin in world coordinates.
        direction: Unit ray direction in world coordinates.
        segment_start: First endpoint of the segment.
        segment_end: Second endpoint of the segment.
        max_range: Maximum ray distance, in metres.
        tolerance: Positive numerical tolerance, in metres.

    Returns:
        The nearest valid intersection, or None if there is no hit.

    Raises:
        ValueError: If inputs are invalid or the segment is degenerate.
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

    raw_dx = direction.x
    raw_dy = direction.y

    direction_length = hypot(raw_dx, raw_dy)

    if not isclose(
        direction_length,
        1.0,
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        raise ValueError("direction must be a unit vector.")

    # Remove harmless floating-point drift so ray_distance remains
    # a physical distance in metres.
    dx = raw_dx / direction_length
    dy = raw_dy / direction_length

    ax = segment_start.x
    ay = segment_start.y
    bx = segment_end.x
    by = segment_end.y

    sx = bx - ax
    sy = by - ay
    segment_length = hypot(sx, sy)

    if not isfinite(segment_length):
        raise ValueError("Segment coordinates produce an invalid length.")

    if segment_length == 0.0:
        raise ValueError("The segment must have non-zero length.")

    qx = ax - origin.x
    qy = ay - origin.y

    if not isfinite(qx) or not isfinite(qy):
        raise ValueError("Coordinates produce an invalid displacement.")

    denominator = _cross(dx, dy, sx, sy)

    # A near-parallel segment is handled separately to avoid unstable
    # division by a very small denominator.
    if abs(denominator) <= tolerance:
        # For a parallel segment, both endpoints must lie within the
        # tolerance distance of the ray's supporting line.
        start_offset = _cross(qx, qy, dx, dy)

        end_qx = bx - origin.x
        end_qy = by - origin.y

        if not isfinite(end_qx) or not isfinite(end_qy):
            raise ValueError("Coordinates produce an invalid displacement.")

        end_offset = _cross(
            end_qx,
            end_qy,
            dx,
            dy,
        )

        if abs(start_offset) > tolerance or abs(end_offset) > tolerance:
            return None

        # The segment is collinear (within tolerance). Project both
        # endpoints onto the unit ray to obtain their signed distances.
        start_distance = _dot(qx, qy, dx, dy)
        end_distance = _dot(end_qx, end_qy, dx, dy)

        if not isfinite(start_distance) or not isfinite(end_distance):
            raise ValueError("Coordinates produce invalid projected distances.")

        nearest_distance = max(
            0.0,
            min(start_distance, end_distance),
        )

        farthest_distance = min(
            max_range,
            max(start_distance, end_distance),
        )

        if nearest_distance > farthest_distance + tolerance:
            return None

        # Clamp a tolerance-sized overshoot to the finite ray.
        distance = min(nearest_distance, max_range)

        # Recover the corresponding location along the segment.
        projected_span = end_distance - start_distance

        if projected_span == 0.0:
            parameter = 0.0
        else:
            parameter = (
                distance - start_distance
            ) / projected_span

        parameter = min(1.0, max(0.0, parameter))

        point = Point2D(
            origin.x + distance * dx,
            origin.y + distance * dy,
        )

        return RaySegmentIntersection(
            point=point,
            distance=distance,
            segment_parameter=parameter,
        )

    # Non-parallel case: solve the two parametric equations.
    ray_distance = _cross(qx, qy, sx, sy) / denominator
    segment_parameter = _cross(qx, qy, dx, dy) / denominator

    if not isfinite(ray_distance) or not isfinite(segment_parameter):
        return None

    # Convert the metre tolerance into a dimensionless segment-parameter
    # tolerance. This makes endpoint acceptance independent of segment size.
    parameter_tolerance = tolerance / segment_length

    if (
        segment_parameter < -parameter_tolerance
        or segment_parameter > 1.0 + parameter_tolerance
    ):
        return None

    if ray_distance < -tolerance or ray_distance > max_range + tolerance:
        return None

    # Clamp values that are outside the mathematical interval only by
    # the accepted numerical tolerance.
    ray_distance = min(max_range, max(0.0, ray_distance))
    segment_parameter = min(1.0, max(0.0, segment_parameter))

    point = Point2D(
        origin.x + ray_distance * dx,
        origin.y + ray_distance * dy,
    )

    return RaySegmentIntersection(
        point=point,
        distance=ray_distance,
        segment_parameter=segment_parameter,
    )
