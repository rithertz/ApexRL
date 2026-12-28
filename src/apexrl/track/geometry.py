"""Pure 2D geometry primitives for ApexRL."""

from dataclasses import dataclass
from enum import Enum, auto
from math import hypot, isfinite
from numbers import Real


class PointPolygonClassification(Enum):
    """Classification of a point relative to a polygon."""

    INSIDE = auto()
    OUTSIDE = auto()
    BOUNDARY = auto()


@dataclass(frozen=True, slots=True)
class Point2D:
    """An immutable two-dimensional point or vector in world coordinates."""

    x: float
    y: float

    def __post_init__(self) -> None:
        """Validate and normalise coordinate values."""

        for name, value in (("x", self.x), ("y", self.y)):
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
                raise ValueError(f"Point coordinate {name} must be finite, got {value!r}")

        object.__setattr__(self, "x", float(self.x))
        object.__setattr__(self, "y", float(self.y))


def _require_point(value: Point2D, name: str) -> None:
    """Validate a point argument."""

    if not isinstance(value, Point2D):
        raise TypeError(f"{name} must be a Point2D instance.")


def _require_finite_scalar(value: float, name: str) -> None:
    """Validate a finite scalar argument."""

    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")


def add(a: Point2D, b: Point2D) -> Point2D:
    """Return the vector sum a + b."""

    _require_point(a, "a")
    _require_point(b, "b")
    return Point2D(a.x + b.x, a.y + b.y)


def subtract(a: Point2D, b: Point2D) -> Point2D:
    """Return the vector difference a - b."""

    _require_point(a, "a")
    _require_point(b, "b")
    return Point2D(a.x - b.x, a.y - b.y)


def scale(vector: Point2D, scalar: float) -> Point2D:
    """Multiply a vector by a finite scalar."""

    _require_point(vector, "vector")
    _require_finite_scalar(scalar, "scalar")
    return Point2D(vector.x * scalar, vector.y * scalar)


def dot(a: Point2D, b: Point2D) -> float:
    """Return the two-dimensional dot product."""

    _require_point(a, "a")
    _require_point(b, "b")
    return a.x * b.x + a.y * b.y


def cross(a: Point2D, b: Point2D) -> float:
    """Return the scalar 2D cross product a.x*b.y - a.y*b.x."""

    _require_point(a, "a")
    _require_point(b, "b")
    return a.x * b.y - a.y * b.x


def squared_magnitude(vector: Point2D) -> float:
    """Return the squared Euclidean magnitude of a vector."""

    _require_point(vector, "vector")
    return dot(vector, vector)


def magnitude(vector: Point2D) -> float:
    """Return the Euclidean magnitude of a vector."""

    _require_point(vector, "vector")
    return hypot(vector.x, vector.y)


def distance(a: Point2D, b: Point2D) -> float:
    """Return the Euclidean distance between two points."""

    _require_point(a, "a")
    _require_point(b, "b")
    return hypot(b.x - a.x, b.y - a.y)


def normalize(
    vector: Point2D,
    *,
    tolerance: float = 1e-12,
) -> Point2D:
    """Return a unit vector in the same direction.

    Raises:
        ValueError: If the vector is effectively zero or tolerance is invalid.
    """

    _require_point(vector, "vector")
    _require_finite_scalar(tolerance, "tolerance")

    if tolerance <= 0.0:
        raise ValueError("tolerance must be positive.")

    length = magnitude(vector)

    if length <= tolerance:
        raise ValueError("Cannot normalize a zero-length vector.")

    return Point2D(vector.x / length, vector.y / length)


def left_normal(
    vector: Point2D,
    *,
    tolerance: float = 1e-12,
) -> Point2D:
    """Return the unit normal pointing 90 degrees counterclockwise."""

    unit = normalize(vector, tolerance=tolerance)
    return Point2D(-unit.y, unit.x)


def right_normal(
    vector: Point2D,
    *,
    tolerance: float = 1e-12,
) -> Point2D:
    """Return the unit normal pointing 90 degrees clockwise."""

    unit = normalize(vector, tolerance=tolerance)
    return Point2D(unit.y, -unit.x)


def closest_point_on_segment(
    point: Point2D,
    start: Point2D,
    end: Point2D,
    *,
    tolerance: float = 1e-12,
) -> tuple[Point2D, float]:
    """Project a point onto a finite segment.

    Returns:
        A tuple containing:
        - The closest point on the segment.
        - The segment parameter t, clamped to [0, 1].

    Raises:
        ValueError: If the segment is degenerate or tolerance is invalid.
    """

    _require_point(point, "point")
    _require_point(start, "start")
    _require_point(end, "end")
    _require_finite_scalar(tolerance, "tolerance")

    if tolerance <= 0.0:
        raise ValueError("tolerance must be positive.")

    segment = subtract(end, start)
    length_squared = squared_magnitude(segment)

    if length_squared <= tolerance * tolerance:
        raise ValueError("Cannot project onto a degenerate segment.")

    relative = subtract(point, start)
    parameter = dot(relative, segment) / length_squared
    parameter = max(0.0, min(parameter, 1.0))

    closest = add(start, scale(segment, parameter))
    return closest, parameter


def signed_polygon_area(vertices: tuple[Point2D, ...]) -> float:
    """Return the signed area of a polygon.

    Positive area indicates counterclockwise winding.
    Negative area indicates clockwise winding.

    The polygon is implicitly closed; do not repeat the first vertex.
    This function calculates signed area but does not test for
    self-intersections or polygon validity.
    """

    if not isinstance(vertices, tuple):
        raise TypeError("vertices must be a tuple of Point2D instances.")

    if len(vertices) < 3:
        raise ValueError("A polygon must contain at least three vertices.")

    for vertex in vertices:
        _require_point(vertex, "polygon vertex")

    twice_area = 0.0

    for index, current in enumerate(vertices):
        following = vertices[(index + 1) % len(vertices)]
        twice_area += cross(current, following)

    return 0.5 * twice_area


def classify_point_in_polygon(
    point: Point2D,
    polygon: tuple[Point2D, ...],
    *,
    tolerance: float = 1e-9,
) -> PointPolygonClassification:
    """Classify a point relative to a simple polygon.

    Boundary classification is based on the minimum Euclidean distance
    between the query point and the polygon's finite line segments.

    The polygon is implicitly closed and may have either winding direction.

    This function assumes the polygon is simple and non-degenerate.
    It does not independently detect self-intersections.

    Args:
        point: Query point in world coordinates.
        polygon: Tuple of polygon vertices. Do not repeat the first vertex.
        tolerance: Non-negative Euclidean boundary distance tolerance.

    Returns:
        INSIDE if the point is inside the polygon.
        OUTSIDE if the point is outside the polygon.
        BOUNDARY if its distance to the polygon boundary is
        less than or equal to tolerance.

    Raises:
        TypeError: If point, polygon or polygon vertices have invalid types.
        ValueError: If the polygon has fewer than three vertices,
            contains a zero-length edge, or tolerance is invalid.
    """

    _require_point(point, "point")

    if not isinstance(polygon, tuple):
        raise TypeError("polygon must be a tuple of Point2D instances.")

    if len(polygon) < 3:
        raise ValueError("A polygon must contain at least three vertices.")

    for index, vertex in enumerate(polygon):
        _require_point(vertex, f"polygon vertex {index}")

    _require_finite_scalar(tolerance, "tolerance")

    if tolerance < 0.0:
        raise ValueError("tolerance must be non-negative.")

    # Stage 1: Check Euclidean distance to every finite polygon edge.
    for index, start in enumerate(polygon):
        end = polygon[(index + 1) % len(polygon)]

        segment_x = end.x - start.x
        segment_y = end.y - start.y

        segment_length_squared = segment_x * segment_x + segment_y * segment_y

        if segment_length_squared == 0.0:
            raise ValueError(f"Polygon contains a zero-length edge at index {index}.")

        relative_x = point.x - start.x
        relative_y = point.y - start.y

        parameter = (relative_x * segment_x + relative_y * segment_y) / segment_length_squared

        parameter = max(0.0, min(parameter, 1.0))

        closest_x = start.x + parameter * segment_x
        closest_y = start.y + parameter * segment_y

        separation = hypot(
            point.x - closest_x,
            point.y - closest_y,
        )

        if separation <= tolerance:
            return PointPolygonClassification.BOUNDARY

    # Stage 2: Ray casting for points outside the boundary tolerance.
    inside = False

    for index, start in enumerate(polygon):
        end = polygon[(index + 1) % len(polygon)]

        # Half-open crossing convention prevents double-counting vertices.
        if (start.y > point.y) != (end.y > point.y):
            intersection_x = start.x + (point.y - start.y) * (end.x - start.x) / (end.y - start.y)

            if point.x < intersection_x:
                inside = not inside

    if inside:
        return PointPolygonClassification.INSIDE

    return PointPolygonClassification.OUTSIDE
