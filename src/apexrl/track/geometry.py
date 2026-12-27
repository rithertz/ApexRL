"""Pure 2D geometry primitives for ApexRL."""

from dataclasses import dataclass
from math import hypot, isfinite
from numbers import Real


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
