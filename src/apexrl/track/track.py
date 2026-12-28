"""Immutable racing track representation for ApexRL."""

from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import TYPE_CHECKING

from apexrl.track.geometry import (
    Point2D,
    PointPolygonClassification,
    classify_point_in_polygon,
    cross,
    distance,
    dot,
    left_normal,
    magnitude,
    scale,
    signed_polygon_area,
    subtract,
)
from apexrl.track.track_config import TrackConfig

if TYPE_CHECKING:
    from apexrl.track.projection import TrackProjection


def _orientation(
    a: Point2D,
    b: Point2D,
    c: Point2D,
) -> float:
    """Return the signed cross product of AB and AC."""

    return cross(subtract(b, a), subtract(c, a))


def _point_on_segment(
    point: Point2D,
    start: Point2D,
    end: Point2D,
    tolerance: float,
) -> bool:
    """Return whether a point lies on a segment within tolerance."""

    segment_length = distance(start, end)
    if segment_length <= tolerance:
        return distance(point, start) <= tolerance

    area_distance = abs(_orientation(start, end, point)) / segment_length

    if area_distance > tolerance:
        return False

    return (
        min(start.x, end.x) - tolerance <= point.x <= max(start.x, end.x) + tolerance
        and min(start.y, end.y) - tolerance <= point.y <= max(start.y, end.y) + tolerance
    )


def _segments_intersect(
    a: Point2D,
    b: Point2D,
    c: Point2D,
    d: Point2D,
    tolerance: float,
) -> bool:
    """Return whether two closed line segments intersect."""

    ab_length = distance(a, b)
    cd_length = distance(c, d)
    cross_tolerance = tolerance * max(ab_length, cd_length, 1.0)

    o1 = _orientation(a, b, c)
    o2 = _orientation(a, b, d)
    o3 = _orientation(c, d, a)
    o4 = _orientation(c, d, b)

    def sign(value: float) -> int:
        if value > cross_tolerance:
            return 1
        if value < -cross_tolerance:
            return -1
        return 0

    s1, s2, s3, s4 = sign(o1), sign(o2), sign(o3), sign(o4)

    if s1 * s2 < 0 and s3 * s4 < 0:
        return True

    return (
        (s1 == 0 and _point_on_segment(c, a, b, tolerance))
        or (s2 == 0 and _point_on_segment(d, a, b, tolerance))
        or (s3 == 0 and _point_on_segment(a, c, d, tolerance))
        or (s4 == 0 and _point_on_segment(b, c, d, tolerance))
    )


def _validate_simple_loop(
    points: tuple[Point2D, ...],
    *,
    tolerance: float,
    label: str,
) -> None:
    """Reject degenerate edges and non-adjacent segment intersections."""

    count = len(points)

    for index in range(count):
        start = points[index]
        end = points[(index + 1) % count]

        if distance(start, end) <= tolerance:
            raise ValueError(f"{label} contains a degenerate edge at index {index}.")

    for first in range(count):
        first_start = points[first]
        first_end = points[(first + 1) % count]

        for second in range(first + 1, count):
            # Adjacent edges are expected to share a vertex.
            if second == first:
                continue

            if second == (first + 1) % count:
                continue

            if first == (second + 1) % count:
                continue

            second_start = points[second]
            second_end = points[(second + 1) % count]

            if _segments_intersect(
                first_start,
                first_end,
                second_start,
                second_end,
                tolerance,
            ):
                raise ValueError(f"{label} self-intersects between segments {first} and {second}.")


def _offset_boundary(
    centerline: tuple[Point2D, ...],
    half_width: float,
    side: float,
    config: TrackConfig,
) -> tuple[Point2D, ...]:
    """Construct one offset boundary using miter and bevel joins.

    side=+1 produces the left boundary.
    side=-1 produces the right boundary.
    """

    result: list[Point2D] = []
    count = len(centerline)

    for index, vertex in enumerate(centerline):
        previous = centerline[(index - 1) % count]
        following = centerline[(index + 1) % count]

        incoming = subtract(vertex, previous)
        outgoing = subtract(following, vertex)

        incoming_direction = scale(incoming, 1.0 / magnitude(incoming))
        outgoing_direction = scale(outgoing, 1.0 / magnitude(outgoing))

        incoming_normal = scale(
            left_normal(incoming_direction),
            side,
        )
        outgoing_normal = scale(
            left_normal(outgoing_direction),
            side,
        )

        incoming_offset = (
            vertex.x + half_width * incoming_normal.x,
            vertex.y + half_width * incoming_normal.y,
        )
        outgoing_offset = (
            vertex.x + half_width * outgoing_normal.x,
            vertex.y + half_width * outgoing_normal.y,
        )

        point_a = Point2D(*incoming_offset)
        point_b = Point2D(*outgoing_offset)

        denominator = cross(incoming_direction, outgoing_direction)
        direction_dot = dot(incoming_direction, outgoing_direction)

        # Straight or almost-straight vertex.
        if abs(denominator) <= 1e-12:
            if direction_dot <= 0.0:
                raise ValueError(f"Track contains a reversal or cusp at vertex {index}.")

            average_normal = Point2D(
                incoming_normal.x + outgoing_normal.x,
                incoming_normal.y + outgoing_normal.y,
            )

            average_length = magnitude(average_normal)

            if average_length <= 1e-12:
                raise ValueError(f"Cannot construct boundary at vertex {index}.")

            average_normal = scale(
                average_normal,
                1.0 / average_length,
            )

            result.append(
                Point2D(
                    vertex.x + half_width * average_normal.x,
                    vertex.y + half_width * average_normal.y,
                )
            )
            continue

        # Intersection of the two offset lines.
        offset_difference = subtract(point_b, point_a)

        parameter = cross(offset_difference, outgoing_direction) / denominator

        miter_point = Point2D(
            point_a.x + parameter * incoming_direction.x,
            point_a.y + parameter * incoming_direction.y,
        )

        miter_length = distance(vertex, miter_point)
        miter_ratio = miter_length / half_width

        # A miter-limit fallback is required on the outside of a turn.
        # The inside offset should retain its intersection point.
        is_outer_side = side * denominator < 0.0

        if not is_outer_side or miter_ratio <= config.max_miter_ratio:
            result.append(miter_point)
        else:
            # Bevel fallback on the outside of a sharp turn.
            result.extend((point_a, point_b))

    return tuple(result)


@dataclass(frozen=True, slots=True, init=False)
class Track:
    """An immutable, validated, constant-width closed racing circuit."""

    centerline: tuple[Point2D, ...]
    left_boundary: tuple[Point2D, ...]
    right_boundary: tuple[Point2D, ...]
    segment_lengths: tuple[float, ...]
    cumulative_lengths: tuple[float, ...]
    length: float
    width: float
    name: str
    track_id: str | None
    config: TrackConfig

    @classmethod
    def from_centerline(
        cls,
        points: Iterable[Point2D],
        width: float | None = None,
        name: str = "Unnamed Track",
        track_id: str | None = None,
        config: TrackConfig | None = None,
    ) -> "Track":
        """Construct and validate a track from a closed centreline.

        The first point must not be repeated at the end.
        Centreline winding must be counterclockwise.

        Args:
            points: Ordered centreline points in world coordinates.
            width: Full track width in metres.
            name: Human-readable track name.
            track_id: Optional stable identifier.
            config: Optional geometric configuration.

        Returns:
            A fully validated immutable Track instance.
        """

        if config is None:
            config = TrackConfig() if width is None else TrackConfig(track_width=width)

        if not isinstance(config, TrackConfig):
            raise TypeError("config must be a TrackConfig instance.")

        if not isinstance(name, str) or not name.strip():
            raise ValueError("Track name must be a non-empty string.")

        if track_id is not None:
            if not isinstance(track_id, str) or not track_id.strip():
                raise ValueError("track_id must be None or a non-empty string.")

        try:
            centerline = tuple(points)
        except TypeError as error:
            raise TypeError("points must be an iterable of Point2D instances.") from error

        if len(centerline) < 3:
            raise ValueError("A closed track requires at least three centreline points.")

        for index, point in enumerate(centerline):
            if not isinstance(point, Point2D):
                raise TypeError(f"Centreline point {index} must be a Point2D instance.")

        # When both are supplied, they must agree.
        if width is not None:
            if (
                isinstance(width, bool)
                or not isinstance(width, Real)
                or not isfinite(width)
                or width <= 0.0
            ):
                raise ValueError("width must be a finite positive number.")

            if abs(width - config.track_width) > config.geometry_tolerance:
                raise ValueError("width and config.track_width disagree.")

        actual_width = config.track_width

        # Validate centreline edges, including the closing edge.
        _validate_simple_loop(
            centerline,
            tolerance=config.geometry_tolerance,
            label="Centreline",
        )

        # Every segment must meet the configured minimum length.
        count = len(centerline)
        segment_lengths = tuple(
            distance(centerline[index], centerline[(index + 1) % count]) for index in range(count)
        )

        for index, segment_length in enumerate(segment_lengths):
            if segment_length < config.min_segment_length:
                raise ValueError(
                    f"Centreline segment {index} is too short: {segment_length:.12g} m."
                )

        area = signed_polygon_area(centerline)
        area_tolerance = config.geometry_tolerance**2

        if abs(area) <= area_tolerance:
            raise ValueError("Centreline has zero or near-zero signed area.")

        if area < 0.0:
            raise ValueError("Centreline must have counterclockwise winding.")

        # Build cumulative arc-length values.
        cumulative = [0.0]
        for segment_length in segment_lengths[:-1]:
            cumulative.append(cumulative[-1] + segment_length)

        total_length = sum(segment_lengths)

        half_width = actual_width / 2.0

        left_boundary = _offset_boundary(
            centerline,
            half_width,
            side=1.0,
            config=config,
        )

        right_boundary = _offset_boundary(
            centerline,
            half_width,
            side=-1.0,
            config=config,
        )

        # Validate each offset loop independently.
        for label, boundary in (
            ("Left boundary", left_boundary),
            ("Right boundary", right_boundary),
        ):
            if len(boundary) < 3:
                raise ValueError(f"{label} has fewer than three vertices.")

            _validate_simple_loop(
                boundary,
                tolerance=config.geometry_tolerance,
                label=label,
            )

            boundary_area = signed_polygon_area(boundary)

            if boundary_area <= area_tolerance:
                raise ValueError(f"{label} is collapsed or has invalid winding.")

            if label == "Left boundary" and boundary_area >= area - area_tolerance:
                raise ValueError("Left boundary has collapsed or crossed outside the centreline.")

            if label == "Right boundary" and boundary_area <= area + area_tolerance:
                raise ValueError("Right boundary has collapsed or crossed inside the centreline.")

        # The two road boundaries must never cross one another.
        for left_index, left_start in enumerate(left_boundary):
            left_end = left_boundary[(left_index + 1) % len(left_boundary)]

            for right_index, right_start in enumerate(right_boundary):
                right_end = right_boundary[(right_index + 1) % len(right_boundary)]

                if _segments_intersect(
                    left_start,
                    left_end,
                    right_start,
                    right_end,
                    config.geometry_tolerance,
                ):
                    raise ValueError("Left and right boundaries intersect.")

        instance = object.__new__(cls)

        object.__setattr__(instance, "centerline", centerline)
        object.__setattr__(instance, "left_boundary", left_boundary)
        object.__setattr__(instance, "right_boundary", right_boundary)
        object.__setattr__(instance, "segment_lengths", segment_lengths)
        object.__setattr__(
            instance,
            "cumulative_lengths",
            tuple(cumulative),
        )
        object.__setattr__(instance, "length", total_length)
        object.__setattr__(instance, "width", actual_width)
        object.__setattr__(instance, "name", name.strip())
        object.__setattr__(instance, "track_id", track_id)
        object.__setattr__(instance, "config", config)

        return instance

    def contains_point(
        self,
        point: Point2D,
        *,
        tolerance: float | None = None,
    ) -> bool:
        """Return whether a point lies within the drivable track area.

        The drivable area is bounded by the inner (left) and outer
        (right) track boundaries. Points on either boundary, including
        points within the specified tolerance, are considered contained.

        Args:
            point: Query position in world coordinates.
            tolerance: Non-negative Euclidean boundary tolerance.
                Defaults to the track's geometry tolerance.

        Returns:
            True if the point is in the drivable area or within the
            tolerance of either boundary; otherwise False.
        """

        if tolerance is None:
            tolerance = self.config.geometry_tolerance

        outer_classification = classify_point_in_polygon(
            point,
            self.right_boundary,
            tolerance=tolerance,
        )

        if outer_classification is PointPolygonClassification.OUTSIDE:
            return False

        inner_classification = classify_point_in_polygon(
            point,
            self.left_boundary,
            tolerance=tolerance,
        )

        return inner_classification is not PointPolygonClassification.INSIDE

    def project_candidates(
        self,
        position: Point2D,
        *,
        max_distance: float | None = None,
    ) -> tuple["TrackProjection", ...]:
        """Return centreline projections ordered by distance."""

        from apexrl.track.projection import project_candidates

        return project_candidates(
            self,
            position,
            max_distance=max_distance,
        )

    def project(
        self,
        position: Point2D,
        *,
        max_distance: float | None = None,
    ) -> "TrackProjection":
        """Return the nearest centreline projection."""

        from apexrl.track.projection import project_to_track

        return project_to_track(
            self,
            position,
            max_distance=max_distance,
        )
