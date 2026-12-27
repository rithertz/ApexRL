"""Stateless centreline projection for ApexRL tracks."""

from dataclasses import dataclass
from math import atan2, isfinite
from numbers import Real
from typing import TYPE_CHECKING

from apexrl.track.geometry import (
    Point2D,
    closest_point_on_segment,
    cross,
    distance,
    normalize,
    subtract,
)

if TYPE_CHECKING:
    from apexrl.track.track import Track


@dataclass(frozen=True, slots=True)
class TrackProjection:
    """Geometric projection of a position onto one track segment."""

    segment_index: int
    segment_parameter: float
    point: Point2D
    along_track_distance: float
    lateral_offset: float
    distance: float
    heading: float

    @property
    def distance_squared(self) -> float:
        """Return squared distance to the centreline."""
        return self.distance * self.distance


def project_candidates(
    track: "Track",
    position: Point2D,
    *,
    max_distance: float | None = None,
) -> tuple[TrackProjection, ...]:
    """Project a position onto every segment of a track.

    Results are sorted by increasing Euclidean distance. Equal-distance
    results are ordered by segment index for deterministic behaviour.

    Args:
        track: Validated immutable track.
        position: World-space position to project.
        max_distance: Optional maximum accepted distance in metres.

    Returns:
        All segment projections within max_distance, or all projections
        when max_distance is None.

    Raises:
        TypeError: If track or position has an invalid type.
        ValueError: If max_distance is invalid or no candidate qualifies.
    """

    from apexrl.track.track import Track

    if not isinstance(track, Track):
        raise TypeError("track must be a Track instance.")

    if not isinstance(position, Point2D):
        raise TypeError("position must be a Point2D instance.")

    if max_distance is not None:
        if (
            isinstance(max_distance, bool)
            or not isinstance(max_distance, Real)
            or not isfinite(max_distance)
            or max_distance < 0.0
        ):
            raise ValueError("max_distance must be a finite non-negative number.")

    candidates: list[TrackProjection] = []

    for index, segment_length in enumerate(track.segment_lengths):
        start = track.centerline[index]
        end = track.centerline[(index + 1) % len(track.centerline)]

        projected_point, parameter = closest_point_on_segment(
            position,
            start,
            end,
            tolerance=track.config.geometry_tolerance,
        )

        separation = subtract(position, projected_point)
        tangent = normalize(subtract(end, start))

        lateral_offset = cross(tangent, separation)
        projection_distance = distance(position, projected_point)

        if max_distance is not None and projection_distance > max_distance:
            continue

        along_track_distance = track.cumulative_lengths[index] + parameter * segment_length

        # Canonicalise the finish-line seam to zero.
        if along_track_distance >= (track.length - track.config.geometry_tolerance):
            along_track_distance = 0.0

        heading = atan2(tangent.y, tangent.x)

        candidates.append(
            TrackProjection(
                segment_index=index,
                segment_parameter=parameter,
                point=projected_point,
                along_track_distance=along_track_distance,
                lateral_offset=lateral_offset,
                distance=projection_distance,
                heading=heading,
            )
        )

    candidates.sort(
        key=lambda candidate: (
            candidate.distance_squared,
            candidate.segment_index,
        )
    )

    if not candidates:
        raise ValueError("No centreline projection lies within max_distance.")

    return tuple(candidates)


def project_to_track(
    track: "Track",
    position: Point2D,
    *,
    max_distance: float | None = None,
) -> TrackProjection:
    """Return the nearest centreline projection."""

    return project_candidates(
        track,
        position,
        max_distance=max_distance,
    )[0]
