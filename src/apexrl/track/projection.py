"""Stateless centreline projection for ApexRL tracks."""

from dataclasses import dataclass
from math import atan2, isfinite
from numbers import Integral, Real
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


def _finite_float(value: object, name: str) -> float:
    """Validate and normalise a finite real scalar."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number.")
    try:
        result = float(value)
    except (OverflowError, TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite real number.") from error
    if not isfinite(result):
        raise ValueError(f"{name} must be a finite real number.")
    return result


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

    def __post_init__(self) -> None:
        if isinstance(self.segment_index, bool) or not isinstance(self.segment_index, Integral):
            raise ValueError("segment_index must be a non-negative integer.")
        if self.segment_index < 0:
            raise ValueError("segment_index must be a non-negative integer.")
        if not isinstance(self.point, Point2D):
            raise TypeError("point must be a Point2D instance.")

        parameter = _finite_float(self.segment_parameter, "segment_parameter")
        along = _finite_float(self.along_track_distance, "along_track_distance")
        lateral = _finite_float(self.lateral_offset, "lateral_offset")
        separation = _finite_float(self.distance, "distance")
        heading = _finite_float(self.heading, "heading")

        if not 0.0 <= parameter <= 1.0:
            raise ValueError("segment_parameter must be within [0, 1].")
        if along < 0.0:
            raise ValueError("along_track_distance must be non-negative.")
        if separation < 0.0:
            raise ValueError("distance must be non-negative.")

        object.__setattr__(self, "segment_index", int(self.segment_index))
        object.__setattr__(self, "segment_parameter", parameter)
        object.__setattr__(self, "along_track_distance", along)
        object.__setattr__(self, "lateral_offset", lateral)
        object.__setattr__(self, "distance", separation)
        object.__setattr__(self, "heading", heading)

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
    """Project a position onto every segment of a track."""
    from apexrl.track.track import Track

    if not isinstance(track, Track):
        raise TypeError("track must be a Track instance.")
    if not isinstance(position, Point2D):
        raise TypeError("position must be a Point2D instance.")

    if max_distance is not None:
        max_distance = _finite_float(max_distance, "max_distance")
        if max_distance < 0.0:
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

        along = track.cumulative_lengths[index] + parameter * segment_length
        if along >= track.length - track.config.geometry_tolerance:
            along = 0.0

        candidates.append(
            TrackProjection(
                segment_index=index,
                segment_parameter=parameter,
                point=projected_point,
                along_track_distance=along,
                lateral_offset=lateral_offset,
                distance=projection_distance,
                heading=atan2(tangent.y, tangent.x),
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
    return project_candidates(track, position, max_distance=max_distance)[0]
