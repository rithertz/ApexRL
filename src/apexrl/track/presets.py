"""Reusable hand-designed track presets for ApexRL."""

from math import cos, isfinite, pi, sin
from numbers import Integral, Real

from apexrl.track.geometry import Point2D
from apexrl.track.track import Track


def _validate_positive_finite(value: object, name: str) -> float:
    """Validate a positive finite real number and return it as a float."""

    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite positive number.")

    try:
        result = float(value)
    except (OverflowError, TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite positive number.") from error

    if not isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be a finite positive number.")

    return result


def create_oval_track(
    *,
    semi_major_axis: float = 45.0,
    semi_minor_axis: float = 25.0,
    width: float = 10.0,
    point_count: int = 32,
    name: str = "ApexRL Oval",
    track_id: str = "apexrl-oval",
) -> Track:
    """Create a validated, counterclockwise elliptical racing circuit.

    The ellipse is approximated by a polygon with evenly spaced angular
    samples. The first centreline point lies on the positive X axis.

    Args:
        semi_major_axis: Horizontal semi-axis length in metres.
        semi_minor_axis: Vertical semi-axis length in metres.
        width: Full road width in metres.
        point_count: Number of centreline vertices.
        name: Human-readable track name.
        track_id: Stable track identifier.

    Returns:
        A validated immutable Track instance.

    Raises:
        ValueError: If an axis is invalid or point_count is below 8.
        ValueError: If the generated geometry cannot form a valid track.
    """

    semi_major_axis = _validate_positive_finite(
        semi_major_axis,
        "semi_major_axis",
    )
    semi_minor_axis = _validate_positive_finite(
        semi_minor_axis,
        "semi_minor_axis",
    )

    if isinstance(point_count, bool) or not isinstance(point_count, Integral) or point_count < 8:
        raise ValueError("point_count must be an integer greater than or equal to 8.")

    # Increasing the parameter angle generates counterclockwise winding.
    centerline = tuple(
        Point2D(
            x=semi_major_axis * cos(2.0 * pi * index / point_count),
            y=semi_minor_axis * sin(2.0 * pi * index / point_count),
        )
        for index in range(point_count)
    )

    return Track.from_centerline(
        points=centerline,
        width=width,
        name=name,
        track_id=track_id,
    )
