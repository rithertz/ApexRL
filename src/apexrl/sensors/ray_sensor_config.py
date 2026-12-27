"""Configuration for ApexRL ray-based range sensors."""

from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite, pi, radians
from numbers import Real

_DEFAULT_RAY_ANGLES = (
    radians(-90.0),
    radians(-60.0),
    radians(-30.0),
    0.0,
    radians(30.0),
    radians(60.0),
    radians(90.0),
)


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


@dataclass(frozen=True, slots=True)
class RaySensorConfig:
    """Immutable configuration for a forward-facing fan of range rays.

    Attributes:
        ray_angles:
            Ordered angles relative to the vehicle heading, in radians.
            Positive angles rotate counterclockwise.
        max_range:
            Maximum measurable distance in metres.
        origin_offset:
            Longitudinal sensor offset from the vehicle reference position,
            in metres. Positive values place the sensor forward.
        tolerance:
            Numerical tolerance in metres for ray/segment intersection.
    """

    ray_angles: tuple[float, ...] = _DEFAULT_RAY_ANGLES
    max_range: float = 30.0
    origin_offset: float = 0.0
    tolerance: float = 1e-9

    def __post_init__(self) -> None:
        """Validate and normalise the configuration."""

        if isinstance(self.ray_angles, (str, bytes)):
            raise ValueError("ray_angles must be a non-empty iterable of angles.")

        if not isinstance(self.ray_angles, Iterable):
            raise ValueError("ray_angles must be a non-empty iterable of angles.")

        try:
            raw_angles = tuple(self.ray_angles)
        except (TypeError, ValueError) as error:
            raise ValueError("ray_angles must be a valid iterable of angles.") from error

        if not raw_angles:
            raise ValueError("At least one ray angle is required.")

        angles = tuple(
            _finite_float(angle, f"ray_angles[{index}]") for index, angle in enumerate(raw_angles)
        )

        for index, angle in enumerate(angles):
            if not -pi <= angle <= pi:
                raise ValueError(f"ray_angles[{index}] must be within [-pi, pi], got {angle}.")

        # Compare directions rather than raw angle values. This also catches
        # -pi and +pi, which describe the same direction.
        directions = {angle % (2.0 * pi) for angle in angles}

        if len(directions) != len(angles):
            raise ValueError("ray_angles must not contain duplicate directions.")

        if angles.count(0.0) != 1:
            raise ValueError("Exactly one forward-facing ray at angle 0.0 is required.")

        max_range = _finite_float(self.max_range, "max_range")
        origin_offset = _finite_float(self.origin_offset, "origin_offset")
        tolerance = _finite_float(self.tolerance, "tolerance")

        if max_range <= 0.0:
            raise ValueError("max_range must be positive.")

        if tolerance <= 0.0:
            raise ValueError("tolerance must be positive.")

        if tolerance >= max_range:
            raise ValueError("tolerance must be smaller than max_range.")

        object.__setattr__(self, "ray_angles", angles)
        object.__setattr__(self, "max_range", max_range)
        object.__setattr__(self, "origin_offset", origin_offset)
        object.__setattr__(self, "tolerance", tolerance)
