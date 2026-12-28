"""Configuration parameters for the ApexRL vehicle model."""

from dataclasses import dataclass
from math import isfinite, radians
from numbers import Real


def _finite_positive_float(value: object, name: str) -> float:
    """Validate a finite positive real scalar and return a float."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite positive real number.")
    try:
        result = float(value)
    except (OverflowError, TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite positive real number.") from error
    if not isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be a finite positive real number.")
    return result


@dataclass(frozen=True, slots=True)
class VehicleConfig:
    """Physical and simulation parameters for the vehicle."""

    wheelbase: float = 2.5
    max_steering_angle: float = radians(30.0)
    max_steering_rate: float = radians(120.0)
    max_speed: float = 25.0
    max_acceleration: float = 5.0
    max_braking: float = 9.0
    physics_hz: float = 60.0

    def __post_init__(self) -> None:
        for name in (
            "wheelbase",
            "max_steering_angle",
            "max_steering_rate",
            "max_speed",
            "max_acceleration",
            "max_braking",
            "physics_hz",
        ):
            object.__setattr__(
                self,
                name,
                _finite_positive_float(getattr(self, name), name),
            )
        if self.max_steering_angle >= radians(90.0):
            raise ValueError("Maximum steering angle must be below 90 degrees.")

    @property
    def dt(self) -> float:
        """Return the fixed physics timestep in seconds."""
        return 1.0 / self.physics_hz
