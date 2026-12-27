"""Configuration parameters for the ApexRL vehicle model."""

from dataclasses import dataclass
from math import isfinite, radians


@dataclass(frozen=True, slots=True)
class VehicleConfig:
    """Physical and simulation parameters for the vehicle."""

    # Vehicle geometry
    wheelbase: float = 2.5

    # Steering limits (stored internally in radians)
    max_steering_angle: float = radians(30.0)
    max_steering_rate: float = radians(120.0)

    # Longitudinal dynamics
    max_speed: float = 25.0
    max_acceleration: float = 5.0
    max_braking: float = 9.0

    # Simulation configuration
    physics_hz: float = 60.0

    def __post_init__(self) -> None:
        """Validate configuration parameters."""

        positive_parameters = {
            "wheelbase": self.wheelbase,
            "max_steering_angle": self.max_steering_angle,
            "max_steering_rate": self.max_steering_rate,
            "max_speed": self.max_speed,
            "max_acceleration": self.max_acceleration,
            "max_braking": self.max_braking,
            "physics_hz": self.physics_hz,
        }

        for name, value in positive_parameters.items():
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a finite positive number, got {value}")

        if self.max_steering_angle >= radians(90.0):
            raise ValueError("Maximum steering angle must be below 90 degrees.")

    @property
    def dt(self) -> float:
        """Return the fixed physics timestep in seconds."""
        return 1.0 / self.physics_hz
