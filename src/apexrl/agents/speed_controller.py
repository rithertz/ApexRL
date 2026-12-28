"""Proportional speed controller for ApexRL."""

from dataclasses import dataclass
from math import isfinite
from numbers import Real

from apexrl.vehicle.vehicle_config import VehicleConfig


@dataclass(frozen=True, slots=True)
class SpeedControllerConfig:
    """Configuration for the proportional speed controller."""

    target_speed: float = 12.0
    proportional_gain: float = 1.5

    def __post_init__(self) -> None:
        for name in ("target_speed", "proportional_gain"):
            value = getattr(self, name)

            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"{name} must be a finite real number.")

            try:
                value = float(value)
            except (OverflowError, TypeError, ValueError) as error:
                raise ValueError(f"{name} must be a finite real number.") from error

            if not isfinite(value):
                raise ValueError(f"{name} must be a finite real number.")

            if name == "target_speed" and value < 0.0:
                raise ValueError("target_speed cannot be negative.")

            if name == "proportional_gain" and value <= 0.0:
                raise ValueError("proportional_gain must be positive.")

            object.__setattr__(self, name, value)


class SpeedController:
    """Calculate throttle and brake commands using proportional control."""

    __slots__ = ("_vehicle_config", "_config")

    def __init__(
        self,
        vehicle_config: VehicleConfig | None = None,
        config: SpeedControllerConfig | None = None,
    ) -> None:
        if vehicle_config is None:
            vehicle_config = VehicleConfig()
        elif not isinstance(vehicle_config, VehicleConfig):
            raise TypeError("vehicle_config must be a VehicleConfig instance.")

        if config is None:
            config = SpeedControllerConfig()
        elif not isinstance(config, SpeedControllerConfig):
            raise TypeError("config must be a SpeedControllerConfig instance.")

        if config.target_speed > vehicle_config.max_speed:
            raise ValueError("target_speed cannot exceed vehicle_config.max_speed.")

        self._vehicle_config = vehicle_config
        self._config = config

    @property
    def config(self) -> SpeedControllerConfig:
        """Return the immutable controller configuration."""
        return self._config

    def compute_control(self, current_speed: float) -> tuple[float, float]:
        """Return normalized throttle and brake commands.

        Args:
            current_speed: Current vehicle speed in metres per second.

        Returns:
            A tuple containing (throttle, brake), both in [0, 1].
        """

        if isinstance(current_speed, bool) or not isinstance(current_speed, Real):
            raise ValueError("current_speed must be a finite non-negative number.")

        try:
            current_speed = float(current_speed)
        except (OverflowError, TypeError, ValueError) as error:
            raise ValueError("current_speed must be a finite non-negative number.") from error

        if not isfinite(current_speed) or current_speed < 0.0:
            raise ValueError("current_speed must be a finite non-negative number.")

        speed_error = self._config.target_speed - current_speed

        desired_acceleration = self._config.proportional_gain * speed_error

        # Respect the physical acceleration and braking limits.
        desired_acceleration = max(
            -self._vehicle_config.max_braking,
            min(
                desired_acceleration,
                self._vehicle_config.max_acceleration,
            ),
        )

        if desired_acceleration > 0.0:
            throttle = desired_acceleration / self._vehicle_config.max_acceleration
            brake = 0.0

        elif desired_acceleration < 0.0:
            throttle = 0.0
            brake = -desired_acceleration / self._vehicle_config.max_braking

        else:
            throttle = 0.0
            brake = 0.0

        return throttle, brake
