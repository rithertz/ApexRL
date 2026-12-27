"""Pure kinematic bicycle model calculations for ApexRL."""

from dataclasses import dataclass
from math import cos, isfinite, pi, sin, tan

from apexrl.vehicle.vehicle_config import VehicleConfig


@dataclass(frozen=True, slots=True)
class VehicleState:
    """Complete physical state of the vehicle."""

    x: float = 0.0
    y: float = 0.0
    heading: float = 0.0
    speed: float = 0.0
    steering_angle: float = 0.0

    def __post_init__(self) -> None:
        """Ensure that all state values are finite."""

        values = {
            "x": self.x,
            "y": self.y,
            "heading": self.heading,
            "speed": self.speed,
            "steering_angle": self.steering_angle,
        }

        for name, value in values.items():
            if isinstance(value, bool) or not isfinite(value):
                raise ValueError(f"{name} must be a finite number, got {value}")

        if self.speed < 0:
            raise ValueError("Vehicle speed cannot be negative.")


@dataclass(frozen=True, slots=True)
class VehicleControl:
    """Normalised continuous control inputs."""

    steering: float = 0.0
    throttle: float = 0.0
    brake: float = 0.0

    def __post_init__(self) -> None:
        """Ensure that all control inputs are finite."""

        values = {
            "steering": self.steering,
            "throttle": self.throttle,
            "brake": self.brake,
        }

        for name, value in values.items():
            if isinstance(value, bool) or not isfinite(value):
                raise ValueError(f"{name} must be a finite number, got {value}")


def clamp(value: float, minimum: float, maximum: float) -> float:
    """Restrict a value to the specified inclusive range."""

    return max(minimum, min(value, maximum))


def normalize_angle(angle: float) -> float:
    """Normalise an angle to the interval [-pi, pi)."""

    return (angle + pi) % (2.0 * pi) - pi


def step_dynamics(
    state: VehicleState,
    control: VehicleControl,
    config: VehicleConfig,
) -> VehicleState:
    """Calculate the vehicle's next state using Forward Euler integration.

    The input state is never modified. A new VehicleState is returned.
    """

    dt = config.dt

    if not isfinite(dt) or dt <= 0:
        raise ValueError("Physics timestep must be finite and positive.")

    if state.speed > config.max_speed:
        raise ValueError("Vehicle speed exceeds the configured maximum.")

    if abs(state.steering_angle) > config.max_steering_angle:
        raise ValueError("Vehicle steering angle exceeds the configured maximum.")

    # 1. Clamp normalised control inputs.
    steering_input = clamp(control.steering, -1.0, 1.0)
    throttle_input = clamp(control.throttle, 0.0, 1.0)
    brake_input = clamp(control.brake, 0.0, 1.0)

    # 2. Calculate the requested steering angle.
    target_steering = steering_input * config.max_steering_angle

    # 3. Apply the steering-rate limit.
    max_steering_change = config.max_steering_rate * dt

    steering_change = clamp(
        target_steering - state.steering_angle,
        -max_steering_change,
        max_steering_change,
    )

    new_steering_angle = clamp(
        state.steering_angle + steering_change,
        -config.max_steering_angle,
        config.max_steering_angle,
    )

    # 4. Calculate longitudinal acceleration.
    acceleration = throttle_input * config.max_acceleration - brake_input * config.max_braking

    # 5. Update position using the current state.
    new_x = state.x + state.speed * cos(state.heading) * dt

    new_y = state.y + state.speed * sin(state.heading) * dt

    # 6. Update heading using current velocity and steering angle.
    heading_rate = state.speed / config.wheelbase * tan(state.steering_angle)

    new_heading = normalize_angle(state.heading + heading_rate * dt)

    # 7. Update longitudinal velocity.
    new_speed = clamp(
        state.speed + acceleration * dt,
        0.0,
        config.max_speed,
    )

    # 8. Return a new immutable state.
    return VehicleState(
        x=new_x,
        y=new_y,
        heading=new_heading,
        speed=new_speed,
        steering_angle=new_steering_angle,
    )
