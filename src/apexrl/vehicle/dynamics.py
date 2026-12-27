"""Pure kinematic bicycle model calculations for ApexRL."""

from dataclasses import dataclass
from math import cos, isfinite, pi, sin, tan
from numbers import Real

from apexrl.vehicle.vehicle_config import VehicleConfig


def _finite_float(value: object, name: str) -> float:
    """Validate a finite real scalar and return its float representation."""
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
class VehicleState:
    """Complete physical state of the vehicle."""

    x: float = 0.0
    y: float = 0.0
    heading: float = 0.0
    speed: float = 0.0
    steering_angle: float = 0.0

    def __post_init__(self) -> None:
        for name in ("x", "y", "heading", "speed", "steering_angle"):
            object.__setattr__(self, name, _finite_float(getattr(self, name), name))
        if self.speed < 0.0:
            raise ValueError("Vehicle speed cannot be negative.")


@dataclass(frozen=True, slots=True)
class VehicleControl:
    """Normalised continuous control inputs."""

    steering: float = 0.0
    throttle: float = 0.0
    brake: float = 0.0

    def __post_init__(self) -> None:
        for name in ("steering", "throttle", "brake"):
            object.__setattr__(self, name, _finite_float(getattr(self, name), name))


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
    """Calculate the next state using explicit Forward Euler integration."""
    if not isinstance(state, VehicleState):
        raise TypeError("state must be a VehicleState instance.")
    if not isinstance(control, VehicleControl):
        raise TypeError("control must be a VehicleControl instance.")
    if not isinstance(config, VehicleConfig):
        raise TypeError("config must be a VehicleConfig instance.")

    dt = config.dt
    if not isfinite(dt) or dt <= 0.0:
        raise ValueError("Physics timestep must be finite and positive.")
    if state.speed > config.max_speed:
        raise ValueError("Vehicle speed exceeds the configured maximum.")
    if abs(state.steering_angle) > config.max_steering_angle:
        raise ValueError("Vehicle steering angle exceeds the configured maximum.")

    steering_input = clamp(control.steering, -1.0, 1.0)
    throttle_input = clamp(control.throttle, 0.0, 1.0)
    brake_input = clamp(control.brake, 0.0, 1.0)

    target_steering = steering_input * config.max_steering_angle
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

    acceleration = (
        throttle_input * config.max_acceleration
        - brake_input * config.max_braking
    )
    new_x = state.x + state.speed * cos(state.heading) * dt
    new_y = state.y + state.speed * sin(state.heading) * dt
    heading_rate = state.speed / config.wheelbase * tan(state.steering_angle)
    new_heading = normalize_angle(state.heading + heading_rate * dt)
    new_speed = clamp(
        state.speed + acceleration * dt,
        0.0,
        config.max_speed,
    )

    return VehicleState(
        x=new_x,
        y=new_y,
        heading=new_heading,
        speed=new_speed,
        steering_angle=new_steering_angle,
    )
