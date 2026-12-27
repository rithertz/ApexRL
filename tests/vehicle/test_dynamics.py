"""Tests for the ApexRL kinematic bicycle dynamics."""

from math import pi, radians

import pytest

from apexrl.vehicle.dynamics import (
    VehicleControl,
    VehicleState,
    normalize_angle,
    step_dynamics,
)
from apexrl.vehicle.vehicle_config import VehicleConfig


@pytest.fixture
def config() -> VehicleConfig:
    """Provide the default vehicle configuration."""
    return VehicleConfig()


def test_vehicle_state_defaults(config):
    state = VehicleState()

    assert state.x == 0.0
    assert state.y == 0.0
    assert state.heading == 0.0
    assert state.speed == 0.0
    assert state.steering_angle == 0.0


def test_straight_line_movement(config):
    state = VehicleState(speed=10.0)

    next_state = step_dynamics(state, VehicleControl(), config)

    assert next_state.x == pytest.approx(10.0 * config.dt)
    assert next_state.y == pytest.approx(0.0)
    assert next_state.heading == pytest.approx(0.0)


def test_movement_with_heading_90_degrees(config):
    state = VehicleState(heading=pi / 2.0, speed=10.0)

    next_state = step_dynamics(state, VehicleControl(), config)

    assert next_state.x == pytest.approx(0.0, abs=1e-12)
    assert next_state.y == pytest.approx(10.0 * config.dt)


def test_positive_steering_produces_positive_turn(config):
    state = VehicleState(speed=10.0, steering_angle=radians(10.0))

    next_state = step_dynamics(state, VehicleControl(steering=1.0), config)

    assert next_state.heading > state.heading


def test_negative_steering_produces_negative_turn(config):
    state = VehicleState(speed=10.0, steering_angle=radians(-10.0))

    next_state = step_dynamics(state, VehicleControl(steering=-1.0), config)

    assert next_state.heading < state.heading


def test_stationary_vehicle_does_not_change_position_or_heading(config):
    state = VehicleState(speed=0.0, steering_angle=radians(15.0))

    next_state = step_dynamics(state, VehicleControl(), config)

    assert next_state.x == pytest.approx(state.x)
    assert next_state.y == pytest.approx(state.y)
    assert next_state.heading == pytest.approx(state.heading)


def test_throttle_increases_speed(config):
    state = VehicleState(speed=10.0)

    next_state = step_dynamics(state, VehicleControl(throttle=1.0), config)

    expected_speed = 10.0 + config.max_acceleration * config.dt
    assert next_state.speed == pytest.approx(expected_speed)


def test_braking_decreases_speed(config):
    state = VehicleState(speed=10.0)

    next_state = step_dynamics(state, VehicleControl(brake=1.0), config)

    expected_speed = 10.0 - config.max_braking * config.dt
    assert next_state.speed == pytest.approx(expected_speed)


def test_speed_cannot_exceed_maximum(config):
    state = VehicleState(speed=24.99)

    next_state = step_dynamics(state, VehicleControl(throttle=1.0), config)

    assert next_state.speed == pytest.approx(config.max_speed)


def test_speed_cannot_become_negative(config):
    state = VehicleState(speed=0.01)

    next_state = step_dynamics(state, VehicleControl(brake=1.0), config)

    assert next_state.speed == 0.0


def test_steering_rate_is_limited(config):
    state = VehicleState()

    next_state = step_dynamics(state, VehicleControl(steering=1.0), config)

    assert next_state.steering_angle == pytest.approx(radians(2.0))


def test_steering_angle_cannot_exceed_maximum(config):
    state = VehicleState()

    for _ in range(30):
        state = step_dynamics(state, VehicleControl(steering=1.0), config)

    assert state.steering_angle == pytest.approx(config.max_steering_angle)


def test_control_inputs_are_clamped(config):
    state = VehicleState(speed=10.0)

    next_state = step_dynamics(
        state,
        VehicleControl(steering=2.0, throttle=2.0, brake=-1.0),
        config,
    )

    assert next_state.steering_angle == pytest.approx(radians(2.0))
    assert next_state.speed == pytest.approx(10.0 + config.max_acceleration * config.dt)


def test_heading_is_normalized(config):
    state = VehicleState(
        heading=pi - 0.01,
        speed=10.0,
        steering_angle=radians(30.0),
    )

    next_state = step_dynamics(state, VehicleControl(steering=1.0), config)

    assert -pi <= next_state.heading < pi
    assert next_state.heading < 0.0


def test_normalize_angle():
    assert normalize_angle(0.0) == pytest.approx(0.0)
    assert normalize_angle(2.0 * pi) == pytest.approx(0.0)
    assert normalize_angle(3.0 * pi) == pytest.approx(-pi)
    assert normalize_angle(-3.0 * pi) == pytest.approx(-pi)


def test_original_state_is_not_modified(config):
    state = VehicleState(speed=10.0)
    original_state = state

    next_state = step_dynamics(state, VehicleControl(throttle=1.0), config)

    assert state is original_state
    assert state.speed == 10.0
    assert next_state.speed > state.speed


@pytest.mark.parametrize(
    "invalid_speed",
    [-1.0, float("nan"), float("inf")],
)
def test_invalid_vehicle_speed_is_rejected(invalid_speed):
    with pytest.raises(ValueError):
        VehicleState(speed=invalid_speed)


@pytest.mark.parametrize(
    "invalid_control",
    [float("nan"), float("inf"), float("-inf")],
)
def test_non_finite_control_is_rejected(invalid_control):
    with pytest.raises(ValueError):
        VehicleControl(steering=invalid_control)


def test_dynamics_are_deterministic(config):
    state = VehicleState(speed=12.0)
    control = VehicleControl(
        steering=0.5,
        throttle=0.7,
        brake=0.0,
    )

    result_a = step_dynamics(state, control, config)
    result_b = step_dynamics(state, control, config)

    assert result_a == result_b
