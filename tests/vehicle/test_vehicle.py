"""Tests for the ApexRL Vehicle class."""

import pytest

from apexrl.vehicle.dynamics import VehicleControl, VehicleState
from apexrl.vehicle.vehicle import Vehicle
from apexrl.vehicle.vehicle_config import VehicleConfig


def test_vehicle_initializes_with_default_values():
    vehicle = Vehicle()

    assert vehicle.state == VehicleState()
    assert vehicle.config == VehicleConfig()


def test_vehicle_accepts_custom_configuration():
    config = VehicleConfig(max_speed=20.0)

    vehicle = Vehicle(config=config)

    assert vehicle.config is config


def test_vehicle_accepts_custom_initial_state():
    initial_state = VehicleState(x=5.0, y=3.0, speed=10.0)

    vehicle = Vehicle(initial_state=initial_state)

    assert vehicle.state is initial_state


def test_update_changes_vehicle_state():
    vehicle = Vehicle()

    next_state = vehicle.update(VehicleControl(throttle=1.0))

    assert next_state.speed > 0.0
    assert vehicle.state == next_state


def test_update_returns_new_state():
    vehicle = Vehicle()
    old_state = vehicle.state

    next_state = vehicle.update(VehicleControl(throttle=1.0))

    assert next_state is vehicle.state
    assert next_state is not old_state
    assert old_state.speed == 0.0


def test_update_advances_one_physics_timestep():
    config = VehicleConfig()
    vehicle = Vehicle(
        config=config,
        initial_state=VehicleState(speed=10.0),
    )

    next_state = vehicle.update(VehicleControl())

    assert next_state.x == pytest.approx(10.0 * config.dt)


def test_reset_returns_vehicle_to_default_state():
    vehicle = Vehicle()

    vehicle.update(VehicleControl(throttle=1.0))
    reset_state = vehicle.reset()

    assert reset_state == VehicleState()
    assert vehicle.state == VehicleState()


def test_reset_accepts_custom_initial_state():
    vehicle = Vehicle()
    initial_state = VehicleState(
        x=10.0,
        y=5.0,
        heading=1.0,
        speed=8.0,
    )

    reset_state = vehicle.reset(initial_state)

    assert reset_state is initial_state
    assert vehicle.state == initial_state


def test_invalid_configuration_type_is_rejected():
    with pytest.raises(TypeError):
        Vehicle(config="invalid")


def test_invalid_initial_state_type_is_rejected():
    with pytest.raises(TypeError):
        Vehicle(initial_state="invalid")


def test_initial_speed_above_maximum_is_rejected():
    config = VehicleConfig(max_speed=20.0)

    with pytest.raises(ValueError):
        Vehicle(
            config=config,
            initial_state=VehicleState(speed=21.0),
        )


def test_initial_steering_above_maximum_is_rejected():
    config = VehicleConfig()

    with pytest.raises(ValueError):
        Vehicle(
            config=config,
            initial_state=VehicleState(steering_angle=config.max_steering_angle + 0.1),
        )


def test_invalid_control_type_is_rejected():
    vehicle = Vehicle()

    with pytest.raises(TypeError):
        vehicle.update("invalid")


def test_failed_update_does_not_change_state():
    vehicle = Vehicle(initial_state=VehicleState(speed=10.0))
    original_state = vehicle.state

    with pytest.raises(TypeError):
        vehicle.update("invalid")

    assert vehicle.state is original_state


def test_failed_reset_does_not_change_state():
    vehicle = Vehicle(
        config=VehicleConfig(max_speed=20.0),
        initial_state=VehicleState(speed=10.0),
    )
    original_state = vehicle.state

    with pytest.raises(ValueError):
        vehicle.reset(VehicleState(speed=25.0))

    assert vehicle.state is original_state


def test_vehicles_have_independent_states():
    vehicle_a = Vehicle()
    vehicle_b = Vehicle()

    vehicle_a.update(VehicleControl(throttle=1.0))

    assert vehicle_a.state.speed > 0.0
    assert vehicle_b.state.speed == 0.0


def test_vehicles_can_have_different_configurations():
    config_a = VehicleConfig(max_speed=20.0)
    config_b = VehicleConfig(max_speed=30.0)

    vehicle_a = Vehicle(config=config_a)
    vehicle_b = Vehicle(config=config_b)

    assert vehicle_a.config.max_speed == 20.0
    assert vehicle_b.config.max_speed == 30.0


def test_reset_does_not_change_configuration():
    config = VehicleConfig(max_speed=20.0)
    vehicle = Vehicle(config=config)

    vehicle.update(VehicleControl(throttle=1.0))
    vehicle.reset()

    assert vehicle.config is config
    assert vehicle.config.max_speed == 20.0
