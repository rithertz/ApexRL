"""Tests for the ApexRL speed controller."""

import pytest

from apexrl.agents import SpeedController, SpeedControllerConfig
from apexrl.vehicle.vehicle_config import VehicleConfig


@pytest.fixture
def controller():
    return SpeedController()


def test_controller_uses_default_configuration(controller):
    assert controller.config.target_speed == 12.0
    assert controller.config.proportional_gain == 1.5


def test_controller_accepts_custom_configuration():
    controller = SpeedController(
        config=SpeedControllerConfig(
            target_speed=15.0,
            proportional_gain=2.0,
        )
    )

    assert controller.config.target_speed == 15.0
    assert controller.config.proportional_gain == 2.0


def test_controller_accelerates_below_target_speed(controller):
    throttle, brake = controller.compute_control(5.0)

    assert throttle > 0.0
    assert brake == 0.0


def test_controller_brakes_above_target_speed(controller):
    throttle, brake = controller.compute_control(18.0)

    assert throttle == 0.0
    assert brake > 0.0


def test_controller_applies_no_input_at_target_speed(controller):
    throttle, brake = controller.compute_control(12.0)

    assert throttle == 0.0
    assert brake == 0.0


def test_controller_limits_maximum_throttle(controller):
    throttle, brake = controller.compute_control(0.0)

    assert throttle == pytest.approx(1.0)
    assert brake == 0.0


def test_controller_limits_maximum_braking(controller):
    throttle, brake = controller.compute_control(25.0)

    assert throttle == 0.0
    assert brake == pytest.approx(1.0)


def test_controller_never_applies_throttle_and_brake_together(controller):
    for speed in (0.0, 5.0, 12.0, 18.0, 25.0):
        throttle, brake = controller.compute_control(speed)

        assert not (throttle > 0.0 and brake > 0.0)


def test_controller_outputs_are_normalized(controller):
    for speed in (0.0, 5.0, 12.0, 18.0, 25.0):
        throttle, brake = controller.compute_control(speed)

        assert 0.0 <= throttle <= 1.0
        assert 0.0 <= brake <= 1.0


def test_controller_rejects_target_above_vehicle_max_speed():
    config = SpeedControllerConfig(target_speed=30.0)

    with pytest.raises(ValueError, match="max_speed"):
        SpeedController(config=config)


def test_controller_rejects_negative_target_speed():
    with pytest.raises(ValueError):
        SpeedControllerConfig(target_speed=-1.0)


def test_controller_rejects_invalid_proportional_gain():
    for gain in (0.0, -1.0, float("inf"), float("nan"), True):
        with pytest.raises(ValueError):
            SpeedControllerConfig(proportional_gain=gain)


def test_controller_rejects_invalid_current_speed(controller):
    for speed in (-1.0, float("inf"), float("nan"), True, "10"):
        with pytest.raises(ValueError):
            controller.compute_control(speed)


def test_controller_rejects_invalid_vehicle_configuration():
    with pytest.raises(TypeError):
        SpeedController(vehicle_config="invalid")


def test_controller_rejects_invalid_controller_configuration():
    with pytest.raises(TypeError):
        SpeedController(config="invalid")


def test_custom_vehicle_limits_are_respected():
    vehicle_config = VehicleConfig(
        max_acceleration=4.0,
        max_braking=8.0,
    )

    controller = SpeedController(
        vehicle_config=vehicle_config,
        config=SpeedControllerConfig(
            target_speed=20.0,
            proportional_gain=2.0,
        ),
    )

    throttle, brake = controller.compute_control(0.0)

    assert throttle == pytest.approx(1.0)
    assert brake == 0.0
