"""Tests for ApexRL ray sensor configuration."""

from dataclasses import FrozenInstanceError
from math import pi, radians

import pytest

from apexrl.sensors import RaySensorConfig


def test_default_configuration():
    config = RaySensorConfig()

    assert config.ray_angles == (
        radians(-90.0),
        radians(-60.0),
        radians(-30.0),
        0.0,
        radians(30.0),
        radians(60.0),
        radians(90.0),
    )
    assert config.max_range == 30.0
    assert config.origin_offset == 0.0
    assert config.tolerance == 1e-9


def test_custom_configuration():
    angles = (-pi / 3, 0.0, pi / 3)

    config = RaySensorConfig(
        ray_angles=angles,
        max_range=45.0,
        origin_offset=1.25,
        tolerance=1e-8,
    )

    assert config.ray_angles == angles
    assert config.max_range == 45.0
    assert config.origin_offset == 1.25
    assert config.tolerance == 1e-8


def test_custom_angle_order_is_preserved():
    angles = (pi / 2, 0.0, -pi / 2)

    config = RaySensorConfig(ray_angles=angles)

    assert config.ray_angles == angles


def test_angle_list_is_converted_to_immutable_tuple():
    angles = [-pi / 4, 0.0, pi / 4]

    config = RaySensorConfig(ray_angles=angles)
    angles.append(pi / 2)

    assert isinstance(config.ray_angles, tuple)
    assert len(config.ray_angles) == 3


def test_integer_angles_are_normalised_to_floats():
    config = RaySensorConfig(ray_angles=(-1, 0, 1))

    assert config.ray_angles == (-1.0, 0.0, 1.0)
    assert all(isinstance(angle, float) for angle in config.ray_angles)


@pytest.mark.parametrize(
    "angles",
    [
        (),
        [],
        None,
        "",
        "0",
    ],
)
def test_invalid_angle_collections_are_rejected(angles):
    with pytest.raises(ValueError):
        RaySensorConfig(ray_angles=angles)


@pytest.mark.parametrize(
    "angles",
    [
        (0.0, 0.0),
        (-pi, 0.0, pi),
        (0.0, pi / 2, pi / 2),
    ],
)
def test_duplicate_ray_directions_are_rejected(angles):
    with pytest.raises(ValueError, match="duplicate"):
        RaySensorConfig(ray_angles=angles)


@pytest.mark.parametrize(
    "angles",
    [
        (-pi / 2, pi / 2),
        (-pi, -pi / 2),
        (pi / 2, pi),
    ],
)
def test_configuration_requires_exactly_one_forward_ray(angles):
    with pytest.raises(ValueError, match="forward-facing"):
        RaySensorConfig(ray_angles=angles)


@pytest.mark.parametrize(
    "invalid_angle",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        "invalid",
        10**1000,
        -pi - 0.01,
        pi + 0.01,
    ],
)
def test_invalid_angles_are_rejected(invalid_angle):
    with pytest.raises(ValueError):
        RaySensorConfig(ray_angles=(invalid_angle, 0.0))


@pytest.mark.parametrize(
    "parameter",
    ["max_range", "tolerance"],
)
@pytest.mark.parametrize(
    "invalid_value",
    [
        0.0,
        -1.0,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        "invalid",
        10**1000,
    ],
)
def test_positive_parameters_reject_invalid_values(parameter, invalid_value):
    with pytest.raises(ValueError):
        RaySensorConfig(**{parameter: invalid_value})


@pytest.mark.parametrize(
    "invalid_offset",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        "invalid",
        10**1000,
    ],
)
def test_invalid_origin_offsets_are_rejected(invalid_offset):
    with pytest.raises(ValueError):
        RaySensorConfig(origin_offset=invalid_offset)


def test_negative_origin_offset_is_valid():
    config = RaySensorConfig(origin_offset=-1.5)

    assert config.origin_offset == -1.5


def test_tolerance_must_be_smaller_than_max_range():
    with pytest.raises(ValueError, match="smaller than max_range"):
        RaySensorConfig(max_range=1.0, tolerance=1.0)


def test_configuration_is_immutable():
    config = RaySensorConfig()

    with pytest.raises(FrozenInstanceError):
        config.max_range = 50.0


def test_configuration_uses_independent_angle_tuple():
    source = [-1.0, 0.0, 1.0]

    first = RaySensorConfig(ray_angles=source)
    second = RaySensorConfig()

    source[0] = -2.0

    assert first.ray_angles == (-1.0, 0.0, 1.0)
    assert second.ray_angles == RaySensorConfig().ray_angles
