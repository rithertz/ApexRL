"""Tests for ApexRL progress-tracker configuration."""

from dataclasses import FrozenInstanceError

import pytest

from apexrl.track import ProgressConfig


def test_default_progress_configuration():
    config = ProgressConfig()

    assert config.max_speed == 40.0
    assert config.movement_tolerance == 0.25
    assert config.distance_weight == 1.0
    assert config.ambiguity_score_margin == 0.25
    assert config.ambiguity_progress_separation == 2.0
    assert config.direction_epsilon == 0.02


def test_custom_progress_configuration():
    config = ProgressConfig(
        max_speed=35.0,
        movement_tolerance=0.5,
        distance_weight=0.4,
        ambiguity_score_margin=0.3,
        ambiguity_progress_separation=3.0,
        direction_epsilon=0.05,
    )

    assert config.max_speed == 35.0
    assert config.movement_tolerance == 0.5
    assert config.distance_weight == 0.4
    assert config.ambiguity_score_margin == 0.3
    assert config.ambiguity_progress_separation == 3.0
    assert config.direction_epsilon == 0.05


@pytest.mark.parametrize(
    "parameter",
    [
        "max_speed",
        "movement_tolerance",
        "ambiguity_score_margin",
        "ambiguity_progress_separation",
        "direction_epsilon",
    ],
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
        ProgressConfig(**{parameter: invalid_value})


@pytest.mark.parametrize(
    "invalid_value",
    [
        -1.0,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        "invalid",
        10**1000,
    ],
)
def test_distance_weight_rejects_invalid_values(invalid_value):
    with pytest.raises(ValueError):
        ProgressConfig(distance_weight=invalid_value)


def test_distance_weight_accepts_zero():
    config = ProgressConfig(distance_weight=0.0)

    assert config.distance_weight == 0.0


def test_distance_weight_accepts_positive_integer():
    config = ProgressConfig(distance_weight=2)

    assert config.distance_weight == 2


def test_configuration_is_immutable():
    config = ProgressConfig()

    with pytest.raises(FrozenInstanceError):
        config.max_speed = 50.0
