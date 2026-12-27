"""Tests for ApexRL track configuration."""

from dataclasses import FrozenInstanceError

import pytest

from apexrl.track.track_config import TrackConfig


def test_default_track_configuration():
    config = TrackConfig()

    assert config.track_width == 10.0
    assert config.min_segment_length == 0.05
    assert config.geometry_tolerance == 1e-9
    assert config.max_miter_ratio == 4.0


def test_custom_track_configuration():
    config = TrackConfig(
        track_width=12.0,
        min_segment_length=0.1,
        geometry_tolerance=1e-8,
        max_miter_ratio=5.0,
    )

    assert config.track_width == 12.0
    assert config.min_segment_length == 0.1
    assert config.geometry_tolerance == 1e-8
    assert config.max_miter_ratio == 5.0


@pytest.mark.parametrize(
    "parameter",
    [
        "track_width",
        "min_segment_length",
        "geometry_tolerance",
        "max_miter_ratio",
    ],
)
@pytest.mark.parametrize(
    "invalid_value",
    [0.0, -1.0, float("nan"), float("inf"), True, "invalid"],
)
def test_invalid_positive_parameters_are_rejected(
    parameter,
    invalid_value,
):
    with pytest.raises(ValueError):
        TrackConfig(**{parameter: invalid_value})


def test_geometry_tolerance_must_be_smaller_than_min_segment_length():
    with pytest.raises(ValueError):
        TrackConfig(
            min_segment_length=0.01,
            geometry_tolerance=0.01,
        )


def test_miter_ratio_must_be_at_least_one():
    with pytest.raises(ValueError):
        TrackConfig(max_miter_ratio=0.5)


def test_configuration_is_immutable():
    config = TrackConfig()

    with pytest.raises(FrozenInstanceError):
        config.track_width = 15.0
