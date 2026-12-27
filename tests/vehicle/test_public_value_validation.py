"""Regression tests for public numeric value-object validation."""

import pytest

from apexrl.track import Point2D, TrackProjection
from apexrl.vehicle import VehicleConfig, VehicleControl, VehicleState


@pytest.mark.parametrize("value", [True, "1", float("nan"), float("inf"), 10**1000])
def test_vehicle_state_rejects_non_real_or_non_finite_values(value):
    with pytest.raises(ValueError):
        VehicleState(x=value)


@pytest.mark.parametrize("value", [True, "1", float("nan"), float("inf"), 10**1000])
def test_vehicle_control_rejects_non_real_or_non_finite_values(value):
    with pytest.raises(ValueError):
        VehicleControl(steering=value)


@pytest.mark.parametrize(
    "field",
    [
        "wheelbase",
        "max_steering_angle",
        "max_steering_rate",
        "max_speed",
        "max_acceleration",
        "max_braking",
        "physics_hz",
    ],
)
@pytest.mark.parametrize("value", [True, "1", float("nan"), float("inf"), 0, -1, 10**1000])
def test_vehicle_config_rejects_invalid_numeric_parameters(field, value):
    with pytest.raises(ValueError):
        VehicleConfig(**{field: value})


def test_vehicle_config_normalises_integer_values_to_float():
    config = VehicleConfig(wheelbase=3)
    assert config.wheelbase == 3.0
    assert isinstance(config.wheelbase, float)


def test_track_projection_rejects_invalid_indices_and_values():
    valid = {
        "segment_index": 0,
        "segment_parameter": 0.5,
        "point": Point2D(1.0, 0.0),
        "along_track_distance": 1.0,
        "lateral_offset": 0.0,
        "distance": 0.0,
        "heading": 0.0,
    }
    for invalid in (True, -1, 1.5, "0"):
        with pytest.raises(ValueError):
            TrackProjection(**{**valid, "segment_index": invalid})
    for field, invalid in (
        ("segment_parameter", float("nan")),
        ("segment_parameter", 1.1),
        ("along_track_distance", -1.0),
        ("lateral_offset", float("inf")),
        ("distance", -1.0),
        ("heading", True),
    ):
        with pytest.raises(ValueError):
            TrackProjection(**{**valid, field: invalid})
