"""Unit tests for Gymnasium observation construction."""

from math import pi

import numpy as np
import pytest

from apexrl.core.simulator import RacingSimulator
from apexrl.environment.observations import build_observation
from apexrl.sensors.ray_sensor_config import RaySensorConfig
from apexrl.track import create_oval_track
from apexrl.vehicle.vehicle_config import VehicleConfig


@pytest.fixture
def observation_context():
    """Create a real simulator snapshot and its associated configurations."""
    track = create_oval_track()
    vehicle_config = VehicleConfig()
    sensor_config = RaySensorConfig()

    simulator = RacingSimulator(
        track=track,
        vehicle_config=vehicle_config,
        sensor_config=sensor_config,
    )
    snapshot = simulator.reset()

    return snapshot, track, vehicle_config, sensor_config


def test_observation_has_expected_shape_and_dtype(observation_context):
    snapshot, track, vehicle_config, sensor_config = observation_context

    observation = build_observation(
        snapshot,
        track,
        vehicle_config,
        sensor_config,
    )

    assert observation.shape == (6 + len(sensor_config.ray_angles),)
    assert observation.dtype == np.float32


def test_observation_values_are_finite_and_within_bounds(observation_context):
    snapshot, track, vehicle_config, sensor_config = observation_context

    observation = build_observation(
        snapshot,
        track,
        vehicle_config,
        sensor_config,
    )

    assert np.all(np.isfinite(observation))
    assert np.all(observation >= -1.0)
    assert np.all(observation <= 1.0)


def test_default_initial_observation_has_expected_vehicle_features(
    observation_context,
):
    snapshot, track, vehicle_config, sensor_config = observation_context

    observation = build_observation(
        snapshot,
        track,
        vehicle_config,
        sensor_config,
    )

    # Initial vehicle speed and steering are both zero.
    assert observation[0] == pytest.approx(0.0)
    assert observation[1] == pytest.approx(0.0)

    # The vehicle starts on the centreline and faces along the track.
    assert observation[2] == pytest.approx(0.0, abs=1e-6)
    assert observation[3] == pytest.approx(1.0, abs=1e-6)
    assert observation[4] == pytest.approx(0.0, abs=1e-6)

    # No progress has occurred at reset.
    assert observation[5] == pytest.approx(0.0)


def test_custom_sensor_count_changes_observation_shape():
    track = create_oval_track()
    vehicle_config = VehicleConfig()

    sensor_config = RaySensorConfig(
        ray_angles=(0.0, pi / 2, -pi / 2),
    )

    simulator = RacingSimulator(
        track=track,
        vehicle_config=vehicle_config,
        sensor_config=sensor_config,
    )
    snapshot = simulator.reset()

    observation = build_observation(
        snapshot,
        track,
        vehicle_config,
        sensor_config,
    )

    assert len(snapshot.sensor_readings) == 3
    assert observation.shape == (9,)


def test_no_hit_sensor_readings_normalize_to_one():
    track = create_oval_track()
    vehicle_config = VehicleConfig()

    # A one-metre range is shorter than the distance to the track boundary
    # from the default starting position.
    sensor_config = RaySensorConfig(max_range=1.0)

    simulator = RacingSimulator(
        track=track,
        vehicle_config=vehicle_config,
        sensor_config=sensor_config,
    )
    snapshot = simulator.reset()

    assert all(not reading.hit for reading in snapshot.sensor_readings)

    observation = build_observation(
        snapshot,
        track,
        vehicle_config,
        sensor_config,
    )

    sensor_features = observation[6:]

    assert np.allclose(sensor_features, 1.0)
