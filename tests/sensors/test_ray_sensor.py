"""Integration tests for complete ApexRL ray sensor measurements."""

from dataclasses import FrozenInstanceError
from math import pi

import pytest

from apexrl.sensors import RaySensor, RaySensorConfig
from apexrl.track import Point2D, Track
from apexrl.vehicle import VehicleState


@pytest.fixture
def square_track():
    return Track.from_centerline(
        (
            Point2D(0.0, 0.0),
            Point2D(20.0, 0.0),
            Point2D(20.0, 20.0),
            Point2D(0.0, 20.0),
        ),
        width=10.0,
        name="Sensor test square",
    )


def test_default_measurement_returns_seven_ordered_readings(square_track):
    sensor = RaySensor()
    readings = sensor.measure(square_track, VehicleState(x=10.0, y=10.0))

    assert len(readings) == 7
    assert tuple(reading.relative_angle for reading in readings) == sensor.config.ray_angles
    assert all(reading.origin == Point2D(10.0, 10.0) for reading in readings)
    assert all(reading.distance <= sensor.config.max_range for reading in readings)


def test_forward_ray_hits_nearest_boundary(square_track):
    sensor = RaySensor(RaySensorConfig(ray_angles=(0.0,)))

    (reading,) = sensor.measure(square_track, VehicleState(x=10.0, y=10.0))

    assert reading.hit
    assert reading.distance == pytest.approx(5.0)
    assert reading.hit_details is not None
    assert reading.hit_details.boundary == "left"
    assert reading.hit_details.point.x == pytest.approx(15.0)
    assert reading.hit_details.point.y == pytest.approx(10.0)


def test_sensor_origin_offset_is_applied_along_vehicle_heading(square_track):
    sensor = RaySensor(RaySensorConfig(ray_angles=(0.0,), origin_offset=2.0))

    (reading,) = sensor.measure(
        square_track,
        VehicleState(x=10.0, y=10.0, heading=pi / 2),
    )

    assert reading.origin.x == pytest.approx(10.0)
    assert reading.origin.y == pytest.approx(12.0)
    assert reading.direction.x == pytest.approx(0.0, abs=1e-12)
    assert reading.direction.y == pytest.approx(1.0)


def test_heading_rotates_relative_ray_direction(square_track):
    sensor = RaySensor(RaySensorConfig(ray_angles=(0.0,)))

    (reading,) = sensor.measure(
        square_track,
        VehicleState(x=10.0, y=10.0, heading=pi / 2),
    )

    assert reading.direction.x == pytest.approx(0.0, abs=1e-12)
    assert reading.direction.y == pytest.approx(1.0)


def test_no_hit_uses_max_range_and_no_metadata(square_track):
    sensor = RaySensor(RaySensorConfig(ray_angles=(0.0,), max_range=2.0))

    (reading,) = sensor.measure(square_track, VehicleState(x=10.0, y=10.0))

    assert not reading.hit
    assert reading.distance == 2.0
    assert reading.hit_details is None


def test_sensor_can_measure_the_right_boundary(square_track):
    # RaySensorConfig requires one forward-facing ray in every configuration.
    sensor = RaySensor(RaySensorConfig(ray_angles=(0.0, -pi / 2)))

    readings = sensor.measure(square_track, VehicleState(x=10.0, y=0.0))
    reading = readings[1]

    assert reading.hit
    assert reading.hit_details is not None
    assert reading.hit_details.boundary == "right"
    assert reading.distance == pytest.approx(5.0)


def test_measurement_includes_closing_boundary_segments(square_track):
    # Keep the required forward ray and inspect the rear-facing ray.
    sensor = RaySensor(RaySensorConfig(ray_angles=(0.0, pi)))

    readings = sensor.measure(square_track, VehicleState(x=10.0, y=10.0))
    reading = readings[1]

    assert reading.hit
    assert reading.hit_details is not None
    assert reading.hit_details.boundary == "left"
    assert reading.hit_details.segment_index == len(square_track.left_boundary) - 1


def test_equal_inputs_produce_identical_measurements(square_track):
    sensor = RaySensor()
    state = VehicleState(x=10.0, y=10.0, heading=0.25)

    assert sensor.measure(square_track, state) == sensor.measure(square_track, state)


def test_measurement_results_are_immutable(square_track):
    readings = RaySensor().measure(square_track, VehicleState(x=10.0, y=10.0))

    with pytest.raises(FrozenInstanceError):
        readings[0].distance = 0.0


@pytest.mark.parametrize("track", [None, object()])
def test_measure_rejects_invalid_track_type(track):
    with pytest.raises(TypeError, match="Track"):
        RaySensor().measure(track, VehicleState())


@pytest.mark.parametrize("state", [None, object()])
def test_measure_rejects_invalid_vehicle_state_type(state):
    with pytest.raises(TypeError, match="VehicleState"):
        RaySensor().measure(
            Track.from_centerline((Point2D(0, 0), Point2D(20, 0), Point2D(20, 20), Point2D(0, 20))),
            state,
        )


def test_sensor_rejects_invalid_configuration_type():
    with pytest.raises(TypeError, match="RaySensorConfig"):
        RaySensor(object())


def test_sensor_instances_keep_independent_configuration(square_track):
    short = RaySensor(RaySensorConfig(ray_angles=(0.0,), max_range=2.0))
    long = RaySensor(RaySensorConfig(ray_angles=(0.0,), max_range=10.0))
    state = VehicleState(x=10.0, y=10.0)

    assert short.measure(square_track, state)[0].distance == 2.0
    assert long.measure(square_track, state)[0].distance == pytest.approx(5.0)


def test_hit_exactly_at_maximum_range_is_still_a_hit(square_track):
    sensor = RaySensor(RaySensorConfig(ray_angles=(0.0,), max_range=5.0))

    (reading,) = sensor.measure(square_track, VehicleState(x=10.0, y=10.0))

    assert reading.hit
    assert reading.distance == pytest.approx(5.0)
