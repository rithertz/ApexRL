"""Integration tests for the ApexRL RacingSimulator."""

from math import pi

import pytest

from apexrl.core.simulator import RacingSimulator
from apexrl.models.simulation import TerminationReason
from apexrl.sensors.ray_sensor_config import RaySensorConfig
from apexrl.track.geometry import Point2D
from apexrl.track.progress import ProgressStatus
from apexrl.track.progress_config import ProgressConfig
from apexrl.track.track import Track
from apexrl.vehicle.dynamics import VehicleControl, VehicleState
from apexrl.vehicle.vehicle_config import VehicleConfig


@pytest.fixture
def track():
    return Track.from_centerline(
        (
            Point2D(0.0, 0.0),
            Point2D(20.0, 0.0),
            Point2D(20.0, 20.0),
            Point2D(0.0, 20.0),
        ),
        width=10.0,
        name="Simulator Test Track",
    )


@pytest.fixture
def simulator(track):
    return RacingSimulator(track)


def test_simulator_initializes_with_track(simulator, track):
    assert simulator.track is track
    assert simulator.dt == pytest.approx(1.0 / 60.0)


def test_snapshot_before_reset_raises(simulator):
    with pytest.raises(RuntimeError, match="reset"):
        _ = simulator.snapshot


def test_step_before_reset_raises(simulator):
    with pytest.raises(RuntimeError, match="initialized"):
        simulator.step(VehicleControl())


def test_default_reset_starts_at_first_centerline_point(simulator, track):
    snapshot = simulator.reset()

    assert snapshot.vehicle_state.x == pytest.approx(track.centerline[0].x)
    assert snapshot.vehicle_state.y == pytest.approx(track.centerline[0].y)
    assert snapshot.vehicle_state.speed == 0.0
    assert snapshot.vehicle_state.steering_angle == 0.0


def test_default_reset_faces_first_centerline_segment(simulator, track):
    snapshot = simulator.reset()

    start = track.centerline[0]
    following = track.centerline[1]

    expected_heading = 0.0

    if following.y != start.y or following.x != start.x:
        from math import atan2

        expected_heading = atan2(
            following.y - start.y,
            following.x - start.x,
        )

    assert snapshot.vehicle_state.heading == pytest.approx(expected_heading)


def test_reset_returns_initial_snapshot(simulator):
    snapshot = simulator.reset()

    assert snapshot.step_count == 0
    assert snapshot.elapsed_time == 0.0
    assert snapshot.on_track
    assert not snapshot.terminated
    assert snapshot.termination_reason is None
    assert snapshot.progress_state.status is ProgressStatus.INITIALIZED


def test_reset_initializes_sensor_readings(simulator):
    snapshot = simulator.reset()

    assert len(snapshot.sensor_readings) == 7
    assert all(reading.distance >= 0.0 for reading in snapshot.sensor_readings)


def test_reset_accepts_custom_initial_state(simulator):
    initial_state = VehicleState(
        x=10.0,
        y=0.0,
        heading=0.0,
        speed=5.0,
    )

    snapshot = simulator.reset(initial_state)

    assert snapshot.vehicle_state is initial_state
    assert snapshot.on_track
    assert snapshot.step_count == 0


def test_reset_rejects_invalid_initial_state_type(simulator):
    with pytest.raises(TypeError, match="VehicleState"):
        simulator.reset(object())


def test_reset_rejects_initial_position_outside_track(simulator):
    with pytest.raises(ValueError, match="drivable track"):
        simulator.reset(
            VehicleState(
                x=10.0,
                y=10.0,
            )
        )


def test_failed_reset_preserves_previous_episode(simulator):
    original = simulator.reset()

    with pytest.raises(ValueError, match="drivable track"):
        simulator.reset(
            VehicleState(
                x=10.0,
                y=10.0,
            )
        )

    assert simulator.snapshot is original


def test_step_rejects_invalid_control_type(simulator):
    simulator.reset()

    with pytest.raises(TypeError, match="VehicleControl"):
        simulator.step(object())


def test_step_advances_exactly_one_physics_timestep(simulator):
    initial_state = VehicleState(
        x=10.0,
        y=0.0,
        heading=0.0,
        speed=5.0,
    )

    simulator.reset(initial_state)

    snapshot = simulator.step(VehicleControl())

    assert snapshot.step_count == 1
    assert snapshot.elapsed_time == pytest.approx(simulator.dt)
    assert snapshot.vehicle_state.x == pytest.approx(10.0 + 5.0 * simulator.dt)
    assert snapshot.vehicle_state.y == pytest.approx(0.0)
    assert snapshot.on_track
    assert not snapshot.terminated


def test_step_updates_progress(simulator):
    simulator.reset(
        VehicleState(
            x=10.0,
            y=0.0,
            heading=0.0,
            speed=5.0,
        )
    )

    snapshot = simulator.step(VehicleControl())

    assert snapshot.progress_state.status is ProgressStatus.TRACKING
    assert snapshot.progress_state.progress_delta > 0.0


def test_step_updates_sensor_readings(simulator):
    simulator.reset()

    initial = simulator.snapshot.sensor_readings
    updated = simulator.step(VehicleControl()).sensor_readings

    assert isinstance(updated, tuple)
    assert len(updated) == len(initial)


def test_multiple_steps_increment_time_and_count(simulator):
    simulator.reset(
        VehicleState(
            x=10.0,
            y=0.0,
            heading=0.0,
            speed=5.0,
        )
    )

    first = simulator.step(VehicleControl())
    second = simulator.step(VehicleControl())
    third = simulator.step(VehicleControl())

    assert first.step_count == 1
    assert second.step_count == 2
    assert third.step_count == 3

    assert third.elapsed_time == pytest.approx(3.0 * simulator.dt)


def test_leaving_track_terminates_simulation(simulator):
    simulator.reset(
        VehicleState(
            x=10.0,
            y=4.9,
            heading=pi / 2.0,
            speed=25.0,
        )
    )

    snapshot = simulator.step(VehicleControl())

    assert not snapshot.on_track
    assert snapshot.terminated
    assert snapshot.termination_reason is TerminationReason.OFF_TRACK
    assert snapshot.step_count == 1


def test_off_track_snapshot_preserves_last_valid_progress(simulator):
    initial = simulator.reset(
        VehicleState(
            x=10.0,
            y=4.9,
            heading=pi / 2.0,
            speed=25.0,
        )
    )

    snapshot = simulator.step(VehicleControl())

    assert snapshot.progress_state == initial.progress_state


def test_terminated_simulation_cannot_be_stepped_again(simulator):
    simulator.reset(
        VehicleState(
            x=10.0,
            y=4.9,
            heading=pi / 2.0,
            speed=25.0,
        )
    )

    simulator.step(VehicleControl())

    with pytest.raises(RuntimeError, match="terminated"):
        simulator.step(VehicleControl())


def test_reset_restarts_terminated_episode(simulator):
    simulator.reset(
        VehicleState(
            x=10.0,
            y=4.9,
            heading=pi / 2.0,
            speed=25.0,
        )
    )

    simulator.step(VehicleControl())

    restarted = simulator.reset()

    assert restarted.step_count == 0
    assert restarted.elapsed_time == 0.0
    assert restarted.on_track
    assert not restarted.terminated


def test_simulator_instances_have_independent_state(track):
    first = RacingSimulator(track)
    second = RacingSimulator(track)

    first.reset(
        VehicleState(
            x=10.0,
            y=0.0,
            heading=0.0,
            speed=5.0,
        )
    )
    second.reset()

    first.step(VehicleControl())

    assert first.snapshot.step_count == 1
    assert second.snapshot.step_count == 0


def test_identical_simulators_produce_identical_results(track):
    first = RacingSimulator(track)
    second = RacingSimulator(track)

    initial_state = VehicleState(
        x=10.0,
        y=0.0,
        heading=0.0,
        speed=5.0,
    )

    first.reset(initial_state)
    second.reset(initial_state)

    controls = (
        VehicleControl(throttle=0.5),
        VehicleControl(steering=0.2, throttle=0.5),
        VehicleControl(steering=-0.1, throttle=0.3),
    )

    for control in controls:
        assert first.step(control) == second.step(control)


def test_simulator_rejects_invalid_track_type():
    with pytest.raises(TypeError, match="Track"):
        RacingSimulator(object())


def test_simulator_rejects_invalid_vehicle_configuration(track):
    with pytest.raises(TypeError, match="VehicleConfig"):
        RacingSimulator(track, vehicle_config=object())


def test_simulator_rejects_invalid_sensor_configuration(track):
    with pytest.raises(TypeError, match="RaySensorConfig"):
        RacingSimulator(track, sensor_config=object())


def test_simulator_rejects_invalid_progress_configuration(track):
    with pytest.raises(TypeError, match="ProgressConfig"):
        RacingSimulator(track, progress_config=object())


def test_progress_max_speed_must_accommodate_vehicle(track):
    with pytest.raises(ValueError, match="max_speed"):
        RacingSimulator(
            track,
            vehicle_config=VehicleConfig(max_speed=50.0),
            progress_config=ProgressConfig(max_speed=40.0),
        )


def test_custom_sensor_configuration_is_used(track):
    simulator = RacingSimulator(
        track,
        sensor_config=RaySensorConfig(
            ray_angles=(0.0,),
            max_range=15.0,
        ),
    )

    snapshot = simulator.reset()

    assert len(snapshot.sensor_readings) == 1
    assert snapshot.sensor_readings[0].distance <= 15.0
