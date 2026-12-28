"""Tests for immutable ApexRL simulation models."""

from dataclasses import FrozenInstanceError

import pytest

from apexrl.models.simulation import (
    SimulationSnapshot,
    TerminationReason,
)
from apexrl.sensors.ray_sensor import RaySensor
from apexrl.track.geometry import Point2D
from apexrl.track.progress_tracker import ProgressTracker
from apexrl.track.track import Track
from apexrl.vehicle.dynamics import VehicleState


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
        name="Snapshot Test Track",
    )


@pytest.fixture
def snapshot_components(track):
    vehicle_state = VehicleState(x=10.0, y=0.0)

    tracker = ProgressTracker(track)
    progress_state = tracker.reset(Point2D(vehicle_state.x, vehicle_state.y))

    sensor_readings = RaySensor().measure(
        track,
        vehicle_state,
    )

    return vehicle_state, progress_state, sensor_readings


@pytest.fixture
def active_snapshot(snapshot_components):
    vehicle_state, progress_state, sensor_readings = snapshot_components

    return SimulationSnapshot(
        step_count=0,
        elapsed_time=0.0,
        vehicle_state=vehicle_state,
        progress_state=progress_state,
        sensor_readings=sensor_readings,
        on_track=True,
        terminated=False,
    )


def test_active_snapshot_accepts_valid_state(active_snapshot):
    assert active_snapshot.step_count == 0
    assert active_snapshot.elapsed_time == 0.0
    assert active_snapshot.on_track
    assert not active_snapshot.terminated
    assert active_snapshot.termination_reason is None


def test_terminated_snapshot_accepts_off_track_state(snapshot_components):
    vehicle_state, progress_state, sensor_readings = snapshot_components

    snapshot = SimulationSnapshot(
        step_count=10,
        elapsed_time=10.0 / 60.0,
        vehicle_state=vehicle_state,
        progress_state=progress_state,
        sensor_readings=sensor_readings,
        on_track=False,
        terminated=True,
        termination_reason=TerminationReason.OFF_TRACK,
    )

    assert snapshot.terminated
    assert not snapshot.on_track
    assert snapshot.termination_reason is TerminationReason.OFF_TRACK


def test_snapshot_is_immutable(active_snapshot):
    with pytest.raises(FrozenInstanceError):
        active_snapshot.step_count = 10


def test_sensor_readings_are_stored_as_tuple(active_snapshot):
    assert isinstance(active_snapshot.sensor_readings, tuple)


@pytest.mark.parametrize(
    "step_count",
    [-1, 1.5, True, "1", None],
)
def test_invalid_step_count_is_rejected(active_snapshot, step_count):
    with pytest.raises(ValueError, match="step_count"):
        SimulationSnapshot(
            step_count=step_count,
            elapsed_time=active_snapshot.elapsed_time,
            vehicle_state=active_snapshot.vehicle_state,
            progress_state=active_snapshot.progress_state,
            sensor_readings=active_snapshot.sensor_readings,
            on_track=True,
            terminated=False,
        )


@pytest.mark.parametrize(
    "elapsed_time",
    [-1.0, float("nan"), float("inf"), True, "0.1", None],
)
def test_invalid_elapsed_time_is_rejected(active_snapshot, elapsed_time):
    with pytest.raises(ValueError, match="elapsed_time"):
        SimulationSnapshot(
            step_count=0,
            elapsed_time=elapsed_time,
            vehicle_state=active_snapshot.vehicle_state,
            progress_state=active_snapshot.progress_state,
            sensor_readings=active_snapshot.sensor_readings,
            on_track=True,
            terminated=False,
        )


def test_invalid_vehicle_state_type_is_rejected(active_snapshot):
    with pytest.raises(TypeError, match="vehicle_state"):
        SimulationSnapshot(
            step_count=0,
            elapsed_time=0.0,
            vehicle_state=object(),
            progress_state=active_snapshot.progress_state,
            sensor_readings=active_snapshot.sensor_readings,
            on_track=True,
            terminated=False,
        )


def test_invalid_progress_state_type_is_rejected(active_snapshot):
    with pytest.raises(TypeError, match="progress_state"):
        SimulationSnapshot(
            step_count=0,
            elapsed_time=0.0,
            vehicle_state=active_snapshot.vehicle_state,
            progress_state=object(),
            sensor_readings=active_snapshot.sensor_readings,
            on_track=True,
            terminated=False,
        )


def test_sensor_readings_must_be_tuple(active_snapshot):
    with pytest.raises(TypeError, match="tuple"):
        SimulationSnapshot(
            step_count=0,
            elapsed_time=0.0,
            vehicle_state=active_snapshot.vehicle_state,
            progress_state=active_snapshot.progress_state,
            sensor_readings=list(active_snapshot.sensor_readings),
            on_track=True,
            terminated=False,
        )


def test_sensor_readings_must_contain_range_readings(active_snapshot):
    with pytest.raises(TypeError, match="RangeReading"):
        SimulationSnapshot(
            step_count=0,
            elapsed_time=0.0,
            vehicle_state=active_snapshot.vehicle_state,
            progress_state=active_snapshot.progress_state,
            sensor_readings=(object(),),
            on_track=True,
            terminated=False,
        )


def test_terminated_snapshot_cannot_be_on_track(active_snapshot):
    with pytest.raises(ValueError, match="cannot be on track"):
        SimulationSnapshot(
            step_count=1,
            elapsed_time=0.1,
            vehicle_state=active_snapshot.vehicle_state,
            progress_state=active_snapshot.progress_state,
            sensor_readings=active_snapshot.sensor_readings,
            on_track=True,
            terminated=True,
            termination_reason=TerminationReason.OFF_TRACK,
        )


def test_non_terminated_snapshot_cannot_be_off_track(active_snapshot):
    with pytest.raises(ValueError, match="must be terminated"):
        SimulationSnapshot(
            step_count=1,
            elapsed_time=0.1,
            vehicle_state=active_snapshot.vehicle_state,
            progress_state=active_snapshot.progress_state,
            sensor_readings=active_snapshot.sensor_readings,
            on_track=False,
            terminated=False,
        )


def test_terminated_snapshot_requires_reason(active_snapshot):
    with pytest.raises(ValueError, match="termination reason"):
        SimulationSnapshot(
            step_count=1,
            elapsed_time=0.1,
            vehicle_state=active_snapshot.vehicle_state,
            progress_state=active_snapshot.progress_state,
            sensor_readings=active_snapshot.sensor_readings,
            on_track=False,
            terminated=True,
        )


def test_active_snapshot_cannot_have_termination_reason(active_snapshot):
    with pytest.raises(ValueError, match="termination reason"):
        SimulationSnapshot(
            step_count=0,
            elapsed_time=0.0,
            vehicle_state=active_snapshot.vehicle_state,
            progress_state=active_snapshot.progress_state,
            sensor_readings=active_snapshot.sensor_readings,
            on_track=True,
            terminated=False,
            termination_reason=TerminationReason.OFF_TRACK,
        )


def test_invalid_termination_reason_type_is_rejected(active_snapshot):
    with pytest.raises(TypeError, match="TerminationReason"):
        SimulationSnapshot(
            step_count=1,
            elapsed_time=0.1,
            vehicle_state=active_snapshot.vehicle_state,
            progress_state=active_snapshot.progress_state,
            sensor_readings=active_snapshot.sensor_readings,
            on_track=False,
            terminated=True,
            termination_reason="off_track",
        )
