"""Tests for immutable progress state definitions."""

from dataclasses import FrozenInstanceError

import pytest

from apexrl.track import (
    Point2D,
    ProgressDirection,
    ProgressState,
    ProgressStatus,
    Track,
)


@pytest.fixture
def projection():
    """Return a projection on the first segment of a square track."""

    points = (
        Point2D(0.0, 0.0),
        Point2D(20.0, 0.0),
        Point2D(20.0, 20.0),
        Point2D(0.0, 20.0),
    )

    track = Track.from_centerline(points, width=4.0)

    return track.project(Point2D(10.0, 3.0))


@pytest.fixture
def initial_state(projection):
    return ProgressState(
        projection=projection,
        along_track_distance=10.0,
        total_progress=10.0,
        lap_index=0,
        progress_delta=0.0,
        direction=ProgressDirection.UNRESOLVED,
        status=ProgressStatus.INITIALIZED,
        candidate_count=4,
    )


def test_progress_state_creation(initial_state):
    assert initial_state.along_track_distance == 10.0
    assert initial_state.total_progress == 10.0
    assert initial_state.lap_index == 0
    assert initial_state.progress_delta == 0.0
    assert initial_state.direction is ProgressDirection.UNRESOLVED
    assert initial_state.status is ProgressStatus.INITIALIZED
    assert initial_state.candidate_count == 4
    assert initial_state.score_margin is None
    assert initial_state.reason is None


def test_progress_state_is_immutable(initial_state):
    with pytest.raises(FrozenInstanceError):
        initial_state.total_progress = 100.0


def test_progress_state_accepts_diagnostic_information(projection):
    state = ProgressState(
        projection=projection,
        along_track_distance=10.0,
        total_progress=10.0,
        lap_index=0,
        progress_delta=0.0,
        direction=ProgressDirection.UNRESOLVED,
        status=ProgressStatus.AMBIGUOUS,
        candidate_count=4,
        score_margin=0.05,
        reason="Two distinct route locations are similarly plausible.",
    )

    assert state.status is ProgressStatus.AMBIGUOUS
    assert state.score_margin == pytest.approx(0.05)
    assert state.reason is not None


@pytest.mark.parametrize(
    "field,value",
    [
        ("along_track_distance", float("nan")),
        ("total_progress", float("inf")),
        ("progress_delta", True),
    ],
)
def test_progress_state_rejects_non_finite_or_invalid_numbers(
    projection,
    field,
    value,
):
    values = {
        "projection": projection,
        "along_track_distance": 10.0,
        "total_progress": 10.0,
        "lap_index": 0,
        "progress_delta": 0.0,
        "direction": ProgressDirection.UNRESOLVED,
        "status": ProgressStatus.INITIALIZED,
    }
    values[field] = value

    with pytest.raises(ValueError):
        ProgressState(**values)


@pytest.mark.parametrize("lap_index", [1.5, True, "1"])
def test_progress_state_rejects_invalid_lap_index(projection, lap_index):
    with pytest.raises(ValueError):
        ProgressState(
            projection=projection,
            along_track_distance=10.0,
            total_progress=10.0,
            lap_index=lap_index,
            progress_delta=0.0,
            direction=ProgressDirection.UNRESOLVED,
            status=ProgressStatus.INITIALIZED,
        )


def test_progress_state_rejects_negative_candidate_count(projection):
    with pytest.raises(ValueError):
        ProgressState(
            projection=projection,
            along_track_distance=10.0,
            total_progress=10.0,
            lap_index=0,
            progress_delta=0.0,
            direction=ProgressDirection.UNRESOLVED,
            status=ProgressStatus.INITIALIZED,
            candidate_count=-1,
        )


def test_progress_state_rejects_invalid_direction(projection):
    with pytest.raises(TypeError):
        ProgressState(
            projection=projection,
            along_track_distance=10.0,
            total_progress=10.0,
            lap_index=0,
            progress_delta=0.0,
            direction="forward",
            status=ProgressStatus.INITIALIZED,
        )


def test_progress_state_rejects_invalid_status(projection):
    with pytest.raises(TypeError):
        ProgressState(
            projection=projection,
            along_track_distance=10.0,
            total_progress=10.0,
            lap_index=0,
            progress_delta=0.0,
            direction=ProgressDirection.UNRESOLVED,
            status="tracking",
        )
