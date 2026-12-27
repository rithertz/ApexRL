"""Behavioural tests for the production ProgressTracker implementation."""

from dataclasses import FrozenInstanceError

import pytest

from apexrl.track import (
    Point2D,
    ProgressConfig,
    ProgressDirection,
    ProgressStatus,
    ProgressTracker,
    Track,
)


@pytest.fixture
def square_track():
    return Track.from_centerline(
        (
            Point2D(0.0, 0.0),
            Point2D(20.0, 0.0),
            Point2D(20.0, 20.0),
            Point2D(0.0, 20.0),
        ),
        width=4.0,
        name="Test Square",
    )


@pytest.fixture
def tracker(square_track):
    return ProgressTracker(
        square_track,
        ProgressConfig(
            max_speed=100.0,
            movement_tolerance=0.25,
            ambiguity_score_margin=0.25,
            ambiguity_progress_separation=2.0,
            direction_epsilon=0.02,
        ),
    )


def test_update_before_reset_raises(tracker):
    with pytest.raises(RuntimeError, match="reset"):
        tracker.update(Point2D(1.0, 0.0), 0.1)


def test_reset_initializes_at_nearest_projection(tracker):
    state = tracker.reset(Point2D(10.0, 0.0))
    assert state.status is ProgressStatus.INITIALIZED
    assert state.along_track_distance == pytest.approx(10.0)
    assert state.total_progress == pytest.approx(10.0)
    assert state.lap_index == 0
    assert state.progress_delta == 0.0
    assert state.direction is ProgressDirection.UNRESOLVED


def test_reset_at_shared_corner_groups_adjacent_segments(tracker):
    state = tracker.reset(Point2D(20.0, 0.0))
    assert state.status is ProgressStatus.INITIALIZED
    assert state.along_track_distance == pytest.approx(20.0)


def test_reset_at_genuinely_ambiguous_position_requires_hint(tracker):
    with pytest.raises(ValueError, match="ambiguous"):
        tracker.reset(Point2D(10.0, 10.0))
    state = tracker.reset(Point2D(10.0, 10.0), segment_index_hint=1)
    assert state.projection.segment_index == 1
    assert state.along_track_distance == pytest.approx(30.0)


def test_reset_rejects_hint_outside_nearest_candidates(tracker):
    with pytest.raises(ValueError, match="geometrically nearest"):
        tracker.reset(Point2D(10.0, 0.0), segment_index_hint=1)


def test_forward_movement_increases_progress(tracker):
    tracker.reset(Point2D(10.0, 0.0))
    state = tracker.update(Point2D(12.0, 0.0), 0.1)
    assert state.status is ProgressStatus.TRACKING
    assert state.progress_delta == pytest.approx(2.0)
    assert state.total_progress == pytest.approx(12.0)
    assert state.direction is ProgressDirection.FORWARD


def test_reverse_movement_decreases_progress(tracker):
    tracker.reset(Point2D(12.0, 0.0))
    state = tracker.update(Point2D(10.0, 0.0), 0.1)
    assert state.status is ProgressStatus.TRACKING
    assert state.progress_delta == pytest.approx(-2.0)
    assert state.total_progress == pytest.approx(10.0)
    assert state.direction is ProgressDirection.REVERSE


def test_stationary_update_has_zero_delta(tracker):
    tracker.reset(Point2D(10.0, 0.0))
    state = tracker.update(Point2D(10.0, 0.0), 0.1)
    assert state.status is ProgressStatus.TRACKING
    assert state.progress_delta == pytest.approx(0.0)
    assert state.direction is ProgressDirection.STATIONARY


def test_small_geometric_delta_is_preserved_inside_direction_deadband(tracker):
    tracker.reset(Point2D(10.0, 0.0))
    state = tracker.update(Point2D(10.005, 0.0), 0.1)
    assert state.status is ProgressStatus.TRACKING
    assert state.direction is ProgressDirection.STATIONARY
    assert state.progress_delta == pytest.approx(0.005)


def test_forward_crossing_of_start_finish_seam_is_continuous(tracker):
    tracker.reset(Point2D(0.0, 10.0))
    state = tracker.update(Point2D(0.0, 0.0), 0.2)
    assert state.status is ProgressStatus.TRACKING
    assert state.along_track_distance == pytest.approx(0.0)
    assert state.progress_delta == pytest.approx(10.0)
    assert state.total_progress == pytest.approx(80.0)
    assert state.lap_index == 1


def test_reverse_crossing_of_start_finish_seam_is_continuous(tracker):
    tracker.reset(Point2D(0.0, 0.0))
    state = tracker.update(Point2D(0.0, 10.0), 0.2)
    assert state.status is ProgressStatus.TRACKING
    assert state.along_track_distance == pytest.approx(70.0)
    assert state.progress_delta == pytest.approx(-10.0)
    assert state.total_progress == pytest.approx(-10.0)
    assert state.lap_index == -1


def test_multiple_forward_laps_accumulate_signed_progress(tracker):
    tracker.reset(Point2D(10.0, 0.0))
    positions = (
        Point2D(20.0, 0.0),
        Point2D(20.0, 10.0),
        Point2D(20.0, 20.0),
        Point2D(10.0, 20.0),
        Point2D(0.0, 20.0),
        Point2D(0.0, 10.0),
        Point2D(0.0, 0.0),
        Point2D(10.0, 0.0),
    )
    for position in positions:
        state = tracker.update(position, 0.2)
        assert state.status is ProgressStatus.TRACKING
    assert state.total_progress == pytest.approx(90.0)
    assert state.lap_index == 1


def test_ambiguous_update_preserves_last_accepted_state():
    track = Track.from_centerline(
        (
            Point2D(0.0, 0.0),
            Point2D(20.0, 0.0),
            Point2D(20.0, 20.0),
            Point2D(0.0, 20.0),
        ),
        width=4.0,
    )
    tracker = ProgressTracker(
        track,
        ProgressConfig(
            max_speed=50.0,
            ambiguity_score_margin=100.0,
            ambiguity_progress_separation=2.0,
        ),
    )
    initial = tracker.reset(Point2D(10.0, 0.0))
    state = tracker.update(Point2D(10.0, 10.0), 0.4)
    assert state.status is ProgressStatus.AMBIGUOUS
    assert state.progress_delta == 0.0
    assert state.projection == initial.projection
    assert state.along_track_distance == initial.along_track_distance
    assert state.total_progress == initial.total_progress
    assert state.lap_index == initial.lap_index


def test_later_sample_can_resolve_an_ambiguous_interval():
    track = Track.from_centerline(
        (
            Point2D(0.0, 0.0),
            Point2D(20.0, 0.0),
            Point2D(20.0, 20.0),
            Point2D(0.0, 20.0),
        ),
        width=4.0,
    )
    tracker = ProgressTracker(
        track,
        ProgressConfig(
            max_speed=50.0,
            ambiguity_score_margin=100.0,
            ambiguity_progress_separation=2.0,
        ),
    )
    tracker.reset(Point2D(10.0, 0.0))
    ambiguous = tracker.update(Point2D(10.0, 10.0), 0.4)
    assert ambiguous.status is ProgressStatus.AMBIGUOUS
    resolved = tracker.update(Point2D(19.0, 0.0), 0.1)
    assert resolved.status is ProgressStatus.TRACKING
    assert resolved.progress_delta == pytest.approx(9.0)


def test_rejected_teleport_does_not_accumulate_time(tracker):
    tracker.reset(Point2D(10.0, 0.0))
    first = tracker.update(Point2D(20.0, 0.0), 0.01)
    second = tracker.update(Point2D(20.0, 0.0), 0.01)
    assert first.status is ProgressStatus.REJECTED
    assert second.status is ProgressStatus.REJECTED
    assert second.progress_delta == 0.0
    assert second.total_progress == pytest.approx(10.0)


def test_reset_recovers_after_teleport(tracker):
    tracker.reset(Point2D(10.0, 0.0))
    rejected = tracker.update(Point2D(20.0, 0.0), 0.01)
    assert rejected.status is ProgressStatus.REJECTED
    reset_state = tracker.reset(Point2D(20.0, 0.0))
    assert reset_state.status is ProgressStatus.INITIALIZED
    assert reset_state.along_track_distance == pytest.approx(20.0)


@pytest.mark.parametrize("dt", [0.0, -0.1, float("nan"), float("inf"), True, "0.1"])
def test_invalid_dt_is_rejected(tracker, dt):
    tracker.reset(Point2D(10.0, 0.0))
    with pytest.raises(ValueError, match="dt"):
        tracker.update(Point2D(10.0, 0.0), dt)


def test_non_finite_position_is_rejected(tracker):
    tracker.reset(Point2D(10.0, 0.0))
    with pytest.raises(ValueError):
        tracker.update(Point2D(float("nan"), 0.0), 0.1)


def test_accepted_state_is_immutable(tracker):
    state = tracker.reset(Point2D(10.0, 0.0))
    with pytest.raises(FrozenInstanceError):
        state.total_progress = 50.0


def test_trackers_do_not_share_temporal_state(square_track):
    first = ProgressTracker(square_track)
    second = ProgressTracker(square_track)
    first.reset(Point2D(10.0, 0.0))
    second.reset(Point2D(5.0, 0.0))
    first.update(Point2D(12.0, 0.0), 0.1)
    assert first.state.total_progress == pytest.approx(12.0)
    assert second.state.total_progress == pytest.approx(5.0)


def test_identical_sequences_are_deterministic(square_track):
    first = ProgressTracker(square_track)
    second = ProgressTracker(square_track)
    start = Point2D(10.0, 0.0)
    first.reset(start)
    second.reset(start)
    positions = (Point2D(12.0, 0.0), Point2D(15.0, 0.0), Point2D(18.0, 0.0))
    for position in positions:
        assert first.update(position, 0.1) == second.update(position, 0.1)



def test_overflowing_dt_is_rejected_without_mutating_accepted_state(tracker):
    initial = tracker.reset(Point2D(10.0, 0.0))
    with pytest.raises(ValueError, match="dt"):
        tracker.update(Point2D(10.0, 0.0), 1e308)
    assert tracker.state.projection == initial.projection
    assert tracker.state.total_progress == initial.total_progress
