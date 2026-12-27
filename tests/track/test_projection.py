"""Tests for stateless centreline projection."""

from math import pi

import pytest

from apexrl.track import Point2D, Track, TrackProjection


@pytest.fixture
def square_track():
    """A 20 m square centreline with counterclockwise winding."""

    points = (
        Point2D(0.0, 0.0),
        Point2D(20.0, 0.0),
        Point2D(20.0, 20.0),
        Point2D(0.0, 20.0),
    )

    return Track.from_centerline(points, width=4.0)


def test_projection_returns_track_projection(square_track):
    result = square_track.project(Point2D(10.0, 3.0))

    assert isinstance(result, TrackProjection)


def test_projection_onto_straight_segment(square_track):
    result = square_track.project(Point2D(10.0, 3.0))

    assert result.segment_index == 0
    assert result.segment_parameter == pytest.approx(0.5)
    assert result.point == Point2D(10.0, 0.0)
    assert result.along_track_distance == pytest.approx(10.0)
    assert result.lateral_offset == pytest.approx(3.0)
    assert result.distance == pytest.approx(3.0)
    assert result.heading == pytest.approx(0.0)


def test_projection_has_negative_lateral_offset_on_right(square_track):
    result = square_track.project(Point2D(10.0, -3.0))

    assert result.segment_index == 0
    assert result.lateral_offset == pytest.approx(-3.0)


def test_projection_heading_is_correct_on_vertical_segment(square_track):
    result = square_track.project(Point2D(23.0, 10.0))

    assert result.segment_index == 1
    assert result.heading == pytest.approx(pi / 2.0)


def test_projection_clamps_to_segment_endpoint(square_track):
    candidates = square_track.project_candidates(Point2D(25.0, 0.0))

    bottom_segment = next(candidate for candidate in candidates if candidate.segment_index == 0)

    assert bottom_segment.segment_parameter == pytest.approx(1.0)
    assert bottom_segment.point == Point2D(20.0, 0.0)
    assert bottom_segment.along_track_distance == pytest.approx(20.0)


def test_candidates_include_every_segment(square_track):
    candidates = square_track.project_candidates(Point2D(10.0, 3.0))

    assert len(candidates) == len(square_track.centerline)
    assert {candidate.segment_index for candidate in candidates} == {0, 1, 2, 3}


def test_candidates_are_sorted_by_distance(square_track):
    candidates = square_track.project_candidates(Point2D(10.0, 3.0))

    distances = [candidate.distance for candidate in candidates]

    assert distances == sorted(distances)


def test_nearest_projection_is_first_candidate(square_track):
    position = Point2D(10.0, 3.0)

    nearest = square_track.project(position)
    candidates = square_track.project_candidates(position)

    assert nearest == candidates[0]


def test_start_finish_seam_is_canonicalised(square_track):
    candidates = square_track.project_candidates(Point2D(0.0, 0.0))

    seam_candidates = [
        candidate for candidate in candidates if candidate.distance == pytest.approx(0.0)
    ]

    assert len(seam_candidates) == 2
    assert seam_candidates[0].segment_index == 0
    assert seam_candidates[1].segment_index == 3

    assert all(
        candidate.along_track_distance == pytest.approx(0.0) for candidate in seam_candidates
    )


def test_max_distance_filters_candidates(square_track):
    candidates = square_track.project_candidates(
        Point2D(10.0, 3.0),
        max_distance=3.0,
    )

    assert candidates
    assert all(candidate.distance <= 3.0 for candidate in candidates)


def test_max_distance_rejects_all_candidates(square_track):
    with pytest.raises(ValueError, match="No centreline projection"):
        square_track.project_candidates(
            Point2D(10.0, 3.0),
            max_distance=2.0,
        )


@pytest.mark.parametrize(
    "invalid_distance",
    [-1.0, float("nan"), float("inf"), True, "invalid"],
)
def test_invalid_max_distance_is_rejected(square_track, invalid_distance):
    with pytest.raises(ValueError):
        square_track.project(
            Point2D(10.0, 3.0),
            max_distance=invalid_distance,
        )


def test_projection_rejects_non_point_position(square_track):
    with pytest.raises(TypeError):
        square_track.project((10.0, 3.0))


def test_projection_candidates_are_immutable(square_track):
    candidates = square_track.project_candidates(Point2D(10.0, 3.0))

    with pytest.raises(AttributeError):
        candidates.append(candidates[0])


def test_projection_result_is_immutable(square_track):
    result = square_track.project(Point2D(10.0, 3.0))

    with pytest.raises((AttributeError, TypeError)):
        result.lateral_offset = 100.0
