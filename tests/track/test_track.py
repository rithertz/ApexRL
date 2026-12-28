"""Tests for the ApexRL Track class."""

from dataclasses import FrozenInstanceError

import pytest

from apexrl.track.geometry import Point2D
from apexrl.track.track import Track
from apexrl.track.track_config import TrackConfig


@pytest.fixture
def square_points():
    """A 20 m by 20 m counterclockwise square centreline."""

    return (
        Point2D(0.0, 0.0),
        Point2D(20.0, 0.0),
        Point2D(20.0, 20.0),
        Point2D(0.0, 20.0),
    )


@pytest.fixture
def square_track(square_points):
    """A valid square track with a 4 m full width."""

    return Track.from_centerline(
        points=square_points,
        width=4.0,
        name="Test Square",
    )


def test_track_creation(square_track):
    assert isinstance(square_track, Track)
    assert square_track.name == "Test Square"
    assert square_track.width == 4.0


def test_track_preserves_centerline(square_track, square_points):
    assert square_track.centerline == square_points


def test_track_is_closed_implicitly(square_track):
    assert len(square_track.centerline) == 4
    assert len(square_track.segment_lengths) == 4


def test_closing_segment_is_included_in_length(square_track):
    assert square_track.segment_lengths == (20.0, 20.0, 20.0, 20.0)
    assert square_track.length == pytest.approx(80.0)


def test_cumulative_lengths_are_correct(square_track):
    assert square_track.cumulative_lengths == pytest.approx((0.0, 20.0, 40.0, 60.0))


def test_left_boundary_is_offset_inward(square_track):
    expected = (
        Point2D(2.0, 2.0),
        Point2D(18.0, 2.0),
        Point2D(18.0, 18.0),
        Point2D(2.0, 18.0),
    )

    assert square_track.left_boundary == expected


def test_right_boundary_is_offset_outward(square_track):
    expected = (
        Point2D(-2.0, -2.0),
        Point2D(22.0, -2.0),
        Point2D(22.0, 22.0),
        Point2D(-2.0, 22.0),
    )

    assert square_track.right_boundary == expected


def test_boundary_point_counts_can_differ_from_centerline(square_points):
    config = TrackConfig(
        track_width=4.0,
        max_miter_ratio=1.1,
    )

    track = Track.from_centerline(square_points, config=config)

    # For a CCW square, the left boundary is inside and keeps
    # its miter joins. The right boundary is outside and bevels.
    assert len(track.centerline) == 4
    assert len(track.left_boundary) == 4
    assert len(track.right_boundary) == 8


def test_track_accepts_custom_configuration(square_points):
    config = TrackConfig(track_width=6.0)

    track = Track.from_centerline(
        square_points,
        config=config,
    )

    assert track.width == 6.0
    assert track.config is config


def test_explicit_width_and_config_must_agree(square_points):
    config = TrackConfig(track_width=6.0)

    with pytest.raises(ValueError):
        Track.from_centerline(
            square_points,
            width=8.0,
            config=config,
        )


def test_track_accepts_metadata(square_points):
    track = Track.from_centerline(
        square_points,
        name="Technical Circuit",
        track_id="technical-001",
    )

    assert track.name == "Technical Circuit"
    assert track.track_id == "technical-001"


def test_track_is_immutable(square_track):
    with pytest.raises(FrozenInstanceError):
        square_track.width = 20.0


def test_track_rejects_fewer_than_three_points():
    with pytest.raises(ValueError):
        Track.from_centerline((Point2D(0.0, 0.0), Point2D(1.0, 0.0)))


def test_track_rejects_non_point_values():
    with pytest.raises(TypeError):
        Track.from_centerline(
            (
                Point2D(0.0, 0.0),
                (10.0, 0.0),
                Point2D(10.0, 10.0),
            )
        )


def test_track_rejects_clockwise_centerline():
    points = (
        Point2D(0.0, 0.0),
        Point2D(0.0, 20.0),
        Point2D(20.0, 20.0),
        Point2D(20.0, 0.0),
    )

    with pytest.raises(ValueError, match="counterclockwise"):
        Track.from_centerline(points)


def test_track_rejects_repeated_terminal_point(square_points):
    points = square_points + (square_points[0],)

    with pytest.raises(ValueError):
        Track.from_centerline(points)


def test_track_rejects_short_segment():
    points = (
        Point2D(0.0, 0.0),
        Point2D(0.01, 0.0),
        Point2D(20.0, 0.0),
        Point2D(20.0, 20.0),
        Point2D(0.0, 20.0),
    )

    with pytest.raises(ValueError, match="too short"):
        Track.from_centerline(points)


def test_track_rejects_self_intersecting_centerline():
    points = (
        Point2D(0.0, 0.0),
        Point2D(10.0, 10.0),
        Point2D(0.0, 10.0),
        Point2D(10.0, 0.0),
    )

    with pytest.raises(ValueError):
        Track.from_centerline(points)


def test_track_rejects_invalid_name(square_points):
    with pytest.raises(ValueError):
        Track.from_centerline(square_points, name="   ")


def test_track_rejects_invalid_track_id(square_points):
    with pytest.raises(ValueError):
        Track.from_centerline(square_points, track_id=" ")


def test_track_rejects_non_config_configuration(square_points):
    with pytest.raises(TypeError):
        Track.from_centerline(square_points, config="invalid")


def test_track_rejects_excessive_width_for_tight_circuit():
    points = (
        Point2D(0.0, 0.0),
        Point2D(4.0, 0.0),
        Point2D(4.0, 4.0),
        Point2D(0.0, 4.0),
    )

    with pytest.raises(ValueError):
        Track.from_centerline(points, width=10.0)


def test_track_does_not_modify_input_points(square_points):
    original = tuple(square_points)

    Track.from_centerline(square_points, width=4.0)

    assert square_points == original


def test_track_boundary_orientation_is_counterclockwise(square_track):
    from apexrl.track.geometry import signed_polygon_area

    assert signed_polygon_area(square_track.left_boundary) > 0.0
    assert signed_polygon_area(square_track.right_boundary) > 0.0


# ---------------------------------------------------------------------------
# Track containment
# ---------------------------------------------------------------------------


def test_track_contains_point_on_centerline(square_track):
    assert square_track.contains_point(Point2D(0.0, 10.0))


def test_track_contains_point_in_drivable_area_near_inner_boundary(square_track):
    assert square_track.contains_point(Point2D(1.5, 10.0))


def test_track_contains_point_in_drivable_area_near_outer_boundary(square_track):
    assert square_track.contains_point(Point2D(21.5, 10.0))


def test_track_does_not_contain_point_inside_inner_boundary(square_track):
    assert not square_track.contains_point(Point2D(10.0, 10.0))


def test_track_does_not_contain_point_outside_outer_boundary(square_track):
    assert not square_track.contains_point(Point2D(23.0, 10.0))


def test_track_contains_point_exactly_on_inner_boundary(square_track):
    assert square_track.contains_point(Point2D(2.0, 10.0))


def test_track_contains_point_exactly_on_outer_boundary(square_track):
    assert square_track.contains_point(Point2D(22.0, 10.0))


def test_track_contains_point_just_outside_outer_boundary_within_tolerance(
    square_track,
):
    assert square_track.contains_point(
        Point2D(22.005, 10.0),
        tolerance=0.01,
    )


def test_track_rejects_point_beyond_outer_boundary_tolerance(square_track):
    assert not square_track.contains_point(
        Point2D(22.02, 10.0),
        tolerance=0.01,
    )


def test_track_uses_configured_geometry_tolerance_by_default(square_points):
    config = TrackConfig(
        track_width=4.0,
        geometry_tolerance=0.01,
    )
    track = Track.from_centerline(square_points, config=config)

    assert track.contains_point(Point2D(22.005, 10.0))


def test_explicit_containment_tolerance_overrides_configuration(square_points):
    config = TrackConfig(
        track_width=4.0,
        geometry_tolerance=0.01,
    )
    track = Track.from_centerline(square_points, config=config)

    assert not track.contains_point(
        Point2D(22.005, 10.0),
        tolerance=0.001,
    )


def test_track_contains_point_inside_outer_boundary_but_outside_inner_boundary(
    square_track,
):
    result = square_track.contains_point(Point2D(1.0, 10.0))

    assert result is True


def test_track_containment_returns_boolean(square_track):
    result = square_track.contains_point(Point2D(0.0, 10.0))

    assert isinstance(result, bool)


# ---------------------------------------------------------------------------
# Track containment edge cases
# ---------------------------------------------------------------------------


def test_track_containment_rejects_invalid_point(square_track):
    with pytest.raises(TypeError):
        square_track.contains_point((10.0, 10.0))


@pytest.mark.parametrize(
    "tolerance",
    [
        -0.001,
        float("inf"),
        float("-inf"),
        float("nan"),
        True,
        "0.01",
    ],
)
def test_track_containment_rejects_invalid_tolerance(square_track, tolerance):
    with pytest.raises(ValueError):
        square_track.contains_point(
            Point2D(0.0, 10.0),
            tolerance=tolerance,
        )


def test_track_containment_uses_euclidean_corner_tolerance(square_track):
    # Distance from the outer bottom-left corner (-2, -2) is 0.01 m.
    point = Point2D(-2.006, -2.008)

    assert square_track.contains_point(point, tolerance=0.011)


def test_track_containment_rejects_point_beyond_corner_tolerance(square_track):
    point = Point2D(-2.012, -2.016)

    assert not square_track.contains_point(point, tolerance=0.01)


def test_track_containment_handles_bevelled_outer_boundary(square_points):
    config = TrackConfig(
        track_width=4.0,
        max_miter_ratio=1.1,
    )
    track = Track.from_centerline(square_points, config=config)

    assert len(track.left_boundary) != len(track.right_boundary)

    # This point lies inside the outer boundary and outside the inner one.
    assert track.contains_point(Point2D(21.0, 1.0))


def test_track_containment_handles_bevelled_corner_boundary(square_points):
    config = TrackConfig(
        track_width=4.0,
        max_miter_ratio=1.1,
    )
    track = Track.from_centerline(square_points, config=config)

    # The bottom-right outer bevel joins (22, 0) and (20, -2).
    assert track.contains_point(Point2D(21.0, -1.0))
