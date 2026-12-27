"""Tests for robust ray/segment intersection."""

from dataclasses import FrozenInstanceError

import pytest

from apexrl.sensors import (
    RaySegmentIntersection,
    intersect_ray_segment,
)
from apexrl.track.geometry import Point2D


def point(x, y):
    return Point2D(x, y)


def cast(
    segment_start,
    segment_end,
    *,
    origin=(0.0, 0.0),
    direction=(1.0, 0.0),
    max_range=30.0,
    tolerance=1e-9,
):
    return intersect_ray_segment(
        origin=point(*origin),
        direction=point(*direction),
        segment_start=point(*segment_start),
        segment_end=point(*segment_end),
        max_range=max_range,
        tolerance=tolerance,
    )


# ---------------------------------------------------------------------------
# Ordinary intersections
# ---------------------------------------------------------------------------


def test_horizontal_ray_hits_vertical_segment():
    result = cast((5, -2), (5, 2))

    assert result is not None
    assert result.point == point(5, 0)
    assert result.distance == pytest.approx(5.0)
    assert result.segment_parameter == pytest.approx(0.5)


def test_vertical_ray_hits_horizontal_segment():
    result = cast(
        (-2, 5),
        (2, 5),
        origin=(0, 0),
        direction=(0, 1),
    )

    assert result is not None
    assert result.point == point(0, 5)
    assert result.distance == pytest.approx(5.0)
    assert result.segment_parameter == pytest.approx(0.5)


def test_diagonal_ray_hits_vertical_segment():
    result = cast(
        (5, -1),
        (5, 5),
        direction=(2**-0.5, 2**-0.5),
    )

    assert result is not None
    assert result.point.x == pytest.approx(5.0)
    assert result.point.y == pytest.approx(5.0)
    assert result.distance == pytest.approx(5.0 * 2**0.5)


def test_intersection_with_reversed_segment_endpoints():
    forward = cast((5, -2), (5, 2))
    reversed_result = cast((5, 2), (5, -2))

    assert forward is not None
    assert reversed_result is not None

    assert forward.point == reversed_result.point
    assert forward.distance == pytest.approx(reversed_result.distance)

    assert forward.segment_parameter == pytest.approx(0.5)
    assert reversed_result.segment_parameter == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Segment endpoint intersections
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("start", "end", "expected_parameter"),
    [
        ((5, 0), (5, 2), 0.0),
        ((5, 2), (5, 0), 1.0),
        ((5, -2), (5, 0), 1.0),
        ((5, 0), (5, -2), 0.0),
    ],
)
def test_ray_hits_segment_endpoints(start, end, expected_parameter):
    result = cast(start, end)

    assert result is not None
    assert result.point == point(5, 0)
    assert result.distance == pytest.approx(5.0)
    assert result.segment_parameter == pytest.approx(expected_parameter)


def test_ray_origin_on_segment_endpoint_is_a_zero_distance_hit():
    result = cast(
        (0, 0),
        (0, 2),
    )

    assert result is not None
    assert result.point == point(0, 0)
    assert result.distance == pytest.approx(0.0)
    assert result.segment_parameter == pytest.approx(0.0)


def test_ray_origin_on_segment_interior_is_a_zero_distance_hit():
    result = cast(
        (-2, 0),
        (2, 0),
    )

    assert result is not None
    assert result.point == point(0, 0)
    assert result.distance == pytest.approx(0.0)
    assert result.segment_parameter == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# No-intersection cases
# ---------------------------------------------------------------------------


def test_parallel_non_collinear_segment_does_not_intersect():
    assert cast((0, 2), (5, 2)) is None


def test_segment_behind_ray_does_not_intersect():
    assert cast((-5, -2), (-5, 2)) is None


def test_segment_beyond_maximum_range_does_not_intersect():
    assert (
        cast(
            (31, -2),
            (31, 2),
            max_range=30.0,
        )
        is None
    )


def test_segment_that_does_not_cross_ray_does_not_intersect():
    assert cast((5, 2), (8, 4)) is None


def test_intersection_behind_origin_is_rejected():
    result = cast(
        (-5, -2),
        (-5, 2),
        direction=(-1, 0),
    )

    assert result is not None
    assert result.distance == pytest.approx(5.0)


# ---------------------------------------------------------------------------
# Collinear intersections
# ---------------------------------------------------------------------------


def test_collinear_segment_ahead_returns_nearest_endpoint():
    result = cast((5, 0), (10, 0))

    assert result is not None
    assert result.point == point(5, 0)
    assert result.distance == pytest.approx(5.0)
    assert result.segment_parameter == pytest.approx(0.0)


def test_collinear_segment_with_reversed_endpoints():
    result = cast((10, 0), (5, 0))

    assert result is not None
    assert result.point == point(5, 0)
    assert result.distance == pytest.approx(5.0)
    assert result.segment_parameter == pytest.approx(1.0)


def test_collinear_segment_crossing_origin_returns_zero():
    result = cast((-5, 0), (5, 0))

    assert result is not None
    assert result.point == point(0, 0)
    assert result.distance == pytest.approx(0.0)
    assert result.segment_parameter == pytest.approx(0.5)


def test_collinear_segment_entirely_behind_ray_does_not_intersect():
    assert cast((-10, 0), (-5, 0)) is None


def test_collinear_segment_beyond_maximum_range_does_not_intersect():
    assert (
        cast(
            (11, 0),
            (15, 0),
            max_range=10.0,
        )
        is None
    )


def test_collinear_segment_overlapping_range_returns_first_overlap():
    result = cast(
        (5, 0),
        (15, 0),
        max_range=10.0,
    )

    assert result is not None
    assert result.point == point(5, 0)
    assert result.distance == pytest.approx(5.0)


def test_collinear_segment_containing_entire_ray_returns_origin():
    result = cast(
        (-5, 0),
        (35, 0),
        max_range=30.0,
    )

    assert result is not None
    assert result.point == point(0, 0)
    assert result.distance == pytest.approx(0.0)
    assert result.segment_parameter == pytest.approx(0.125)


def test_collinear_segment_touching_maximum_range_is_a_hit():
    result = cast(
        (30, 0),
        (35, 0),
        max_range=30.0,
    )

    assert result is not None
    assert result.point == point(30, 0)
    assert result.distance == pytest.approx(30.0)
    assert result.segment_parameter == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Numerical tolerance
# ---------------------------------------------------------------------------


def test_intersection_slightly_beyond_range_is_clamped_to_range():
    result = cast(
        (10.0 + 5e-10, -1),
        (10.0 + 5e-10, 1),
        max_range=10.0,
        tolerance=1e-9,
    )

    assert result is not None
    assert result.distance == pytest.approx(10.0)
    assert result.point == point(10.0, 0.0)


def test_intersection_beyond_range_tolerance_is_rejected():
    result = cast(
        (10.0 + 2e-9, -1),
        (10.0 + 2e-9, 1),
        max_range=10.0,
        tolerance=1e-9,
    )

    assert result is None


def test_intersection_slightly_behind_origin_is_clamped_to_zero():
    result = cast(
        (-5e-10, -1),
        (-5e-10, 1),
        tolerance=1e-9,
    )

    assert result is not None
    assert result.distance == pytest.approx(0.0)
    assert result.point == point(0.0, 0.0)


def test_intersection_beyond_origin_tolerance_is_rejected():
    result = cast(
        (-2e-9, -1),
        (-2e-9, 1),
        tolerance=1e-9,
    )

    assert result is None


def test_nearly_collinear_segment_within_tolerance_is_accepted():
    result = cast(
        (5, 5e-10),
        (10, 5e-10),
        tolerance=1e-9,
    )

    assert result is not None
    assert result.distance == pytest.approx(5.0)


def test_nearly_collinear_segment_outside_tolerance_is_rejected():
    result = cast(
        (5, 2e-9),
        (10, 2e-9),
        tolerance=1e-9,
    )

    assert result is None


def test_segment_parameter_tolerance_accepts_near_endpoint():
    result = cast(
        (5, 5e-10),
        (5, 2),
        tolerance=1e-9,
    )

    assert result is not None
    assert result.point.x == pytest.approx(5.0)
    assert result.point.y == pytest.approx(0.0)
    assert result.segment_parameter == pytest.approx(0.0)


def test_segment_parameter_outside_tolerance_is_rejected():
    result = cast(
        (5, 2e-9),
        (5, 2),
        tolerance=1e-9,
    )

    assert result is None


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "max_range",
    [0, -1, float("nan"), float("inf"), True, "10", 10**1000],
)
def test_invalid_maximum_ranges_are_rejected(max_range):
    with pytest.raises(ValueError):
        cast((5, -1), (5, 1), max_range=max_range)


@pytest.mark.parametrize(
    "tolerance",
    [0, -1, float("nan"), float("inf"), True, "1e-9", 10**1000],
)
def test_invalid_tolerances_are_rejected(tolerance):
    with pytest.raises(ValueError):
        cast((5, -1), (5, 1), tolerance=tolerance)


def test_tolerance_must_be_smaller_than_maximum_range():
    with pytest.raises(ValueError, match="smaller than max_range"):
        cast(
            (5, -1),
            (5, 1),
            max_range=1.0,
            tolerance=1.0,
        )


@pytest.mark.parametrize(
    "direction",
    [
        (0, 0),
        (2, 0),
        (1, 1),
    ],
)
def test_direction_must_be_a_unit_vector(direction):
    with pytest.raises(ValueError, match="unit vector"):
        cast(
            (5, -1),
            (5, 1),
            direction=direction,
        )


def test_zero_length_segment_is_rejected():
    with pytest.raises(ValueError, match="non-zero length"):
        cast((5, 1), (5, 1))


def test_non_point_origin_is_rejected():
    with pytest.raises(ValueError, match="Point2D"):
        intersect_ray_segment(
            origin=(0, 0),
            direction=point(1, 0),
            segment_start=point(5, -1),
            segment_end=point(5, 1),
            max_range=30,
        )


# ---------------------------------------------------------------------------
# Result model
# ---------------------------------------------------------------------------


def test_intersection_result_is_immutable():
    result = cast((5, -1), (5, 1))

    assert result is not None

    with pytest.raises(FrozenInstanceError):
        result.distance = 10.0


@pytest.mark.parametrize(
    ("distance", "parameter"),
    [
        (-1.0, 0.5),
        (1.0, -0.1),
        (1.0, 1.1),
        (float("nan"), 0.5),
        (1.0, float("inf")),
    ],
)
def test_intersection_result_rejects_invalid_values(distance, parameter):
    with pytest.raises(ValueError):
        RaySegmentIntersection(
            point=point(1, 0),
            distance=distance,
            segment_parameter=parameter,
        )
