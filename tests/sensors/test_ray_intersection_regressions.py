"""Regression tests for shallow ray/segment crossings."""

import pytest

from apexrl.sensors import intersect_ray_segment
from apexrl.track.geometry import Point2D


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (Point2D(5.0, 2.5e-10), Point2D(10.0, -2.5e-10)),
        (Point2D(10.0, -2.5e-10), Point2D(5.0, 2.5e-10)),
    ],
)
def test_near_parallel_segment_crossing_ray_uses_true_intersection(start, end):
    result = intersect_ray_segment(
        Point2D(0.0, 0.0),
        Point2D(1.0, 0.0),
        start,
        end,
        max_range=30.0,
        tolerance=1e-9,
    )
    assert result is not None
    assert result.distance == pytest.approx(7.5, abs=1e-12)
    assert result.point.x == pytest.approx(7.5, abs=1e-12)
    assert result.point.y == pytest.approx(0.0, abs=1e-12)
    assert result.segment_parameter == pytest.approx(0.5, abs=1e-12)


def test_near_parallel_segment_on_one_side_is_treated_as_tolerant_collinear():
    result = intersect_ray_segment(
        Point2D(0.0, 0.0),
        Point2D(1.0, 0.0),
        Point2D(5.0, 2.5e-10),
        Point2D(10.0, 5.0e-10),
        max_range=30.0,
        tolerance=1e-9,
    )
    assert result is not None
    assert result.distance == pytest.approx(5.0)


def test_shallow_crossing_outside_tolerance_is_solved_exactly():
    result = intersect_ray_segment(
        Point2D(0.0, 0.0),
        Point2D(1.0, 0.0),
        Point2D(5.0, 2e-8),
        Point2D(10.0, -2e-8),
        max_range=30.0,
        tolerance=1e-9,
    )
    assert result is not None
    assert result.distance == pytest.approx(7.5)



@pytest.mark.parametrize(
    ("start", "end"),
    [
        (Point2D(5.0, 0.0), Point2D(10.0, 1e-10)),
        (Point2D(10.0, 1e-10), Point2D(5.0, 0.0)),
    ],
)
def test_segment_endpoint_on_ray_is_a_true_intersection(start, end):
    result = intersect_ray_segment(
        Point2D(0.0, 0.0),
        Point2D(1.0, 0.0),
        start,
        end,
        max_range=30.0,
        tolerance=1e-9,
    )
    assert result is not None
    assert result.distance == pytest.approx(5.0, abs=1e-12)
    assert result.point == Point2D(5.0, 0.0)
