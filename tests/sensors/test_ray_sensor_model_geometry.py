"""Geometric consistency tests for ray sensor readings."""

import pytest

from apexrl.sensors import RangeReading, RayHit
from apexrl.track.geometry import Point2D


def test_hit_point_must_lie_on_reported_ray():
    hit = RayHit(Point2D(5.0, 0.25), "left", 0, 5.0)
    with pytest.raises(ValueError, match="origin"):
        RangeReading(0.0, Point2D(0.0, 0.0), Point2D(1.0, 0.0), 5.0, True, hit)


def test_hit_point_consistency_accepts_small_roundoff():
    hit = RayHit(Point2D(5.0, 5e-10), "right", 2, 5.0)
    reading = RangeReading(
        0.0, Point2D(0.0, 0.0), Point2D(1.0, 0.0), 5.0, True, hit
    )
    assert reading.hit
