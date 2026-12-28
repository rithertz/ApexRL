"""Tests for ApexRL ray sensor result models."""

from dataclasses import FrozenInstanceError
from math import pi

import pytest

from apexrl.sensors import RangeReading, RayHit
from apexrl.track.geometry import Point2D


def point(x=0.0, y=0.0):
    return Point2D(x, y)


def valid_hit(**overrides):
    values = {
        "point": point(5.0, 0.0),
        "boundary": "left",
        "segment_index": 2,
        "distance": 5.0,
    }
    values.update(overrides)
    return RayHit(**values)


def valid_reading(**overrides):
    values = {
        "relative_angle": 0.0,
        "origin": point(),
        "direction": point(1.0, 0.0),
        "distance": 5.0,
        "hit": True,
        "hit_details": None,
    }
    values.update(overrides)
    if values["hit"] and "hit_details" not in overrides:
        origin = values["origin"]
        direction = values["direction"]
        distance = values["distance"]
        values["hit_details"] = valid_hit(
            point=point(
                origin.x + direction.x * distance,
                origin.y + direction.y * distance,
            ),
            distance=distance,
        )
    return RangeReading(**values)


# ---------------------------------------------------------------------------
# RayHit tests
# ---------------------------------------------------------------------------


def test_ray_hit_accepts_valid_left_and_right_boundaries():
    assert valid_hit(boundary="left").boundary == "left"
    assert valid_hit(boundary="right").boundary == "right"


@pytest.mark.parametrize("distance", [0, 0.0, 1, 1.5])
def test_ray_hit_accepts_non_negative_finite_distances(distance):
    assert valid_hit(distance=distance).distance == float(distance)


@pytest.mark.parametrize(
    "distance",
    [-1, -0.1, float("nan"), float("inf"), -float("inf"), True, "1", 10**1000],
)
def test_ray_hit_rejects_invalid_distances(distance):
    with pytest.raises(ValueError):
        valid_hit(distance=distance)


@pytest.mark.parametrize(
    "boundary",
    ["middle", "LEFT", "", None, 1, True, [], {}],
)
def test_ray_hit_rejects_invalid_boundary_names(boundary):
    with pytest.raises(ValueError):
        valid_hit(boundary=boundary)


@pytest.mark.parametrize(
    "index",
    [-1, 1.5, True, False, "0", None],
)
def test_ray_hit_rejects_invalid_segment_indices(index):
    with pytest.raises(ValueError):
        valid_hit(segment_index=index)


def test_ray_hit_normalises_integral_segment_index():
    assert type(valid_hit(segment_index=3).segment_index) is int


@pytest.mark.parametrize(
    "coordinates",
    [
        (float("nan"), 0),
        (0, float("inf")),
        (True, 0),
        (0, "1"),
    ],
)
def test_point2d_rejects_invalid_coordinates(coordinates):
    with pytest.raises(ValueError):
        Point2D(*coordinates)


def test_ray_hit_rejects_non_point_geometry_value():
    with pytest.raises(ValueError, match="Point2D"):
        valid_hit(point=(5.0, 0.0))


def test_ray_hit_is_immutable():
    hit = valid_hit()

    with pytest.raises(FrozenInstanceError):
        hit.distance = 2.0


# ---------------------------------------------------------------------------
# RangeReading tests
# ---------------------------------------------------------------------------


def test_range_reading_accepts_valid_hit():
    reading = valid_reading()

    assert reading.hit is True
    assert reading.hit_details == valid_hit()
    assert reading.distance == 5.0


def test_range_reading_accepts_valid_no_hit_at_max_range():
    reading = valid_reading(
        distance=30.0,
        hit=False,
        hit_details=None,
    )

    assert reading.distance == 30.0
    assert reading.hit is False
    assert reading.hit_details is None


@pytest.mark.parametrize(
    "angle",
    [-pi, -pi / 2, 0, pi / 2, pi],
)
def test_range_reading_accepts_angles_inclusive_of_limits(angle):
    assert valid_reading(relative_angle=angle).relative_angle == float(angle)


@pytest.mark.parametrize(
    "angle",
    [
        float("nan"),
        float("inf"),
        -float("inf"),
        -pi - 0.001,
        pi + 0.001,
        True,
        "0",
        10**1000,
    ],
)
def test_range_reading_rejects_invalid_relative_angles(angle):
    with pytest.raises(ValueError):
        valid_reading(relative_angle=angle)


@pytest.mark.parametrize("distance", [0, 0.0, 1, 30.0])
def test_range_reading_accepts_non_negative_finite_distances(distance):
    hit = valid_hit(point=point(distance, 0.0), distance=distance)

    assert valid_reading(
        distance=distance,
        hit_details=hit,
    ).distance == float(distance)


@pytest.mark.parametrize(
    "distance",
    [-1, -0.1, float("nan"), float("inf"), -float("inf"), True, "1", 10**1000],
)
def test_range_reading_rejects_invalid_distances(distance):
    with pytest.raises(ValueError):
        valid_reading(distance=distance, hit=False)


@pytest.mark.parametrize(
    "direction",
    [
        point(2, 0),
        point(0, 0),
        point(1, 1),
        (1, 0),
    ],
)
def test_range_reading_rejects_invalid_direction_vectors(direction):
    with pytest.raises(ValueError):
        valid_reading(direction=direction, hit=False)


def test_range_reading_accepts_unit_direction_with_small_roundoff():
    reading = valid_reading(
        direction=point(1.0 + 5e-10, 0.0),
    )

    assert reading.direction.x == 1.0 + 5e-10


def test_range_reading_rejects_non_point_origin():
    with pytest.raises(ValueError, match="Point2D"):
        valid_reading(origin=(0, 0), hit=False)


@pytest.mark.parametrize("hit", [0, 1, None, "yes"])
def test_range_reading_requires_a_boolean_hit_flag(hit):
    with pytest.raises(ValueError):
        valid_reading(hit=hit)


def test_hit_reading_requires_ray_hit_details():
    with pytest.raises(ValueError, match="must include RayHit"):
        valid_reading(hit_details=None)


def test_no_hit_reading_rejects_hit_details():
    with pytest.raises(ValueError, match="must not include"):
        valid_reading(hit=False, hit_details=valid_hit())


def test_hit_reading_requires_consistent_distance():
    with pytest.raises(ValueError, match="must agree"):
        valid_reading(distance=5.1, hit_details=valid_hit())


def test_hit_reading_allows_tiny_floating_point_distance_difference():
    reading = valid_reading(distance=5.0 + 5e-10)

    assert reading.hit is True


def test_range_reading_is_immutable():
    reading = valid_reading()

    with pytest.raises(FrozenInstanceError):
        reading.distance = 1.0
