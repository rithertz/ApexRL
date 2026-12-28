"""Tests for reusable ApexRL track presets."""

from math import pi

import pytest

from apexrl.track import create_oval_track
from apexrl.track.geometry import Point2D
from apexrl.track.track import Track


def test_create_oval_track_returns_track():
    track = create_oval_track()

    assert isinstance(track, Track)


def test_oval_track_uses_default_dimensions():
    track = create_oval_track()

    assert track.width == 10.0
    assert len(track.centerline) == 32
    assert track.name == "ApexRL Oval"
    assert track.track_id == "apexrl-oval"


def test_oval_track_starts_on_positive_x_axis():
    track = create_oval_track()

    assert track.centerline[0].x == pytest.approx(45.0)
    assert track.centerline[0].y == pytest.approx(0.0)


def test_oval_track_has_counterclockwise_winding():
    track = create_oval_track()

    # The first point is on the positive X axis.
    # The following point must be above it.
    assert track.centerline[1].y > track.centerline[0].y


def test_oval_track_has_expected_approximate_dimensions():
    track = create_oval_track()

    x_coordinates = [point.x for point in track.centerline]
    y_coordinates = [point.y for point in track.centerline]

    assert max(x_coordinates) == pytest.approx(45.0)
    assert min(x_coordinates) == pytest.approx(-45.0)
    assert max(y_coordinates) == pytest.approx(25.0)
    assert min(y_coordinates) == pytest.approx(-25.0)


def test_oval_track_has_valid_boundaries():
    track = create_oval_track()

    assert len(track.left_boundary) >= 3
    assert len(track.right_boundary) >= 3
    assert track.left_boundary != track.right_boundary


def test_oval_track_centerline_points_are_drivable():
    track = create_oval_track()

    for point in track.centerline:
        assert track.contains_point(point)


def test_oval_track_excludes_its_central_infield():
    track = create_oval_track()

    assert not track.contains_point(Point2D(0.0, 0.0))


def test_oval_track_has_positive_length():
    track = create_oval_track()

    assert track.length > 0.0


def test_oval_track_length_is_reasonable():
    track = create_oval_track()

    # Ramanujan's approximation for the circumference of an ellipse.
    a = 45.0
    b = 25.0
    expected = pi * (3.0 * (a + b) - ((3.0 * a + b) * (a + 3.0 * b)) ** 0.5)

    # The polygonal approximation should be slightly shorter.
    assert track.length < expected
    assert track.length > expected * 0.98


def test_oval_track_accepts_custom_dimensions():
    track = create_oval_track(
        semi_major_axis=60.0,
        semi_minor_axis=30.0,
        width=8.0,
        point_count=48,
        name="Custom Oval",
        track_id="custom-oval",
    )

    assert len(track.centerline) == 48
    assert track.width == 8.0
    assert track.name == "Custom Oval"
    assert track.track_id == "custom-oval"


@pytest.mark.parametrize(
    "axis_name",
    ["semi_major_axis", "semi_minor_axis"],
)
@pytest.mark.parametrize(
    "invalid_value",
    [
        0.0,
        -1.0,
        float("inf"),
        float("-inf"),
        float("nan"),
        True,
        "45",
    ],
)
def test_oval_track_rejects_invalid_axis(axis_name, invalid_value):
    with pytest.raises(ValueError):
        create_oval_track(**{axis_name: invalid_value})


@pytest.mark.parametrize(
    "point_count",
    [
        0,
        1,
        3,
        7,
        8.5,
        True,
        "32",
    ],
)
def test_oval_track_rejects_invalid_point_count(point_count):
    with pytest.raises(ValueError, match="point_count"):
        create_oval_track(point_count=point_count)


def test_oval_track_rejects_geometry_that_is_too_small_for_width():
    with pytest.raises(ValueError):
        create_oval_track(
            semi_major_axis=5.0,
            semi_minor_axis=3.0,
            width=10.0,
        )
