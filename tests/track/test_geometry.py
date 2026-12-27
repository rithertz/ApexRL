"""Tests for ApexRL 2D geometry primitives."""

import pytest

from apexrl.track.geometry import (
    Point2D,
    add,
    closest_point_on_segment,
    cross,
    distance,
    dot,
    left_normal,
    magnitude,
    normalize,
    right_normal,
    scale,
    signed_polygon_area,
    squared_magnitude,
    subtract,
)


def test_point_creation():
    point = Point2D(3.0, 4.0)

    assert point.x == 3.0
    assert point.y == 4.0


def test_integer_coordinates_are_normalized_to_float():
    point = Point2D(3, 4)

    assert point.x == 3.0
    assert point.y == 4.0
    assert isinstance(point.x, float)
    assert isinstance(point.y, float)


@pytest.mark.parametrize(
    "coordinates",
    [
        (float("nan"), 0.0),
        (0.0, float("inf")),
        (float("-inf"), 0.0),
        (True, 0.0),
        ("invalid", 0.0),
    ],
)
def test_invalid_point_coordinates_are_rejected(coordinates):
    with pytest.raises(ValueError):
        Point2D(*coordinates)


def test_point_is_immutable():
    point = Point2D(1.0, 2.0)

    with pytest.raises(AttributeError):
        point.x = 5.0


def test_vector_addition():
    result = add(Point2D(2.0, 3.0), Point2D(4.0, 5.0))

    assert result == Point2D(6.0, 8.0)


def test_vector_subtraction():
    result = subtract(Point2D(5.0, 7.0), Point2D(2.0, 3.0))

    assert result == Point2D(3.0, 4.0)


def test_scalar_multiplication():
    result = scale(Point2D(2.0, -3.0), 2.5)

    assert result == Point2D(5.0, -7.5)


def test_dot_product():
    result = dot(Point2D(2.0, 3.0), Point2D(4.0, 5.0))

    assert result == pytest.approx(23.0)


def test_cross_product():
    result = cross(Point2D(2.0, 0.0), Point2D(0.0, 3.0))

    assert result == pytest.approx(6.0)


def test_squared_magnitude():
    assert squared_magnitude(Point2D(3.0, 4.0)) == pytest.approx(25.0)


def test_magnitude():
    assert magnitude(Point2D(3.0, 4.0)) == pytest.approx(5.0)


def test_distance():
    result = distance(Point2D(1.0, 2.0), Point2D(4.0, 6.0))

    assert result == pytest.approx(5.0)


def test_normalize():
    result = normalize(Point2D(3.0, 4.0))

    assert result.x == pytest.approx(0.6)
    assert result.y == pytest.approx(0.8)
    assert magnitude(result) == pytest.approx(1.0)


def test_normalize_rejects_zero_vector():
    with pytest.raises(ValueError):
        normalize(Point2D(0.0, 0.0))


def test_normalize_rejects_effectively_zero_vector():
    with pytest.raises(ValueError):
        normalize(Point2D(1e-14, 0.0), tolerance=1e-12)


def test_left_normal():
    result = left_normal(Point2D(1.0, 0.0))

    assert result == Point2D(0.0, 1.0)


def test_right_normal():
    result = right_normal(Point2D(1.0, 0.0))

    assert result == Point2D(0.0, -1.0)


def test_normal_is_perpendicular_to_original_vector():
    vector = Point2D(3.0, 4.0)

    assert dot(vector, left_normal(vector)) == pytest.approx(0.0)
    assert dot(vector, right_normal(vector)) == pytest.approx(0.0)


def test_left_and_right_normals_point_in_opposite_directions():
    vector = Point2D(3.0, 4.0)

    assert left_normal(vector) == scale(right_normal(vector), -1.0)


def test_closest_point_on_segment_interior():
    point, parameter = closest_point_on_segment(
        Point2D(5.0, 3.0),
        Point2D(0.0, 0.0),
        Point2D(10.0, 0.0),
    )

    assert point == Point2D(5.0, 0.0)
    assert parameter == pytest.approx(0.5)


def test_closest_point_clamps_to_start_endpoint():
    point, parameter = closest_point_on_segment(
        Point2D(-5.0, 2.0),
        Point2D(0.0, 0.0),
        Point2D(10.0, 0.0),
    )

    assert point == Point2D(0.0, 0.0)
    assert parameter == 0.0


def test_closest_point_clamps_to_end_endpoint():
    point, parameter = closest_point_on_segment(
        Point2D(15.0, 2.0),
        Point2D(0.0, 0.0),
        Point2D(10.0, 0.0),
    )

    assert point == Point2D(10.0, 0.0)
    assert parameter == 1.0


def test_closest_point_on_diagonal_segment():
    point, parameter = closest_point_on_segment(
        Point2D(2.0, 0.0),
        Point2D(0.0, 0.0),
        Point2D(4.0, 4.0),
    )

    assert point.x == pytest.approx(1.0)
    assert point.y == pytest.approx(1.0)
    assert parameter == pytest.approx(0.25)


def test_closest_point_rejects_degenerate_segment():
    with pytest.raises(ValueError):
        closest_point_on_segment(
            Point2D(1.0, 1.0),
            Point2D(2.0, 2.0),
            Point2D(2.0, 2.0),
        )


def test_closest_point_rejects_invalid_tolerance():
    with pytest.raises(ValueError):
        closest_point_on_segment(
            Point2D(1.0, 1.0),
            Point2D(0.0, 0.0),
            Point2D(2.0, 2.0),
            tolerance=0.0,
        )


def test_signed_area_of_counterclockwise_polygon():
    polygon = (
        Point2D(0.0, 0.0),
        Point2D(4.0, 0.0),
        Point2D(4.0, 3.0),
        Point2D(0.0, 3.0),
    )

    assert signed_polygon_area(polygon) == pytest.approx(12.0)


def test_signed_area_of_clockwise_polygon():
    polygon = (
        Point2D(0.0, 0.0),
        Point2D(0.0, 3.0),
        Point2D(4.0, 3.0),
        Point2D(4.0, 0.0),
    )

    assert signed_polygon_area(polygon) == pytest.approx(-12.0)


def test_signed_area_of_collinear_polygon_is_zero():
    polygon = (
        Point2D(0.0, 0.0),
        Point2D(1.0, 0.0),
        Point2D(2.0, 0.0),
    )

    assert signed_polygon_area(polygon) == pytest.approx(0.0)


def test_signed_area_rejects_too_few_vertices():
    with pytest.raises(ValueError):
        signed_polygon_area((Point2D(0.0, 0.0), Point2D(1.0, 0.0)))


def test_signed_area_rejects_non_tuple_input():
    with pytest.raises(TypeError):
        signed_polygon_area([Point2D(0.0, 0.0), Point2D(1.0, 0.0), Point2D(0.0, 1.0)])
