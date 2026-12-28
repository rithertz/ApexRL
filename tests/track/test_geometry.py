"""Tests for ApexRL 2D geometry primitives."""

import pytest

from apexrl.track.geometry import (
    Point2D,
    PointPolygonClassification,
    add,
    classify_point_in_polygon,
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


# ---------------------------------------------------------------------------
# Point-in-polygon classification
# ---------------------------------------------------------------------------


@pytest.fixture
def square_polygon():
    """A 10 m by 10 m counterclockwise square."""
    return (
        Point2D(0.0, 0.0),
        Point2D(10.0, 0.0),
        Point2D(10.0, 10.0),
        Point2D(0.0, 10.0),
    )


@pytest.fixture
def concave_polygon():
    """A counterclockwise L-shaped polygon."""
    return (
        Point2D(0.0, 0.0),
        Point2D(10.0, 0.0),
        Point2D(10.0, 3.0),
        Point2D(3.0, 3.0),
        Point2D(3.0, 10.0),
        Point2D(0.0, 10.0),
    )


def test_polygon_classification_inside_convex_polygon(square_polygon):
    result = classify_point_in_polygon(Point2D(5.0, 5.0), square_polygon)

    assert result is PointPolygonClassification.INSIDE


@pytest.mark.parametrize(
    "point",
    [
        Point2D(15.0, 5.0),
        Point2D(-5.0, 5.0),
        Point2D(5.0, 15.0),
        Point2D(5.0, -5.0),
    ],
)
def test_polygon_classification_outside_convex_polygon(square_polygon, point):
    result = classify_point_in_polygon(point, square_polygon)

    assert result is PointPolygonClassification.OUTSIDE


@pytest.mark.parametrize(
    "point",
    [
        Point2D(0.0, 5.0),
        Point2D(10.0, 5.0),
        Point2D(5.0, 0.0),
        Point2D(5.0, 10.0),
        Point2D(0.0, 0.0),
        Point2D(10.0, 0.0),
        Point2D(10.0, 10.0),
        Point2D(0.0, 10.0),
    ],
)
def test_polygon_classification_on_square_boundary(square_polygon, point):
    result = classify_point_in_polygon(
        point,
        square_polygon,
        tolerance=0.0,
    )

    assert result is PointPolygonClassification.BOUNDARY


def test_polygon_classification_inside_concave_polygon(concave_polygon):
    points = (
        Point2D(1.0, 1.0),
        Point2D(8.0, 1.0),
        Point2D(1.0, 8.0),
    )

    for point in points:
        assert (
            classify_point_in_polygon(point, concave_polygon) is PointPolygonClassification.INSIDE
        )


@pytest.mark.parametrize(
    "point",
    [
        Point2D(5.0, 5.0),
        Point2D(8.0, 8.0),
        Point2D(4.0, 7.0),
    ],
)
def test_polygon_classification_outside_concave_indentation(
    concave_polygon,
    point,
):
    result = classify_point_in_polygon(point, concave_polygon)

    assert result is PointPolygonClassification.OUTSIDE


@pytest.mark.parametrize(
    "point",
    [
        Point2D(3.0, 5.0),
        Point2D(5.0, 3.0),
    ],
)
def test_polygon_classification_on_concave_edges(concave_polygon, point):
    result = classify_point_in_polygon(
        point,
        concave_polygon,
        tolerance=0.0,
    )

    assert result is PointPolygonClassification.BOUNDARY


def test_polygon_classification_on_diagonal_boundary_with_zero_tolerance():
    polygon = (
        Point2D(0.0, 0.0),
        Point2D(4.0, 4.0),
        Point2D(0.0, 8.0),
    )

    result = classify_point_in_polygon(
        Point2D(2.0, 2.0),
        polygon,
        tolerance=0.0,
    )

    assert result is PointPolygonClassification.BOUNDARY


@pytest.mark.parametrize(
    ("point", "expected"),
    [
        (Point2D(5.0, 0.0005), PointPolygonClassification.BOUNDARY),
        (Point2D(5.0, 0.0010), PointPolygonClassification.BOUNDARY),
        (Point2D(5.0, 0.0015), PointPolygonClassification.INSIDE),
        (Point2D(5.0, -0.0015), PointPolygonClassification.OUTSIDE),
    ],
)
def test_polygon_classification_respects_euclidean_tolerance(
    square_polygon,
    point,
    expected,
):
    result = classify_point_in_polygon(
        point,
        square_polygon,
        tolerance=0.001,
    )

    assert result is expected


def test_polygon_classification_uses_euclidean_distance_near_vertex(
    square_polygon,
):
    # Distance from the lower-left vertex is exactly 0.0005 m.
    point = Point2D(-0.0003, -0.0004)

    result = classify_point_in_polygon(
        point,
        square_polygon,
        tolerance=0.001,
    )

    assert result is PointPolygonClassification.BOUNDARY


def test_polygon_classification_point_beyond_vertex_tolerance(square_polygon):
    point = Point2D(-0.0012, -0.0016)

    result = classify_point_in_polygon(
        point,
        square_polygon,
        tolerance=0.001,
    )

    assert result is PointPolygonClassification.OUTSIDE


def test_polygon_classification_accepts_zero_tolerance(square_polygon):
    result = classify_point_in_polygon(
        Point2D(5.0, 5.0),
        square_polygon,
        tolerance=0.0,
    )

    assert result is PointPolygonClassification.INSIDE


def test_polygon_classification_is_independent_of_winding(square_polygon):
    clockwise_polygon = tuple(reversed(square_polygon))

    points = (
        Point2D(5.0, 5.0),
        Point2D(15.0, 5.0),
        Point2D(0.0, 5.0),
    )

    for point in points:
        ccw_result = classify_point_in_polygon(point, square_polygon)
        cw_result = classify_point_in_polygon(point, clockwise_polygon)

        assert ccw_result is cw_result


def test_polygon_classification_handles_closing_edge(square_polygon):
    point = Point2D(0.0, 5.0)

    result = classify_point_in_polygon(
        point,
        square_polygon,
        tolerance=0.0,
    )

    assert result is PointPolygonClassification.BOUNDARY


def test_polygon_classification_is_deterministic(square_polygon):
    point = Point2D(5.0, 5.0)

    results = [classify_point_in_polygon(point, square_polygon) for _ in range(10)]

    assert all(result is PointPolygonClassification.INSIDE for result in results)


@pytest.mark.parametrize(
    ("point", "expected"),
    [
        (Point2D(5.0, 5.0), PointPolygonClassification.INSIDE),
        (Point2D(15.0, 5.0), PointPolygonClassification.OUTSIDE),
        (Point2D(0.0, 5.0), PointPolygonClassification.BOUNDARY),
    ],
)
def test_polygon_classification_is_translation_invariant(
    square_polygon,
    point,
    expected,
):
    translation = Point2D(1000.0, -2000.0)

    translated_polygon = tuple(add(vertex, translation) for vertex in square_polygon)
    translated_point = add(point, translation)

    original_result = classify_point_in_polygon(
        point,
        square_polygon,
    )
    translated_result = classify_point_in_polygon(
        translated_point,
        translated_polygon,
    )

    assert original_result is expected
    assert translated_result is expected


@pytest.mark.parametrize(
    "tolerance",
    [
        -1.0,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        "invalid",
    ],
)
def test_polygon_classification_rejects_invalid_tolerance(
    square_polygon,
    tolerance,
):
    with pytest.raises(ValueError):
        classify_point_in_polygon(
            Point2D(5.0, 5.0),
            square_polygon,
            tolerance=tolerance,
        )


def test_polygon_classification_rejects_non_point_query():
    polygon = (
        Point2D(0.0, 0.0),
        Point2D(10.0, 0.0),
        Point2D(10.0, 10.0),
    )

    with pytest.raises(TypeError):
        classify_point_in_polygon((5.0, 5.0), polygon)


def test_polygon_classification_rejects_non_tuple_polygon():
    polygon = [
        Point2D(0.0, 0.0),
        Point2D(10.0, 0.0),
        Point2D(10.0, 10.0),
    ]

    with pytest.raises(TypeError):
        classify_point_in_polygon(Point2D(5.0, 5.0), polygon)


def test_polygon_classification_rejects_too_few_vertices():
    polygon = (
        Point2D(0.0, 0.0),
        Point2D(10.0, 0.0),
    )

    with pytest.raises(ValueError):
        classify_point_in_polygon(Point2D(5.0, 5.0), polygon)


def test_polygon_classification_rejects_non_point_vertex():
    polygon = (
        Point2D(0.0, 0.0),
        (10.0, 0.0),
        Point2D(10.0, 10.0),
    )

    with pytest.raises(TypeError):
        classify_point_in_polygon(Point2D(5.0, 5.0), polygon)


def test_polygon_classification_rejects_degenerate_edge():
    polygon = (
        Point2D(0.0, 0.0),
        Point2D(10.0, 0.0),
        Point2D(10.0, 0.0),
        Point2D(0.0, 10.0),
    )

    with pytest.raises(ValueError):
        classify_point_in_polygon(Point2D(5.0, 5.0), polygon)
