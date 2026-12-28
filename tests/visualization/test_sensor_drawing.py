"""Tests for ray-sensor visualization."""

from math import pi

import pygame
import pytest

from apexrl.sensors.ray_sensor_models import RangeReading, RayHit
from apexrl.track.geometry import Point2D
from apexrl.visualization import Camera, SensorStyle, draw_sensor_rays


@pytest.fixture
def camera():
    """Provide a predictable world-to-screen transformation."""
    return Camera(
        viewport_x=0,
        viewport_y=0,
        viewport_width=200,
        viewport_height=200,
        min_x=0.0,
        max_x=10.0,
        min_y=0.0,
        max_y=10.0,
        padding=0,
    )


@pytest.fixture
def surface():
    return pygame.Surface((200, 200))


def make_hit_reading(
    *,
    origin: Point2D | None = None,
    direction: Point2D | None = None,
    hit_point: Point2D | None = None,
    distance=3.0,
):
    """Create a valid reading containing exact hit metadata."""
    if origin is None:
        origin = Point2D(2.0, 2.0)

    if direction is None:
        direction = Point2D(1.0, 0.0)

    if hit_point is None:
        hit_point = Point2D(5.0, 2.0)

    return RangeReading(
        relative_angle=0.0,
        origin=origin,
        direction=direction,
        distance=distance,
        hit=True,
        hit_details=RayHit(
            point=hit_point,
            boundary="left",
            segment_index=0,
            distance=distance,
        ),
    )


def make_no_hit_reading(
    *,
    origin: Point2D | None = None,
    direction: Point2D | None = None,
    distance=2.0,
):
    """Create a valid reading with no intersection metadata."""
    if origin is None:
        origin = Point2D(2.0, 2.0)

    if direction is None:
        direction = Point2D(0.0, 1.0)

    return RangeReading(
        relative_angle=pi / 2,
        origin=origin,
        direction=direction,
        distance=distance,
        hit=False,
        hit_details=None,
    )


def test_hit_ray_uses_exact_intersection_point(
    surface,
    camera,
    monkeypatch,
):
    reading = make_hit_reading()
    line_calls = []

    def capture_line(surface, color, start, end, width):
        line_calls.append((color, start, end, width))

    monkeypatch.setattr(pygame.draw, "line", capture_line)
    monkeypatch.setattr(pygame.draw, "aaline", lambda *args: None)
    monkeypatch.setattr(pygame.draw, "circle", lambda *args: None)

    draw_sensor_rays(surface, (reading,), camera)

    assert len(line_calls) == 1

    _, start, end, _ = line_calls[0]

    assert start == (40, 160)
    assert end == (100, 160)


def test_no_hit_ray_ends_at_measured_range_limit(
    surface,
    camera,
    monkeypatch,
):
    reading = make_no_hit_reading()
    line_calls = []

    def capture_line(surface, color, start, end, width):
        line_calls.append((color, start, end, width))

    monkeypatch.setattr(pygame.draw, "line", capture_line)
    monkeypatch.setattr(pygame.draw, "aaline", lambda *args: None)
    monkeypatch.setattr(pygame.draw, "circle", lambda *args: None)

    draw_sensor_rays(surface, (reading,), camera)

    assert len(line_calls) == 1

    _, start, end, _ = line_calls[0]

    assert start == (40, 160)
    assert end == (40, 120)


def test_hit_and_no_hit_rays_use_distinct_colors(
    surface,
    camera,
    monkeypatch,
):
    readings = (
        make_hit_reading(),
        make_no_hit_reading(),
    )
    line_colors = []

    def capture_line(surface, color, start, end, width):
        line_colors.append(color)

    monkeypatch.setattr(pygame.draw, "line", capture_line)
    monkeypatch.setattr(pygame.draw, "aaline", lambda *args: None)
    monkeypatch.setattr(pygame.draw, "circle", lambda *args: None)

    style = SensorStyle()

    draw_sensor_rays(surface, readings, camera, style)

    assert line_colors == [
        style.hit_ray_color,
        style.no_hit_ray_color,
    ]


def test_hit_marker_is_drawn_only_for_hit_readings(
    surface,
    camera,
    monkeypatch,
):
    readings = (
        make_hit_reading(),
        make_no_hit_reading(),
    )
    circle_calls = []

    def capture_circle(surface, color, center, radius):
        circle_calls.append((color, center, radius))

    monkeypatch.setattr(pygame.draw, "line", lambda *args: None)
    monkeypatch.setattr(pygame.draw, "aaline", lambda *args: None)
    monkeypatch.setattr(pygame.draw, "circle", capture_circle)

    style = SensorStyle()

    draw_sensor_rays(surface, readings, camera, style)

    hit_markers = [call for call in circle_calls if call[0] == style.hit_marker_color]

    origin_markers = [call for call in circle_calls if call[0] == style.origin_marker_color]

    assert hit_markers == [(style.hit_marker_color, (100, 160), style.hit_marker_radius)]

    # Both readings share one origin, so it is marked only once.
    assert origin_markers == [(style.origin_marker_color, (40, 160), style.origin_marker_radius)]


def test_sensor_origin_offset_is_respected(
    surface,
    camera,
    monkeypatch,
):
    # The supplied origin is already offset from the vehicle reference point.
    reading = make_hit_reading(
        origin=Point2D(3.0, 2.0),
        hit_point=Point2D(5.0, 2.0),
        distance=2.0,
    )
    line_calls = []

    def capture_line(surface, color, start, end, width):
        line_calls.append((start, end))

    monkeypatch.setattr(pygame.draw, "line", capture_line)
    monkeypatch.setattr(pygame.draw, "aaline", lambda *args: None)
    monkeypatch.setattr(pygame.draw, "circle", lambda *args: None)

    draw_sensor_rays(surface, (reading,), camera)

    assert line_calls == [((60, 160), (100, 160))]


def test_arbitrary_number_of_readings_is_supported(
    surface,
    camera,
    monkeypatch,
):
    readings = (
        make_hit_reading(),
        make_no_hit_reading(),
        make_hit_reading(
            origin=Point2D(4.0, 4.0),
            hit_point=Point2D(6.0, 4.0),
            distance=2.0,
        ),
    )
    line_calls = []

    def capture_line(surface, color, start, end, width):
        line_calls.append((start, end))

    monkeypatch.setattr(pygame.draw, "line", capture_line)
    monkeypatch.setattr(pygame.draw, "aaline", lambda *args: None)
    monkeypatch.setattr(pygame.draw, "circle", lambda *args: None)

    draw_sensor_rays(surface, readings, camera)

    assert len(line_calls) == 3


def test_empty_readings_do_nothing(
    surface,
    camera,
    monkeypatch,
):
    def unexpected_call(*args):
        pytest.fail("No drawing operation should occur for empty readings.")

    monkeypatch.setattr(pygame.draw, "line", unexpected_call)
    monkeypatch.setattr(pygame.draw, "aaline", unexpected_call)
    monkeypatch.setattr(pygame.draw, "circle", unexpected_call)

    draw_sensor_rays(surface, (), camera)


def test_invalid_readings_container_is_rejected(surface, camera):
    with pytest.raises(TypeError):
        draw_sensor_rays(surface, [], camera)


def test_invalid_reading_element_is_rejected(surface, camera):
    with pytest.raises(TypeError):
        draw_sensor_rays(surface, (object(),), camera)


def test_invalid_surface_is_rejected(camera):
    with pytest.raises(TypeError):
        draw_sensor_rays(object(), (), camera)


def test_invalid_camera_is_rejected(surface):
    with pytest.raises(TypeError):
        draw_sensor_rays(surface, (), object())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ray_width": 0},
        {"ray_width": -1},
        {"hit_marker_radius": 0},
        {"origin_marker_radius": True},
        {"hit_ray_color": (256, 0, 0)},
        {"no_hit_ray_color": (1.5, 0, 0)},
        {"hit_marker_color": [255, 0, 0]},
    ],
)
def test_sensor_style_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        SensorStyle(**kwargs)


def test_sensor_style_is_immutable():
    from dataclasses import FrozenInstanceError

    style = SensorStyle()

    with pytest.raises(FrozenInstanceError):
        style.ray_width = 5
