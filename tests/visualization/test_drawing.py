"""Tests for Pygame track drawing utilities."""

import pygame
import pytest

from apexrl.track import Point2D, create_oval_track
from apexrl.visualization import Camera
from apexrl.visualization.drawing import TrackStyle, draw_track


@pytest.fixture
def track():
    return create_oval_track()


@pytest.fixture
def camera(track):
    return Camera.from_track(
        track,
        viewport=(0, 0, 800, 600),
        padding=30,
    )


@pytest.fixture
def surface():
    return pygame.Surface((800, 600))


@pytest.fixture
def style():
    return TrackStyle()


def world_pixel(camera, point):
    """Convert a world-space point to a surface pixel coordinate."""

    x, y = camera.world_to_screen(point)
    return round(x), round(y)


def test_draw_track_fills_background(surface, track, camera, style):
    draw_track(surface, track, camera, style)

    assert surface.get_at((0, 0))[:3] == style.background_color


def test_draw_track_creates_inner_hole(surface, track, camera, style):
    draw_track(surface, track, camera, style)

    center_pixel = world_pixel(camera, track.centerline[0])
    inner_pixel = world_pixel(camera, Point2D(0, 0))

    # The centre of the oval is inside the inner boundary.
    assert surface.get_at(inner_pixel)[:3] == style.background_color

    # The centreline itself is not background.
    assert surface.get_at(center_pixel)[:3] != style.background_color


def test_draw_track_renders_road_surface(surface, track, camera, style):
    draw_track(surface, track, camera, style)

    # This point is on the road between the inner and outer boundaries.
    road_pixel = world_pixel(camera, Point2D(47, 0))

    assert surface.get_at(road_pixel)[:3] == style.road_color


def test_draw_track_is_repeatable(surface, track, camera, style):
    draw_track(surface, track, camera, style)
    first_result = pygame.image.tobytes(surface, "RGB")

    draw_track(surface, track, camera, style)
    second_result = pygame.image.tobytes(surface, "RGB")

    assert first_result == second_result


def test_draw_track_does_not_modify_track(track, camera, surface):
    original_centerline = track.centerline
    original_boundaries = (
        track.left_boundary,
        track.right_boundary,
    )

    draw_track(surface, track, camera)

    assert track.centerline == original_centerline
    assert (track.left_boundary, track.right_boundary) == original_boundaries


def test_draw_track_rejects_invalid_surface(track, camera):
    with pytest.raises(TypeError, match="surface"):
        draw_track(None, track, camera)


def test_draw_track_rejects_invalid_track(surface, camera):
    with pytest.raises(TypeError, match="track"):
        draw_track(surface, None, camera)


def test_draw_track_rejects_invalid_camera(surface, track):
    with pytest.raises(TypeError, match="camera"):
        draw_track(surface, track, None)


def test_draw_track_rejects_invalid_style(surface, track, camera):
    with pytest.raises(TypeError, match="style"):
        draw_track(surface, track, camera, style="invalid")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"background_color": (0, 0)},
        {"road_color": (0, 0, 0, 255)},
        {"boundary_color": (-1, 0, 0)},
        {"centerline_color": (0, 0, 256)},
        {"background_color": (True, 0, 0)},
        {"boundary_width": 0},
        {"centerline_width": -1},
        {"boundary_width": True},
        {"centerline_dash_length": 0},
        {"centerline_gap_length": -1},
        {"centerline_dash_length": float("inf")},
        {"centerline_gap_length": float("nan")},
    ],
)
def test_track_style_rejects_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        TrackStyle(**kwargs)


def test_track_style_is_immutable(style):
    with pytest.raises(AttributeError):
        style.road_color = (0, 0, 0)
