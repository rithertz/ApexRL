import pygame
import pytest

from apexrl.track.geometry import Point2D
from apexrl.vehicle.dynamics import VehicleState
from apexrl.visualization.camera import Camera
from apexrl.visualization.drawing import (
    PurePursuitStyle,
    draw_pure_pursuit_diagnostics,
)


@pytest.fixture
def surface():
    return pygame.Surface((200, 200))


@pytest.fixture
def camera():
    return Camera(
        viewport_x=0,
        viewport_y=0,
        viewport_width=200,
        viewport_height=200,
        min_x=-10.0,
        max_x=10.0,
        min_y=-10.0,
        max_y=10.0,
        padding=10,
    )


def count_color(surface, color):
    pixels = pygame.surfarray.array3d(surface)

    return (
        (pixels[:, :, 0] == color[0])
        & (pixels[:, :, 1] == color[1])
        & (pixels[:, :, 2] == color[2])
    ).sum()


def test_diagnostics_draw_target(surface, camera):
    style = PurePursuitStyle()

    draw_pure_pursuit_diagnostics(
        surface,
        VehicleState(x=0.0, y=0.0),
        Point2D(5.0, 5.0),
        camera,
        style,
    )

    assert count_color(surface, style.target_color) > 0


def test_diagnostics_draw_connection(surface, camera):
    style = PurePursuitStyle()

    draw_pure_pursuit_diagnostics(
        surface,
        VehicleState(x=-5.0, y=0.0),
        Point2D(5.0, 0.0),
        camera,
        style,
    )

    assert count_color(surface, style.connection_color) > 0


def test_diagnostics_rejects_invalid_target(surface, camera):
    with pytest.raises(TypeError):
        draw_pure_pursuit_diagnostics(
            surface,
            VehicleState(),
            "invalid",
            camera,
        )


def test_diagnostics_rejects_invalid_state(surface, camera):
    with pytest.raises(TypeError):
        draw_pure_pursuit_diagnostics(
            surface,
            "invalid",
            Point2D(1.0, 1.0),
            camera,
        )


def test_diagnostics_rejects_invalid_style(surface, camera):
    with pytest.raises(TypeError):
        draw_pure_pursuit_diagnostics(
            surface,
            VehicleState(),
            Point2D(1.0, 1.0),
            camera,
            "invalid",
        )


def test_pure_pursuit_style_rejects_invalid_radius():
    with pytest.raises(ValueError):
        PurePursuitStyle(target_radius=0)
