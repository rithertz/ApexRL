import pygame
import pytest

from apexrl.track.geometry import Point2D
from apexrl.vehicle.dynamics import VehicleState
from apexrl.visualization.camera import Camera
from apexrl.visualization.drawing import (
    VehicleStyle,
    draw_trajectory,
    draw_vehicle,
)


@pytest.fixture
def surface():
    pygame.init()
    result = pygame.Surface((200, 200))
    result.fill((0, 0, 0))
    yield result
    pygame.quit()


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
    """Count pixels matching an RGB color."""
    pixels = pygame.surfarray.array3d(surface)
    return (
        (pixels[:, :, 0] == color[0])
        & (pixels[:, :, 1] == color[1])
        & (pixels[:, :, 2] == color[2])
    ).sum()


def test_draw_vehicle_renders_body(surface, camera):
    state = VehicleState(x=0.0, y=0.0, heading=0.0)

    draw_vehicle(surface, state, camera)

    assert count_color(surface, VehicleStyle().body_color) > 0


def test_draw_vehicle_renders_front_marker(surface, camera):
    style = VehicleStyle()
    state = VehicleState(x=0.0, y=0.0, heading=0.0)

    draw_vehicle(surface, state, camera, style)

    assert count_color(surface, style.front_marker_color) > 0


def test_draw_vehicle_renders_tyres(surface, camera):
    style = VehicleStyle()
    state = VehicleState(x=0.0, y=0.0, heading=0.0)

    draw_vehicle(surface, state, camera, style)

    assert count_color(surface, style.tyre_color) > 0


def test_draw_vehicle_renders_cockpit(surface, camera):
    style = VehicleStyle()
    state = VehicleState(x=0.0, y=0.0, heading=0.0)

    draw_vehicle(surface, state, camera, style)

    assert count_color(surface, style.glass_color) > 0


def test_draw_vehicle_renders_rear_wing_and_secondary_panels(
    surface,
    camera,
):
    style = VehicleStyle()
    state = VehicleState(x=0.0, y=0.0, heading=0.0)

    draw_vehicle(surface, state, camera, style)

    assert count_color(surface, style.secondary_color) > 0


def test_draw_vehicle_renders_shadow(surface, camera):
    style = VehicleStyle()
    state = VehicleState(x=0.0, y=0.0, heading=0.0)

    draw_vehicle(surface, state, camera, style)

    assert count_color(surface, style.shadow_color) > 0


def test_vehicle_style_uses_gt3_visual_envelope():
    style = VehicleStyle()

    assert style.length == pytest.approx(4.6)
    assert style.width == pytest.approx(2.0)


def test_vehicle_style_preserves_trajectory_configuration():
    style = VehicleStyle(trajectory_width=4)

    assert style.trajectory_width == 4
    assert style.trajectory_color == (123, 205, 183)


def test_vehicle_heading_changes_rendered_orientation(surface, camera):
    horizontal = pygame.Surface((200, 200))
    vertical = pygame.Surface((200, 200))
    horizontal.fill((0, 0, 0))
    vertical.fill((0, 0, 0))

    draw_vehicle(
        horizontal,
        VehicleState(x=0.0, y=0.0, heading=0.0),
        camera,
    )

    draw_vehicle(
        vertical,
        VehicleState(x=0.0, y=0.0, heading=1.5707963267948966),
        camera,
    )

    horizontal_pixels = pygame.surfarray.array3d(horizontal)
    vertical_pixels = pygame.surfarray.array3d(vertical)

    assert not (horizontal_pixels == vertical_pixels).all()


def test_draw_vehicle_does_not_modify_state(surface, camera):
    state = VehicleState(
        x=2.0,
        y=3.0,
        heading=0.5,
        speed=8.0,
        steering_angle=0.1,
    )

    original_state = state

    draw_vehicle(surface, state, camera)

    assert state == original_state


def test_draw_vehicle_rejects_invalid_surface(camera):
    with pytest.raises(TypeError):
        draw_vehicle(None, VehicleState(), camera)


def test_draw_vehicle_rejects_invalid_state(surface, camera):
    with pytest.raises(TypeError):
        draw_vehicle(surface, None, camera)


def test_draw_vehicle_rejects_invalid_camera(surface):
    with pytest.raises(TypeError):
        draw_vehicle(surface, VehicleState(), None)


def test_draw_vehicle_rejects_invalid_style(surface, camera):
    with pytest.raises(TypeError):
        draw_vehicle(surface, VehicleState(), camera, style="invalid")


def test_trajectory_renders_line(surface, camera):
    style = VehicleStyle()
    positions = (
        Point2D(-5.0, 0.0),
        Point2D(0.0, 0.0),
        Point2D(5.0, 0.0),
    )

    draw_trajectory(surface, positions, camera, style)

    assert count_color(surface, style.trajectory_color) > 0


def test_trajectory_renders_single_position(surface, camera):
    style = VehicleStyle()

    draw_trajectory(
        surface,
        (Point2D(0.0, 0.0),),
        camera,
        style,
    )

    assert count_color(surface, style.trajectory_color) > 0


def test_empty_trajectory_does_nothing(surface, camera):
    original_pixels = pygame.surfarray.array3d(surface).copy()

    draw_trajectory(surface, (), camera)

    assert (pygame.surfarray.array3d(surface) == original_pixels).all()


def test_trajectory_rejects_non_tuple_positions(surface, camera):
    with pytest.raises(TypeError):
        draw_trajectory(
            surface,
            [Point2D(0.0, 0.0)],
            camera,
        )


def test_trajectory_rejects_invalid_position(surface, camera):
    with pytest.raises(TypeError):
        draw_trajectory(
            surface,
            (Point2D(0.0, 0.0), "invalid"),
            camera,
        )


def test_trajectory_does_not_modify_positions(surface, camera):
    positions = (
        Point2D(-2.0, 1.0),
        Point2D(0.0, 2.0),
        Point2D(2.0, 1.0),
    )

    original_positions = positions

    draw_trajectory(surface, positions, camera)

    assert positions == original_positions


@pytest.mark.parametrize(
    "kwargs",
    [
        {"length": 0.0},
        {"width": -1.0},
        {"front_marker_radius": 0.0},
        {"length": float("inf")},
        {"width": float("nan")},
    ],
)
def test_vehicle_style_rejects_invalid_dimensions(kwargs):
    with pytest.raises(ValueError):
        VehicleStyle(**kwargs)


def test_vehicle_style_rejects_invalid_color():
    with pytest.raises(ValueError):
        VehicleStyle(body_color=(256, 0, 0))


def test_vehicle_style_rejects_invalid_line_width():
    with pytest.raises(ValueError):
        VehicleStyle(trajectory_width=0)


@pytest.mark.parametrize(
    "field_name",
    [
        "secondary_color",
        "glass_color",
        "tyre_color",
        "shadow_color",
        "highlight_color",
    ],
)
def test_vehicle_style_rejects_invalid_new_colors(field_name):
    with pytest.raises(ValueError):
        VehicleStyle(**{field_name: (256, 0, 0)})
