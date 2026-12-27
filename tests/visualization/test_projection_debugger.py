"""Tests for the ApexRL centreline projection debugger."""

import pygame
import pytest

from apexrl.track import Point2D
from apexrl.visualization.projection_debugger import (
    DEFAULT_MOVEMENT_SPEED,
    FAST_MOVEMENT_MULTIPLIER,
    MAX_MOVEMENT_SPEED,
    MIN_MOVEMENT_SPEED,
    MOVEMENT_SPEED_INCREMENT,
    DebugCamera,
    ProjectionDebugger,
    create_camera,
    create_demo_track,
    select_visible_alternatives,
)


@pytest.fixture
def camera():
    return DebugCamera(
        viewport_x=100,
        viewport_y=50,
        viewport_width=800,
        viewport_height=600,
        min_x=0.0,
        max_x=100.0,
        min_y=0.0,
        max_y=50.0,
        padding=20,
    )


@pytest.fixture
def bare_app():
    """Construct the application state without opening a Pygame window."""
    app = ProjectionDebugger.__new__(ProjectionDebugger)
    app.running = True
    app.show_candidates = True
    app.show_all_candidates = False
    app.show_help = True
    app.initial_vehicle_position = Point2D(0.0, -22.0)
    app.vehicle_position = app.initial_vehicle_position
    app.movement_speed = DEFAULT_MOVEMENT_SPEED
    app.velocity_x = 0.0
    app.velocity_y = 0.0
    return app


def test_camera_preserves_world_aspect_ratio(camera):
    assert camera.rendered_width / camera.rendered_height == pytest.approx(2.0)


def test_camera_maps_world_x_to_screen_right(camera):
    left = camera.world_to_screen(Point2D(0.0, 25.0))
    right = camera.world_to_screen(Point2D(100.0, 25.0))
    assert right[0] > left[0]
    assert right[1] == left[1]


def test_camera_maps_world_y_up_to_screen_up(camera):
    lower = camera.world_to_screen(Point2D(50.0, 0.0))
    upper = camera.world_to_screen(Point2D(50.0, 50.0))
    assert upper[1] < lower[1]
    assert upper[0] == lower[0]


def test_camera_centres_world_inside_viewport(camera):
    centre = camera.world_to_screen(Point2D(50.0, 25.0))
    assert centre == pytest.approx((500, 350), abs=1)


def test_camera_rejects_invalid_viewport_dimensions():
    with pytest.raises(ValueError, match="positive"):
        DebugCamera(
            viewport_x=0,
            viewport_y=0,
            viewport_width=0,
            viewport_height=100,
            min_x=0.0,
            max_x=10.0,
            min_y=0.0,
            max_y=10.0,
        )


def test_camera_rejects_invalid_world_bounds():
    with pytest.raises(ValueError, match="positive area"):
        DebugCamera(
            viewport_x=0,
            viewport_y=0,
            viewport_width=800,
            viewport_height=600,
            min_x=10.0,
            max_x=10.0,
            min_y=0.0,
            max_y=10.0,
        )


def test_camera_rejects_non_finite_world_bounds():
    with pytest.raises(ValueError, match="finite"):
        DebugCamera(
            viewport_x=0,
            viewport_y=0,
            viewport_width=800,
            viewport_height=600,
            min_x=0.0,
            max_x=float("inf"),
            min_y=0.0,
            max_y=10.0,
        )


def test_camera_rejects_excessive_padding():
    with pytest.raises(ValueError, match="no usable viewport"):
        DebugCamera(
            viewport_x=0,
            viewport_y=0,
            viewport_width=100,
            viewport_height=100,
            min_x=0.0,
            max_x=10.0,
            min_y=0.0,
            max_y=10.0,
            padding=50,
        )


def test_camera_rejects_negative_world_margin():
    track = create_demo_track()
    with pytest.raises(ValueError, match="world_margin"):
        create_camera(track, viewport=(0, 0, 800, 600), world_margin=-0.1)


def test_create_camera_fits_boundaries_within_viewport():
    track = create_demo_track()
    camera = create_camera(track, viewport=(370, 48, 1230, 852))

    for point in track.left_boundary + track.right_boundary:
        screen_x, screen_y = camera.world_to_screen(point)
        assert camera.viewport_x + camera.padding - 1 <= screen_x
        assert screen_x <= (camera.viewport_x + camera.viewport_width - camera.padding + 1)
        assert camera.viewport_y + camera.padding - 1 <= screen_y
        assert screen_y <= (camera.viewport_y + camera.viewport_height - camera.padding + 1)


def test_camera_margin_keeps_off_track_area_visible():
    track = create_demo_track()
    camera = create_camera(track, viewport=(340, 42, 1020, 758))
    # Camera world bounds should extend beyond the track boundary bounds.
    track_min_x = min(p.x for p in track.left_boundary + track.right_boundary)
    track_max_x = max(p.x for p in track.left_boundary + track.right_boundary)
    assert camera.min_x < track_min_x
    assert camera.max_x > track_max_x


def test_create_demo_track_has_96_segments():
    track = create_demo_track()
    assert len(track.centerline) == 96
    assert len(track.segment_lengths) == 96


def test_create_demo_track_is_deterministic():
    first = create_demo_track()
    second = create_demo_track()
    assert first.centerline == second.centerline
    assert first.left_boundary == second.left_boundary
    assert first.right_boundary == second.right_boundary


def test_default_candidate_view_shows_two_alternatives():
    candidates = create_demo_track().project_candidates(Point2D(0.0, -22.0))
    visible = select_visible_alternatives(
        candidates,
        show_candidates=True,
        show_all_candidates=False,
    )
    assert visible == candidates[1:3]


def test_all_candidate_view_shows_every_alternative():
    candidates = create_demo_track().project_candidates(Point2D(0.0, -22.0))
    visible = select_visible_alternatives(
        candidates,
        show_candidates=True,
        show_all_candidates=True,
    )
    assert visible == candidates[1:]
    assert len(visible) == len(candidates) - 1


def test_hidden_candidate_view_shows_none_even_if_all_flag_is_true():
    candidates = create_demo_track().project_candidates(Point2D(0.0, -22.0))
    assert (
        select_visible_alternatives(
            candidates,
            show_candidates=False,
            show_all_candidates=True,
        )
        == ()
    )


def test_candidate_view_never_includes_nearest_projection():
    candidates = create_demo_track().project_candidates(Point2D(0.0, -22.0))
    visible = select_visible_alternatives(
        candidates,
        show_candidates=True,
        show_all_candidates=True,
    )
    assert candidates[0] not in visible


def test_c_key_toggles_candidates_off(bare_app):
    bare_app.handle_keydown(pygame.K_c)
    assert bare_app.show_candidates is False


def test_c_key_reenables_default_two_candidate_mode(bare_app):
    bare_app.show_all_candidates = True
    bare_app.handle_keydown(pygame.K_c)
    assert bare_app.show_candidates is False
    bare_app.handle_keydown(pygame.K_c)
    assert bare_app.show_candidates is True
    assert bare_app.show_all_candidates is False


def test_v_key_enables_all_candidates_even_after_c_disabled_them(bare_app):
    bare_app.show_candidates = False
    bare_app.handle_keydown(pygame.K_v)
    assert bare_app.show_candidates is True
    assert bare_app.show_all_candidates is True


def test_v_key_toggles_from_all_back_to_two_alternatives(bare_app):
    bare_app.handle_keydown(pygame.K_v)
    assert bare_app.show_all_candidates is True
    bare_app.handle_keydown(pygame.K_v)
    assert bare_app.show_candidates is True
    assert bare_app.show_all_candidates is False


def test_v_restores_all_candidates_after_c_hides_them(bare_app):
    bare_app.handle_keydown(pygame.K_v)
    bare_app.handle_keydown(pygame.K_c)
    assert bare_app.show_candidates is False
    bare_app.handle_keydown(pygame.K_v)
    assert bare_app.show_candidates is True
    assert bare_app.show_all_candidates is True


def test_h_key_toggles_help(bare_app):
    bare_app.handle_keydown(pygame.K_h)
    assert bare_app.show_help is False
    bare_app.handle_keydown(pygame.K_h)
    assert bare_app.show_help is True


def test_escape_stops_application(bare_app):
    bare_app.handle_keydown(pygame.K_ESCAPE)
    assert bare_app.running is False


def test_speed_increases_by_configured_increment(bare_app):
    initial = bare_app.movement_speed
    bare_app.handle_keydown(pygame.K_EQUALS)
    assert bare_app.movement_speed == pytest.approx(initial + MOVEMENT_SPEED_INCREMENT)


def test_speed_is_clamped_at_maximum(bare_app):
    bare_app.movement_speed = MAX_MOVEMENT_SPEED
    bare_app.handle_keydown(pygame.K_EQUALS)
    assert bare_app.movement_speed == MAX_MOVEMENT_SPEED


def test_speed_is_clamped_at_minimum(bare_app):
    bare_app.movement_speed = MIN_MOVEMENT_SPEED
    bare_app.handle_keydown(pygame.K_MINUS)
    assert bare_app.movement_speed == MIN_MOVEMENT_SPEED


def test_motion_accelerates_towards_requested_direction(bare_app):
    initial_x = bare_app.vehicle_position.x
    bare_app.update_motion(1.0, 0.0, fast_mode=False, dt=0.1)
    assert bare_app.velocity_x > 0.0
    assert bare_app.vehicle_position.x > initial_x


def test_motion_is_slower_than_target_during_acceleration(bare_app):
    bare_app.update_motion(1.0, 0.0, fast_mode=False, dt=0.1)
    assert bare_app.velocity_x < bare_app.movement_speed


def test_fast_mode_has_higher_target_speed(bare_app):
    for _ in range(15):
        bare_app.update_motion(1.0, 0.0, fast_mode=True, dt=0.1)
    assert bare_app.velocity_x == pytest.approx(bare_app.movement_speed * FAST_MOVEMENT_MULTIPLIER)


def test_diagonal_motion_is_normalised(bare_app):
    bare_app.update_motion(1.0, 1.0, fast_mode=False, dt=1.0)
    speed = (bare_app.velocity_x**2 + bare_app.velocity_y**2) ** 0.5
    assert speed == pytest.approx(bare_app.movement_speed)


def test_releasing_direction_decelerates_to_zero(bare_app):
    bare_app.update_motion(1.0, 0.0, fast_mode=False, dt=0.5)
    previous_speed = abs(bare_app.velocity_x)
    bare_app.update_motion(0.0, 0.0, fast_mode=False, dt=0.1)
    assert abs(bare_app.velocity_x) < previous_speed


def test_motion_rejects_negative_dt(bare_app):
    with pytest.raises(ValueError, match="dt"):
        bare_app.update_motion(1.0, 0.0, fast_mode=False, dt=-0.1)


def test_motion_rejects_non_finite_dt(bare_app):
    with pytest.raises(ValueError, match="dt"):
        bare_app.update_motion(1.0, 0.0, fast_mode=False, dt=float("nan"))


def test_reset_restores_position_and_velocity(bare_app):
    bare_app.vehicle_position = Point2D(10.0, 12.0)
    bare_app.velocity_x = 5.0
    bare_app.velocity_y = -3.0
    bare_app.reset_vehicle()
    assert bare_app.vehicle_position == bare_app.initial_vehicle_position
    assert bare_app.velocity_x == 0.0
    assert bare_app.velocity_y == 0.0
