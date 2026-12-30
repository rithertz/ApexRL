"""Tests for PygameApplication construction and resource lifecycle."""

import os
import subprocess
import sys

import pygame
import pytest

from apexrl.application.pygame_app import PygameApplication
from apexrl.application.session import ApplicationSession
from apexrl.application.state import ApplicationStatus, CameraMode, DrivingMode
from apexrl.core.simulator import RacingSimulator
from apexrl.track.geometry import Point2D
from apexrl.track.track import Track


@pytest.fixture(autouse=True)
def pygame_cleanup(monkeypatch):
    """Use SDL dummy drivers and leave Pygame shut down after each test."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")

    pygame.quit()
    yield
    pygame.quit()


@pytest.fixture
def session():
    track = Track.from_centerline(
        (
            Point2D(0.0, 0.0),
            Point2D(20.0, 0.0),
            Point2D(20.0, 20.0),
            Point2D(0.0, 20.0),
        ),
        width=10.0,
        name="Pygame Application Test Track",
    )
    return ApplicationSession(RacingSimulator(track))


@pytest.fixture
def application(session):
    return PygameApplication(session)


def test_importing_module_does_not_initialize_pygame():
    code = """
import pygame
import apexrl.application.pygame_app

assert not pygame.get_init()
assert not pygame.display.get_init()
assert pygame.display.get_surface() is None
"""
    environment = os.environ.copy()
    environment["SDL_VIDEODRIVER"] = "dummy"
    environment["SDL_AUDIODRIVER"] = "dummy"

    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=environment,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_construction_does_not_initialize_pygame(application):
    assert not pygame.get_init()
    assert not pygame.display.get_init()
    assert pygame.display.get_surface() is None
    assert not application.initialized


def test_constructor_rejects_invalid_session():
    with pytest.raises(TypeError, match="ApplicationSession"):
        PygameApplication(object())


def test_constructor_rejects_invalid_config(session):
    with pytest.raises(TypeError, match="ApplicationConfig"):
        PygameApplication(session, config=object())


def test_initialization_creates_real_pygame_display(application):
    application._initialize()

    assert application.initialized
    assert pygame.get_init()
    assert pygame.display.get_init()

    surface = pygame.display.get_surface()
    assert surface is not None
    assert surface.get_size() == (1440, 900)


def test_shutdown_releases_pygame_resources(application):
    application._initialize()

    assert pygame.get_init()
    assert pygame.display.get_surface() is not None

    application._shutdown()

    assert not application.initialized
    assert not pygame.get_init()
    assert not pygame.display.get_init()
    assert pygame.display.get_surface() is None


def test_shutdown_is_idempotent(application):
    application._initialize()

    application._shutdown()
    application._shutdown()

    assert not application.initialized
    assert not pygame.get_init()
    assert pygame.display.get_surface() is None


def test_failed_display_creation_shuts_down_pygame(application, monkeypatch):
    def fail_display_creation(*args, **kwargs):
        raise RuntimeError("simulated display creation failure")

    monkeypatch.setattr(
        pygame.display,
        "set_mode",
        fail_display_creation,
    )

    with pytest.raises(RuntimeError, match="simulated display creation failure"):
        application._initialize()

    assert not application.initialized
    assert not pygame.get_init()
    assert not pygame.display.get_init()
    assert pygame.display.get_surface() is None


def post_key(application, key):
    """Post and process a single keyboard event."""
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key))
    return application._handle_events()


def test_window_close_requests_exit(application):
    application._initialize()

    pygame.event.post(pygame.event.Event(pygame.QUIT))

    assert application._handle_events() is False


def test_escape_requests_exit(application):
    application._initialize()

    assert post_key(application, pygame.K_ESCAPE) is False


def test_space_toggles_pause_and_resume(application):
    application._initialize()

    post_key(application, pygame.K_SPACE)
    assert application.session.status is ApplicationStatus.PAUSED

    post_key(application, pygame.K_SPACE)
    assert application.session.status is ApplicationStatus.RUNNING


def test_reset_restarts_session_and_camera(application):
    application._initialize()

    application.session.advance_frame(1.0 / 60.0)
    application._camera_rig.zoom_at((720, 450), 1.5)

    post_key(application, pygame.K_r)

    assert application.session.latest_snapshot.step_count == 0
    assert application.session.trajectory_history.__len__() == 1
    assert application._camera_rig.zoom == 1.0


def test_tab_switches_to_classical_when_agent_is_available(session):
    from apexrl.agents.classical_racing_agent import ClassicalRacingAgent

    session = ApplicationSession(
        session._simulator,
        classical_agent=ClassicalRacingAgent(),
    )
    application = PygameApplication(session)
    application._initialize()

    post_key(application, pygame.K_TAB)

    assert session.driving_mode is DrivingMode.CLASSICAL


def test_tab_without_classical_agent_keeps_manual_mode(application):
    application._initialize()

    post_key(application, pygame.K_TAB)

    assert application.session.driving_mode is DrivingMode.MANUAL


def test_tab_switches_back_to_manual(application):
    from apexrl.agents.classical_racing_agent import ClassicalRacingAgent

    session = ApplicationSession(
        application.session._simulator,
        classical_agent=ClassicalRacingAgent(),
    )
    application = PygameApplication(session)
    application._initialize()

    post_key(application, pygame.K_TAB)
    post_key(application, pygame.K_TAB)

    assert session.driving_mode is DrivingMode.MANUAL


def test_c_switches_camera_modes(application):
    application._initialize()

    post_key(application, pygame.K_c)
    assert application.session.camera_mode is CameraMode.FOLLOW

    post_key(application, pygame.K_c)
    assert application.session.camera_mode is CameraMode.OVERVIEW


@pytest.mark.parametrize(
    ("key", "attribute"),
    [
        (pygame.K_v, "_show_sensor_rays"),
        (pygame.K_t, "_show_trajectory"),
        (pygame.K_p, "_show_pursuit_diagnostics"),
    ],
)
def test_visibility_keys_toggle_flags(application, key, attribute):
    application._initialize()

    initial = getattr(application, attribute)

    post_key(application, key)

    assert getattr(application, attribute) is not initial

    post_key(application, key)

    assert getattr(application, attribute) is initial


def test_overview_mouse_wheel_zoom_uses_cursor_position(application, monkeypatch):
    application._initialize()

    monkeypatch.setattr(pygame.mouse, "get_pos", lambda: (300, 250))

    initial_zoom = application._camera_rig.zoom

    pygame.event.post(pygame.event.Event(pygame.MOUSEWHEEL, y=1, x=0))
    application._handle_events()

    assert application._camera_rig.zoom == pytest.approx(initial_zoom * 1.1)


def test_follow_mouse_wheel_zoom_is_independent(application, monkeypatch):
    application._initialize()
    application.session.set_camera_mode(CameraMode.FOLLOW)

    application._camera_rig.update_follow(
        Point2D(10.0, 5.0),
        0.0,
        0.0,
    )

    initial_overview_zoom = application._camera_rig.overview_zoom
    initial_follow_zoom = application._camera_rig.follow_zoom

    # Mouse position must not affect follow-mode zoom.
    monkeypatch.setattr(pygame.mouse, "get_pos", lambda: (100, 100))

    pygame.event.post(pygame.event.Event(pygame.MOUSEWHEEL, y=1, x=0))
    application._handle_events()

    assert application._camera_rig.overview_zoom == pytest.approx(initial_overview_zoom)
    assert application._camera_rig.follow_zoom == pytest.approx(initial_follow_zoom * 1.1)


def test_zero_mouse_wheel_delta_does_not_change_zoom(application):
    application._initialize()

    initial_zoom = application._camera_rig.zoom

    pygame.event.post(pygame.event.Event(pygame.MOUSEWHEEL, y=0, x=0))
    application._handle_events()

    assert application._camera_rig.zoom == initial_zoom


def test_poll_manual_control_uses_keyboard_input(application, monkeypatch):
    application._initialize()

    keys = {
        pygame.K_w: True,
        pygame.K_UP: False,
        pygame.K_s: False,
        pygame.K_DOWN: False,
        pygame.K_a: True,
        pygame.K_LEFT: False,
        pygame.K_d: False,
        pygame.K_RIGHT: False,
    }
    monkeypatch.setattr(pygame.key, "get_pressed", lambda: keys)

    control = application._poll_manual_control()

    assert control.throttle == 1.0
    assert control.steering == 1.0
    assert control.brake == 0.0


def test_poll_manual_control_returns_neutral_in_classical_mode(session, monkeypatch):
    from apexrl.agents.classical_racing_agent import ClassicalRacingAgent

    session = ApplicationSession(
        session._simulator,
        classical_agent=ClassicalRacingAgent(),
    )
    application = PygameApplication(session)
    application._initialize()
    session.set_driving_mode(DrivingMode.CLASSICAL)

    def unexpected_keyboard_poll():
        raise AssertionError("Keyboard should not be polled in classical mode.")

    monkeypatch.setattr(pygame.key, "get_pressed", unexpected_keyboard_poll)

    control = application._poll_manual_control()

    assert control.steering == 0.0
    assert control.throttle == 0.0
    assert control.brake == 0.0


def test_update_advances_session(application):
    application._initialize()

    initial_step = application.session.latest_snapshot.step_count

    application._update(1.0 / 60.0)

    assert application.session.latest_snapshot.step_count > initial_step


def test_update_does_not_advance_paused_session(application):
    application._initialize()
    application.session.pause()

    initial_step = application.session.latest_snapshot.step_count
    application._update(1.0 / 60.0)

    assert application.session.latest_snapshot.step_count == initial_step


def test_render_draws_current_frame(application):
    application._initialize()

    application._render(fps=60.0)

    assert pygame.display.get_surface() is not None


def test_render_works_in_follow_mode(application):
    application._initialize()
    application.session.set_camera_mode(CameraMode.FOLLOW)

    application._render(fps=60.0)

    assert pygame.display.get_surface() is not None


def test_run_shuts_down_after_exit_request(application, monkeypatch):
    monkeypatch.setattr(
        application,
        "_handle_events",
        lambda: False,
    )

    application.run()

    assert application.initialized is False
    assert pygame.display.get_init() is False


def test_run_shuts_down_if_render_raises(application, monkeypatch):
    application._initialize()

    def fail_render(*args, **kwargs):
        raise RuntimeError("Simulated rendering failure")

    monkeypatch.setattr(application, "_render", fail_render)

    # run() initializes the application itself, so shut down the
    # manually initialized instance before exercising run().
    application._shutdown()

    with pytest.raises(RuntimeError, match="Simulated rendering failure"):
        application.run()

    assert application.initialized is False
    assert pygame.display.get_init() is False


def test_follow_camera_initializes_when_mode_is_selected(application):
    application._initialize()

    post_key(application, pygame.K_c)
    application._update(1.0 / 60.0)

    assert application._camera_rig.follow_position is not None
    assert application._camera_rig.follow_heading is not None


def test_camera_transition_starts_from_current_camera(application):
    application._initialize()

    original_camera = application._current_camera

    post_key(application, pygame.K_c)

    assert application._camera_transition_start is original_camera
    assert application._camera_transition_elapsed == 0.0


def test_camera_transition_progresses_with_frame_delta(application):
    application._initialize()

    post_key(application, pygame.K_c)
    application._update(0.1)

    assert application._camera_transition_elapsed == pytest.approx(0.1)


def test_camera_transition_finishes_after_duration(application):
    application._initialize()

    post_key(application, pygame.K_c)

    application._update(0.2)
    application._update(0.2)

    application._render()

    assert application._camera_transition_start is None
    assert application._camera_transition_elapsed == 0.0


def test_camera_transition_can_be_reversed_mid_transition(application):
    application._initialize()

    post_key(application, pygame.K_c)
    application._update(0.1)
    application._render()

    intermediate_camera = application._current_camera

    post_key(application, pygame.K_c)

    assert application.session.camera_mode is CameraMode.OVERVIEW
    assert application._camera_transition_start is intermediate_camera
    assert application._camera_transition_elapsed == 0.0


def test_render_uses_follow_camera_after_transition(application):
    application._initialize()

    post_key(application, pygame.K_c)
    application._update(0.5)
    application._render()

    snapshot = application.session.latest_snapshot
    vehicle_position = Point2D(
        snapshot.vehicle_state.x,
        snapshot.vehicle_state.y,
    )

    screen_position = application._current_camera.world_to_screen(vehicle_position)

    assert screen_position == pytest.approx(
        application._camera_rig.follow_anchor,
        abs=0.1,
    )


def test_reset_cancels_camera_transition(application):
    application._initialize()

    post_key(application, pygame.K_c)
    application._update(0.1)

    post_key(application, pygame.K_r)

    assert application._camera_transition_start is None
    assert application._camera_transition_elapsed == 0.0
    assert application._current_camera == application._camera_rig.get_camera()


def test_switching_camera_modes_preserves_independent_zoom(application):
    application._initialize()

    application._camera_rig.zoom_at((720, 450), 1.5)
    application._camera_rig.zoom_follow(2.0)

    post_key(application, pygame.K_c)

    assert application._camera_rig.overview_zoom == pytest.approx(1.5)
    assert application._camera_rig.follow_zoom == pytest.approx(2.0)

    post_key(application, pygame.K_c)

    assert application._camera_rig.overview_zoom == pytest.approx(1.5)
    assert application._camera_rig.follow_zoom == pytest.approx(2.0)


def test_follow_zoom_does_not_modify_overview_framing(application):
    application._initialize()

    overview_before = application._camera_rig.get_camera()

    application._camera_rig.update_follow(
        Point2D(10.0, 5.0),
        0.0,
        0.0,
    )
    application._camera_rig.zoom_follow(2.0)

    overview_after = application._camera_rig.get_camera()

    assert overview_after.center == overview_before.center
    assert overview_after.world_width == pytest.approx(overview_before.world_width)
    assert overview_after.world_height == pytest.approx(overview_before.world_height)


def test_window_is_created_as_resizable(application):
    application._initialize()

    assert pygame.display.get_surface() is not None


def test_resize_updates_camera_viewport(application):
    application._initialize()

    pygame.event.post(
        pygame.event.Event(
            pygame.VIDEORESIZE,
            w=1200,
            h=700,
        )
    )
    application._handle_events()

    assert application._camera_rig.viewport == (0, 0, 1200, 700)
    assert application._screen.get_size() == (1200, 700)


def test_resize_preserves_independent_zoom_levels(application):
    application._initialize()

    application._camera_rig.zoom_at((720, 450), 1.5)
    application._camera_rig.zoom_follow(2.0)

    pygame.event.post(
        pygame.event.Event(
            pygame.VIDEORESIZE,
            w=1200,
            h=700,
        )
    )
    application._handle_events()

    assert application._camera_rig.overview_zoom == pytest.approx(1.5)
    assert application._camera_rig.follow_zoom == pytest.approx(2.0)


def test_resize_cancels_active_camera_transition(application):
    application._initialize()

    post_key(application, pygame.K_c)
    application._update(0.1)

    pygame.event.post(
        pygame.event.Event(
            pygame.VIDEORESIZE,
            w=1200,
            h=700,
        )
    )
    application._handle_events()

    assert application._camera_transition_start is None
    assert application._camera_transition_elapsed == 0.0
    assert application._current_camera.viewport_width == 1200
    assert application._current_camera.viewport_height == 700


def test_resize_preserves_follow_tracking(application):
    application._initialize()

    application._camera_rig.update_follow(
        Point2D(10.0, 5.0),
        0.5,
        0.0,
    )

    original_position = application._camera_rig.follow_position
    original_heading = application._camera_rig.follow_heading

    pygame.event.post(
        pygame.event.Event(
            pygame.VIDEORESIZE,
            w=1200,
            h=700,
        )
    )
    application._handle_events()

    assert application._camera_rig.follow_position == original_position
    assert application._camera_rig.follow_heading == original_heading


def test_application_config_starts_maximized_by_default():
    from apexrl.application.config import ApplicationConfig

    config = ApplicationConfig()

    assert config.start_maximized is True


def test_application_config_can_disable_maximized_startup():
    from apexrl.application.config import ApplicationConfig

    config = ApplicationConfig(start_maximized=False)

    assert config.start_maximized is False


def test_application_config_rejects_invalid_maximized_setting():
    from apexrl.application.config import ApplicationConfig

    with pytest.raises(ValueError, match="start_maximized"):
        ApplicationConfig(start_maximized=1)
