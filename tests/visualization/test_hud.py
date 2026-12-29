from dataclasses import replace

import pygame
import pytest

from apexrl.application.state import ApplicationState, ApplicationStatus
from apexrl.core.simulator import RacingSimulator
from apexrl.models.simulation import TerminationReason
from apexrl.track.presets import create_oval_track
from apexrl.visualization.hud import HUDRenderer


@pytest.fixture
def pygame_surface():
    pygame.font.init()
    return pygame.Surface((1440, 900))


@pytest.fixture
def track():
    return create_oval_track()


@pytest.fixture
def snapshot(track):
    simulator = RacingSimulator(track)
    return simulator.reset()


@pytest.fixture
def application_state():
    return ApplicationState()


@pytest.fixture
def hud_renderer():
    return HUDRenderer()


def test_hud_renderer_can_be_created():
    renderer = HUDRenderer()

    assert renderer is not None


def test_render_draws_hud(
    hud_renderer,
    pygame_surface,
    snapshot,
    application_state,
    track,
):
    before = pygame.image.tobytes(pygame_surface, "RGB")

    hud_renderer.render(
        pygame_surface,
        snapshot,
        application_state,
        track_length=track.length,
        fps=60.0,
    )

    after = pygame.image.tobytes(pygame_surface, "RGB")

    assert before != after


def test_render_works_without_optional_fps(
    hud_renderer,
    pygame_surface,
    snapshot,
    application_state,
    track,
):
    hud_renderer.render(
        pygame_surface,
        snapshot,
        application_state,
        track_length=track.length,
    )


def test_font_cache_reuses_font_instances(hud_renderer):
    first_font = hud_renderer._font("Segoe UI", 16)
    second_font = hud_renderer._font("Segoe UI", 16)

    assert first_font is second_font


@pytest.mark.parametrize(
    "track_length",
    [0, -1, float("inf"), float("nan")],
)
def test_render_rejects_invalid_track_length(
    hud_renderer,
    pygame_surface,
    snapshot,
    application_state,
    track,
    track_length,
):
    with pytest.raises((TypeError, ValueError)):
        hud_renderer.render(
            pygame_surface,
            snapshot,
            application_state,
            track_length=track_length,
        )


@pytest.mark.parametrize(
    "fps",
    [-1, float("inf"), float("nan")],
)
def test_render_rejects_invalid_fps(
    hud_renderer,
    pygame_surface,
    snapshot,
    application_state,
    track,
    fps,
):
    with pytest.raises((TypeError, ValueError)):
        hud_renderer.render(
            pygame_surface,
            snapshot,
            application_state,
            track_length=track.length,
            fps=fps,
        )


@pytest.mark.parametrize(
    "margin",
    [-1, 0.5, "20"],
)
def test_render_rejects_invalid_margin(
    hud_renderer,
    pygame_surface,
    snapshot,
    application_state,
    track,
    margin,
):
    with pytest.raises((TypeError, ValueError)):
        hud_renderer.render(
            pygame_surface,
            snapshot,
            application_state,
            track_length=track.length,
            margin=margin,
        )


@pytest.mark.parametrize(
    ("application_status", "expected_text", "expected_color"),
    [
        ("running", "RUNNING", "success"),
        ("paused", "PAUSED", "warning"),
        ("terminated", "TERMINATED", "danger"),
    ],
)
def test_hud_resolves_application_lifecycle_status(
    snapshot,
    application_state,
    hud_renderer,
    application_status,
    expected_text,
    expected_color,
):
    from apexrl.application.state import ApplicationStatus

    state = replace(
        application_state,
        status=ApplicationStatus(application_status),
    )

    text, color = hud_renderer._status_display(
        snapshot,
        state,
        hud_renderer.theme,
    )

    assert text == expected_text
    assert color == getattr(hud_renderer.theme.palette, expected_color)


def test_hud_reports_simulation_termination_as_off_track(
    snapshot,
    application_state,
    hud_renderer,
):
    terminated_snapshot = replace(
        snapshot,
        on_track=False,
        terminated=True,
        termination_reason=TerminationReason.OFF_TRACK,
    )

    text, color = hud_renderer._status_display(
        terminated_snapshot,
        application_state,
        hud_renderer.theme,
    )

    assert text == "OFF TRACK"
    assert color == hud_renderer.theme.palette.danger


def test_application_termination_takes_precedence_over_simulation_status(
    snapshot,
    application_state,
    hud_renderer,
):
    terminated_snapshot = replace(
        snapshot,
        on_track=False,
        terminated=True,
        termination_reason=TerminationReason.OFF_TRACK,
    )

    terminated_state = application_state.transition_to(
        ApplicationStatus.TERMINATED,
    )

    text, color = hud_renderer._status_display(
        terminated_snapshot,
        terminated_state,
        hud_renderer.theme,
    )

    assert text == "TERMINATED"
    assert color == hud_renderer.theme.palette.danger


def test_render_rejects_oversized_track_length(
    hud_renderer,
    pygame_surface,
    snapshot,
    application_state,
):
    with pytest.raises(ValueError, match="track_length"):
        hud_renderer.render(
            pygame_surface,
            snapshot,
            application_state,
            track_length=10**10000,
        )


def test_render_rejects_oversized_fps(
    hud_renderer,
    pygame_surface,
    snapshot,
    application_state,
    track,
):
    with pytest.raises(ValueError, match="fps"):
        hud_renderer.render(
            pygame_surface,
            snapshot,
            application_state,
            track_length=track.length,
            fps=10**10000,
        )
