import pygame
import pytest

from apexrl.application.state import ApplicationState
from apexrl.core.simulator import RacingSimulator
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
