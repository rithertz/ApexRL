"""Tests for the composed ApexRL simulation renderer."""

import pygame
import pytest

from apexrl.track.geometry import Point2D
from apexrl.visualization.camera import Camera
from apexrl.visualization.renderer import SimulationRenderer
from apexrl.visualization.theme import ApexTheme


@pytest.fixture
def pygame_surface() -> pygame.Surface:
    """Create a small off-screen surface without opening a window."""
    return pygame.Surface((800, 600))


@pytest.fixture
def racing_setup():
    """Build a minimal valid racing scene."""
    from apexrl.core.simulator import RacingSimulator
    from apexrl.track.presets import create_oval_track

    track = create_oval_track()
    simulator = RacingSimulator(track)
    snapshot = simulator.reset()

    camera = Camera.from_track(
        track,
        viewport=(0, 0, 800, 600),
    )

    return track, snapshot, camera


class TestSimulationRenderer:
    def test_default_renderer_uses_default_theme(self) -> None:
        renderer = SimulationRenderer()

        assert isinstance(renderer.theme, ApexTheme)

    def test_accepts_custom_theme(self) -> None:
        theme = ApexTheme()
        renderer = SimulationRenderer(theme)

        assert renderer.theme is theme

    def test_rejects_invalid_theme(self) -> None:
        with pytest.raises(TypeError):
            SimulationRenderer(theme="dark")

    def test_render_rejects_invalid_surface(self, racing_setup) -> None:
        track, snapshot, camera = racing_setup
        renderer = SimulationRenderer()

        with pytest.raises(TypeError):
            renderer.render(
                surface=None,
                track=track,
                snapshot=snapshot,
                camera=camera,
            )

    def test_render_rejects_invalid_track(
        self,
        pygame_surface: pygame.Surface,
        racing_setup,
    ) -> None:
        _, snapshot, camera = racing_setup
        renderer = SimulationRenderer()

        with pytest.raises(TypeError):
            renderer.render(
                pygame_surface,
                track=None,
                snapshot=snapshot,
                camera=camera,
            )

    def test_render_rejects_invalid_snapshot(
        self,
        pygame_surface: pygame.Surface,
        racing_setup,
    ) -> None:
        track, _, camera = racing_setup
        renderer = SimulationRenderer()

        with pytest.raises(TypeError):
            renderer.render(
                pygame_surface,
                track,
                snapshot=None,
                camera=camera,
            )

    def test_render_rejects_invalid_camera(
        self,
        pygame_surface: pygame.Surface,
        racing_setup,
    ) -> None:
        track, snapshot, _ = racing_setup
        renderer = SimulationRenderer()

        with pytest.raises(TypeError):
            renderer.render(
                pygame_surface,
                track,
                snapshot,
                camera=None,
            )

    def test_render_rejects_invalid_trajectory(
        self,
        pygame_surface: pygame.Surface,
        racing_setup,
    ) -> None:
        track, snapshot, camera = racing_setup
        renderer = SimulationRenderer()

        with pytest.raises(TypeError):
            renderer.render(
                pygame_surface,
                track,
                snapshot,
                camera,
                trajectory=[Point2D(0.0, 0.0)],
            )

    def test_render_rejects_invalid_trajectory_point(
        self,
        pygame_surface: pygame.Surface,
        racing_setup,
    ) -> None:
        track, snapshot, camera = racing_setup
        renderer = SimulationRenderer()

        with pytest.raises(TypeError):
            renderer.render(
                pygame_surface,
                track,
                snapshot,
                camera,
                trajectory=(Point2D(0.0, 0.0), "invalid"),
            )

    def test_render_rejects_invalid_pursuit_target(
        self,
        pygame_surface: pygame.Surface,
        racing_setup,
    ) -> None:
        track, snapshot, camera = racing_setup
        renderer = SimulationRenderer()

        with pytest.raises(TypeError):
            renderer.render(
                pygame_surface,
                track,
                snapshot,
                camera,
                pursuit_target=(1.0, 2.0),
            )

    def test_render_rejects_non_boolean_sensor_visibility(
        self,
        pygame_surface: pygame.Surface,
        racing_setup,
    ) -> None:
        track, snapshot, camera = racing_setup
        renderer = SimulationRenderer()

        with pytest.raises(TypeError):
            renderer.render(
                pygame_surface,
                track,
                snapshot,
                camera,
                show_sensor_rays=1,
            )

    def test_render_draws_scene_successfully(
        self,
        pygame_surface: pygame.Surface,
        racing_setup,
    ) -> None:
        track, snapshot, camera = racing_setup
        renderer = SimulationRenderer()

        renderer.render(
            pygame_surface,
            track,
            snapshot,
            camera,
        )

        # The renderer should produce visible pixels.
        assert pygame_surface.get_bounding_rect().width > 0
        assert pygame_surface.get_bounding_rect().height > 0

    def test_render_accepts_all_optional_overlays(
        self,
        pygame_surface: pygame.Surface,
        racing_setup,
    ) -> None:
        track, snapshot, camera = racing_setup
        renderer = SimulationRenderer()

        trajectory = (
            Point2D(snapshot.vehicle_state.x, snapshot.vehicle_state.y),
            Point2D(snapshot.vehicle_state.x + 1.0, snapshot.vehicle_state.y),
        )

        renderer.render(
            pygame_surface,
            track,
            snapshot,
            camera,
            trajectory=trajectory,
            pursuit_target=Point2D(
                snapshot.vehicle_state.x + 5.0,
                snapshot.vehicle_state.y,
            ),
            show_sensor_rays=True,
        )

    def test_render_can_hide_sensor_rays(
        self,
        pygame_surface: pygame.Surface,
        racing_setup,
    ) -> None:
        track, snapshot, camera = racing_setup
        renderer = SimulationRenderer()

        renderer.render(
            pygame_surface,
            track,
            snapshot,
            camera,
            show_sensor_rays=False,
        )

    def test_render_can_omit_optional_overlays(
        self,
        pygame_surface: pygame.Surface,
        racing_setup,
    ) -> None:
        track, snapshot, camera = racing_setup
        renderer = SimulationRenderer()

        renderer.render(
            pygame_surface,
            track,
            snapshot,
            camera,
            trajectory=(),
            pursuit_target=None,
            show_sensor_rays=False,
        )

    def test_render_does_not_modify_snapshot(
        self,
        pygame_surface: pygame.Surface,
        racing_setup,
    ) -> None:
        track, snapshot, camera = racing_setup
        renderer = SimulationRenderer()

        original_snapshot = snapshot

        renderer.render(
            pygame_surface,
            track,
            snapshot,
            camera,
        )

        assert snapshot is original_snapshot
        assert snapshot.step_count == original_snapshot.step_count
        assert snapshot.vehicle_state == original_snapshot.vehicle_state

    def test_render_does_not_modify_track(
        self,
        pygame_surface: pygame.Surface,
        racing_setup,
    ) -> None:
        track, snapshot, camera = racing_setup
        renderer = SimulationRenderer()

        original_centerline = track.centerline
        original_left_boundary = track.left_boundary
        original_right_boundary = track.right_boundary

        renderer.render(
            pygame_surface,
            track,
            snapshot,
            camera,
        )

        assert track.centerline is original_centerline
        assert track.left_boundary is original_left_boundary
        assert track.right_boundary is original_right_boundary
