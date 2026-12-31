"""Screen-space telemetry HUD for ApexRL."""

from __future__ import annotations

from math import isfinite
from numbers import Integral, Real

import pygame

from apexrl.application.state import ApplicationState, ApplicationStatus
from apexrl.models.simulation import SimulationSnapshot
from apexrl.visualization.theme import ApexTheme


class HUDRenderer:
    """Render application and simulation telemetry in screen space.

    The HUD is independent of world-space camera transformations.
    It reads immutable snapshots and application state without
    modifying or advancing either.
    """

    __slots__ = ("_theme", "_font_cache")

    def __init__(self, theme: ApexTheme | None = None) -> None:
        if theme is None:
            theme = ApexTheme()
        elif not isinstance(theme, ApexTheme):
            raise TypeError("theme must be an ApexTheme instance or None.")

        self._theme = theme
        self._font_cache: dict[tuple[str, int], pygame.font.Font] = {}

    @property
    def theme(self) -> ApexTheme:
        """Return the theme used by the HUD."""
        return self._theme

    def _font(self, family: str, size: int) -> pygame.font.Font:
        """Return a cached font, falling back to Pygame's default font."""
        key = (family, size)

        if key not in self._font_cache:
            if not pygame.font.get_init():
                pygame.font.init()

            available = pygame.font.match_font(family)

            if available is None:
                font = pygame.font.Font(None, size)
            else:
                font = pygame.font.Font(available, size)

            self._font_cache[key] = font

        return self._font_cache[key]

    @staticmethod
    def _format_time(seconds: float) -> str:
        """Format elapsed seconds as MM:SS.ss."""
        minutes = int(seconds // 60.0)
        remaining = seconds - minutes * 60.0
        return f"{minutes:02d}:{remaining:05.2f}"

    @staticmethod
    def _validate_fps(fps: float | None) -> float | None:
        """Validate an optional externally measured render FPS."""
        if fps is None:
            return None

        if isinstance(fps, bool) or not isinstance(fps, Real):
            raise ValueError("fps must be None or a finite non-negative number.")

        try:
            fps = float(fps)
        except (OverflowError, TypeError, ValueError) as error:
            raise ValueError("fps must be None or a finite non-negative number.") from error

        if not isfinite(fps) or fps < 0.0:
            raise ValueError("fps must be None or a finite non-negative number.")

        return fps

    @staticmethod
    def _status_display(
        snapshot: SimulationSnapshot,
        application_state: ApplicationState,
        theme: ApexTheme,
    ) -> tuple[str, tuple[int, int, int]]:
        """Resolve the displayed lifecycle status and its semantic colour.

        Application termination takes precedence over simulation state.
        A simulation termination is reported separately as OFF TRACK.
        """
        palette = theme.palette

        if application_state.status is ApplicationStatus.TERMINATED:
            return "TERMINATED", palette.danger

        if snapshot.terminated:
            return "OFF TRACK", palette.danger

        if application_state.status is ApplicationStatus.PAUSED:
            return "PAUSED", palette.warning

        return "RUNNING", palette.success

    def render(
        self,
        surface: pygame.Surface,
        snapshot: SimulationSnapshot,
        application_state: ApplicationState,
        track_length: float,
        *,
        fps: float | None = None,
        margin: int = 20,
    ) -> None:
        """Render telemetry panels over an existing racing scene."""

        if not isinstance(surface, pygame.Surface):
            raise TypeError("surface must be a pygame.Surface.")

        if not isinstance(snapshot, SimulationSnapshot):
            raise TypeError("snapshot must be a SimulationSnapshot instance.")

        if not isinstance(application_state, ApplicationState):
            raise TypeError("application_state must be an ApplicationState instance.")

        if isinstance(track_length, bool) or not isinstance(track_length, Real):
            raise ValueError("track_length must be a finite positive number.")

        try:
            track_length = float(track_length)
        except (OverflowError, TypeError, ValueError) as error:
            raise ValueError("track_length must be a finite positive number.") from error

        if not isfinite(track_length) or track_length <= 0.0:
            raise ValueError("track_length must be a finite positive number.")

        fps = self._validate_fps(fps)

        if isinstance(margin, bool) or not isinstance(margin, Integral) or margin < 0:
            raise ValueError("margin must be a non-negative integer.")

        margin = int(margin)
        width, height = surface.get_size()

        if width <= 2 * margin or height <= 2 * margin:
            raise ValueError("Surface is too small for the configured HUD margin.")

        palette = self._theme.palette
        typography = self._theme.typography
        spacing = self._theme.spacing

        panel_width = min(290, width - 2 * margin)
        panel_height = min(252, height - 2 * margin)

        panel = pygame.Rect(
            margin,
            margin,
            panel_width,
            panel_height,
        )

        pygame.draw.rect(
            surface,
            palette.surface,
            panel,
            border_radius=spacing.radius_medium,
        )

        pygame.draw.rect(
            surface,
            palette.border,
            panel,
            width=spacing.border_width,
            border_radius=spacing.radius_medium,
        )

        inner_x = panel.x + spacing.space_3
        current_y = panel.y + spacing.space_3

        title_font = self._font(
            typography.interface_family,
            typography.subheading_size,
        )
        label_font = self._font(
            typography.interface_family,
            typography.small_size,
        )
        value_font = self._font(
            typography.monospace_family,
            typography.body_size,
        )

        def draw_text(
            text: str,
            x: int,
            y: int,
            font: pygame.font.Font,
            color: tuple[int, int, int],
        ) -> None:
            rendered = font.render(text, True, color)
            surface.blit(rendered, (x, y))

        # Panel heading.
        draw_text(
            "APEX PERFORMANCE LAB",
            inner_x,
            current_y,
            title_font,
            palette.accent,
        )

        current_y += typography.subheading_size + spacing.space_2

        # Vehicle speed.
        speed_kmh = snapshot.vehicle_state.speed * 3.6

        draw_text(
            "VEHICLE SPEED",
            inner_x,
            current_y,
            label_font,
            palette.text_secondary,
        )

        current_y += typography.small_size + 2

        draw_text(
            f"{speed_kmh:6.1f} km/h",
            inner_x,
            current_y,
            value_font,
            palette.text_primary,
        )

        current_y += typography.body_size + spacing.space_2

        # Lap and progress.
        lap_progress = snapshot.progress_state.along_track_distance / track_length
        lap_progress = max(0.0, min(lap_progress, 1.0))

        draw_text(
            f"LAP {snapshot.progress_state.lap_index + 1:03d}",
            inner_x,
            current_y,
            label_font,
            palette.text_secondary,
        )

        progress_text = f"{lap_progress * 100.0:5.1f}%"
        progress_surface = value_font.render(
            progress_text,
            True,
            palette.accent,
        )

        surface.blit(
            progress_surface,
            (
                panel.right - spacing.space_3 - progress_surface.get_width(),
                current_y,
            ),
        )

        current_y += typography.small_size + spacing.space_2

        # Progress bar.
        bar_rect = pygame.Rect(
            inner_x,
            current_y,
            panel_width - 2 * spacing.space_3,
            7,
        )

        pygame.draw.rect(
            surface,
            palette.surface_elevated,
            bar_rect,
            border_radius=3,
        )

        filled_width = round(bar_rect.width * lap_progress)

        if filled_width > 0:
            pygame.draw.rect(
                surface,
                palette.accent,
                pygame.Rect(
                    bar_rect.x,
                    bar_rect.y,
                    filled_width,
                    bar_rect.height,
                ),
                border_radius=3,
            )

        current_y += 7 + spacing.space_3

        # Simulation details.
        draw_text(
            f"TIME  {self._format_time(snapshot.elapsed_time)}",
            inner_x,
            current_y,
            value_font,
            palette.text_primary,
        )

        current_y += typography.body_size + spacing.space_1

        draw_text(
            f"STEP  {snapshot.step_count:,}",
            inner_x,
            current_y,
            value_font,
            palette.text_secondary,
        )

        current_y += typography.body_size + spacing.space_1

        # Driving and camera modes.
        draw_text(
            f"DRIVE  {application_state.driving_mode.value.upper()}",
            inner_x,
            current_y,
            label_font,
            palette.text_secondary,
        )

        current_y += typography.small_size + spacing.space_1

        draw_text(
            f"CAMERA  {application_state.camera_mode.value.upper()}",
            inner_x,
            current_y,
            label_font,
            palette.text_secondary,
        )

        current_y += typography.small_size + spacing.space_2

        # Lifecycle and simulation status.
        status_text, status_color = self._status_display(
            snapshot,
            application_state,
            self._theme,
        )

        draw_text(
            status_text,
            inner_x,
            current_y,
            label_font,
            status_color,
        )

        if fps is not None:
            fps_surface = label_font.render(
                f"{fps:.0f} FPS",
                True,
                palette.text_secondary,
            )

            surface.blit(
                fps_surface,
                (
                    panel.right - spacing.space_3 - fps_surface.get_width(),
                    current_y,
                ),
            )
