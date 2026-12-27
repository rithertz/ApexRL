"""Interactive visual debugger for ApexRL centreline projection."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from math import isfinite

import pygame
import pygame.gfxdraw

from apexrl.track import Point2D, Track, TrackProjection
from apexrl.track.geometry import signed_polygon_area

# =============================================================================
# Configuration
# =============================================================================

WINDOW_WIDTH = 1360
WINDOW_HEIGHT = 800
MIN_WINDOW_WIDTH = 1100
MIN_WINDOW_HEIGHT = 680
WINDOW_TITLE = "ApexRL | Centreline Projection Debugger"

SIDEBAR_WIDTH = 340
HEADER_HEIGHT = 42
VIEWPORT_PADDING = 48
CAMERA_WORLD_MARGIN = 0.15
TARGET_FPS = 60
MAX_FRAME_DT = 1.0 / 30.0

BACKGROUND = (19, 22, 29)
PANEL_BACKGROUND = (29, 35, 45)
HEADER_BACKGROUND = (24, 29, 38)
PANEL_BORDER = (66, 77, 94)
ROAD_COLOR = (53, 59, 72)
ROAD_EDGE_COLOR = (222, 227, 236)
CENTERLINE_COLOR = (135, 145, 161)
VERTEX_COLOR = (165, 174, 190)

VEHICLE_COLOR = (65, 190, 255)
PROJECTION_COLOR = (75, 235, 160)
PROJECTION_LINE_COLOR = (255, 112, 112)
SELECTED_SEGMENT_COLOR = (255, 194, 76)
ALTERNATIVE_COLOR = (177, 135, 255)

TEXT_COLOR = (235, 239, 246)
MUTED_TEXT_COLOR = (157, 168, 185)
ACCENT_COLOR = (255, 194, 76)

# Diagnostic threshold only; it does not define mathematical ambiguity.
AMBIGUITY_GAP_THRESHOLD = 0.05

DEFAULT_MOVEMENT_SPEED = 12.0
MIN_MOVEMENT_SPEED = 1.0
MAX_MOVEMENT_SPEED = 60.0
MOVEMENT_SPEED_INCREMENT = 4.0
FAST_MOVEMENT_MULTIPLIER = 2.5
MOVEMENT_ACCELERATION = 20.0


# =============================================================================
# Camera
# =============================================================================


@dataclass(frozen=True, slots=True)
class DebugCamera:
    """Convert world-space metres into screen coordinates."""

    viewport_x: int
    viewport_y: int
    viewport_width: int
    viewport_height: int
    min_x: float
    max_x: float
    min_y: float
    max_y: float
    padding: int = VIEWPORT_PADDING

    def __post_init__(self) -> None:
        if self.viewport_width <= 0 or self.viewport_height <= 0:
            raise ValueError("Camera viewport dimensions must be positive.")
        if self.padding < 0:
            raise ValueError("Camera padding cannot be negative.")
        if self.viewport_width <= 2 * self.padding or self.viewport_height <= 2 * self.padding:
            raise ValueError("Camera padding leaves no usable viewport.")
        bounds = (self.min_x, self.max_x, self.min_y, self.max_y)
        if not all(isfinite(value) for value in bounds):
            raise ValueError("Camera world bounds must be finite.")
        if self.max_x <= self.min_x or self.max_y <= self.min_y:
            raise ValueError("Camera world bounds must have positive area.")

    @property
    def world_width(self) -> float:
        return self.max_x - self.min_x

    @property
    def world_height(self) -> float:
        return self.max_y - self.min_y

    @property
    def scale(self) -> float:
        """Return pixels per metre while preserving aspect ratio."""
        available_width = self.viewport_width - 2 * self.padding
        available_height = self.viewport_height - 2 * self.padding
        return min(
            available_width / self.world_width,
            available_height / self.world_height,
        )

    @property
    def rendered_width(self) -> float:
        return self.world_width * self.scale

    @property
    def rendered_height(self) -> float:
        return self.world_height * self.scale

    @property
    def offset_x(self) -> float:
        return self.viewport_x + (self.viewport_width - self.rendered_width) / 2.0

    @property
    def offset_y(self) -> float:
        return self.viewport_y + (self.viewport_height - self.rendered_height) / 2.0

    def world_to_screen(self, point: Point2D) -> tuple[int, int]:
        """Convert world coordinates (+Y up) to screen coordinates (+Y down)."""
        screen_x = self.offset_x + (point.x - self.min_x) * self.scale
        screen_y = self.offset_y + self.rendered_height - (point.y - self.min_y) * self.scale
        return round(screen_x), round(screen_y)


def create_camera(
    track: Track,
    *,
    viewport: tuple[int, int, int, int],
    padding: int = VIEWPORT_PADDING,
    world_margin: float = CAMERA_WORLD_MARGIN,
) -> DebugCamera:
    """Fit the track with extra room for inspecting off-track positions."""
    if not isfinite(world_margin) or world_margin < 0.0:
        raise ValueError("world_margin must be a finite non-negative number.")

    viewport_x, viewport_y, viewport_width, viewport_height = viewport
    boundary_points = track.left_boundary + track.right_boundary

    min_x = min(point.x for point in boundary_points)
    max_x = max(point.x for point in boundary_points)
    min_y = min(point.y for point in boundary_points)
    max_y = max(point.y for point in boundary_points)

    span_x = max(max_x - min_x, 1e-6)
    span_y = max(max_y - min_y, 1e-6)
    margin_x = span_x * world_margin
    margin_y = span_y * world_margin

    return DebugCamera(
        viewport_x=viewport_x,
        viewport_y=viewport_y,
        viewport_width=viewport_width,
        viewport_height=viewport_height,
        min_x=min_x - margin_x,
        max_x=max_x + margin_x,
        min_y=min_y - margin_y,
        max_y=max_y + margin_y,
        padding=padding,
    )


# =============================================================================
# Demonstration track
# =============================================================================


def create_demo_track() -> Track:
    """Create a deterministic oval for projection experiments."""
    point_count = 96
    radius_x = 35.0
    radius_y = 20.0
    points = tuple(
        Point2D(
            radius_x * math.cos(2.0 * math.pi * index / point_count),
            radius_y * math.sin(2.0 * math.pi * index / point_count),
        )
        for index in range(point_count)
    )
    return Track.from_centerline(
        points,
        width=8.0,
        name="Projection Test Circuit",
        track_id="projection-test",
    )


def select_visible_alternatives(
    candidates: tuple[TrackProjection, ...],
    *,
    show_candidates: bool,
    show_all_candidates: bool,
) -> tuple[TrackProjection, ...]:
    """Select non-nearest projections that should be drawn."""
    if not show_candidates:
        return ()
    alternatives = candidates[1:]
    return alternatives if show_all_candidates else alternatives[:2]


# =============================================================================
# Rendering
# =============================================================================


class ProjectionDebugRenderer:
    """Render the circuit and projection diagnostics."""

    def __init__(
        self,
        screen: pygame.Surface,
        track: Track,
        camera: DebugCamera,
    ) -> None:
        self.screen = screen
        self.track = track
        self.camera = camera
        self.title_font = pygame.font.Font(None, 27)
        self.heading_font = pygame.font.Font(None, 23)
        self.body_font = pygame.font.Font(None, 21)
        self.small_font = pygame.font.Font(None, 18)

    def _text(
        self,
        text: str,
        position: tuple[int, int],
        *,
        color: tuple[int, int, int] = TEXT_COLOR,
        font: pygame.font.Font | None = None,
    ) -> None:
        self.screen.blit(
            (font or self.body_font).render(text, True, color),
            position,
        )

    def _circle(
        self,
        position: tuple[int, int],
        color: tuple[int, int, int],
        radius: int,
        *,
        outline: tuple[int, int, int] | None = None,
    ) -> None:
        x, y = position
        pygame.gfxdraw.filled_circle(self.screen, x, y, radius, color)
        pygame.gfxdraw.aacircle(self.screen, x, y, radius, color)
        if outline is not None:
            pygame.gfxdraw.aacircle(self.screen, x, y, radius, outline)

    def _line(
        self,
        start: tuple[int, int],
        end: tuple[int, int],
        color: tuple[int, int, int],
        width: int = 1,
    ) -> None:
        if width <= 1:
            pygame.draw.aaline(self.screen, color, start, end)
        else:
            pygame.draw.line(self.screen, color, start, end, width)
            pygame.draw.aaline(self.screen, color, start, end)

    def _screen_points(
        self,
        points: tuple[Point2D, ...],
    ) -> list[tuple[int, int]]:
        return [self.camera.world_to_screen(point) for point in points]

    def draw_track_surface(self) -> None:
        """Draw the road as an outer polygon with its inner area cut out."""
        left_area = abs(signed_polygon_area(self.track.left_boundary))
        right_area = abs(signed_polygon_area(self.track.right_boundary))
        if left_area >= right_area:
            outer, inner = self.track.left_boundary, self.track.right_boundary
        else:
            outer, inner = self.track.right_boundary, self.track.left_boundary

        outer_screen = self._screen_points(outer)
        inner_screen = self._screen_points(inner)

        pygame.gfxdraw.filled_polygon(self.screen, outer_screen, ROAD_COLOR)
        pygame.gfxdraw.filled_polygon(self.screen, inner_screen, BACKGROUND)
        pygame.gfxdraw.aapolygon(self.screen, outer_screen, ROAD_EDGE_COLOR)
        pygame.gfxdraw.aapolygon(self.screen, inner_screen, ROAD_EDGE_COLOR)

    def draw_centerline(self) -> None:
        """Draw the centreline and sparse vertex labels."""
        points = self._screen_points(self.track.centerline)
        pygame.draw.aalines(self.screen, CENTERLINE_COLOR, True, points)

        label_interval = max(1, len(points) // 12)
        for index, position in enumerate(points):
            self._circle(position, VERTEX_COLOR, 2)
            if index % label_interval == 0:
                self._text(
                    str(index),
                    (position[0] + 5, position[1] + 4),
                    color=MUTED_TEXT_COLOR,
                    font=self.small_font,
                )

    def draw_selected_segment(self, projection: TrackProjection) -> None:
        index = projection.segment_index
        start = self.track.centerline[index]
        end = self.track.centerline[(index + 1) % len(self.track.centerline)]
        self._line(
            self.camera.world_to_screen(start),
            self.camera.world_to_screen(end),
            SELECTED_SEGMENT_COLOR,
            width=5,
        )

    def draw_candidates(
        self,
        candidates: tuple[TrackProjection, ...],
        *,
        show_candidates: bool,
        show_all_candidates: bool,
    ) -> None:
        """Draw alternatives: two by default, all when explicitly requested."""
        alternatives = select_visible_alternatives(
            candidates,
            show_candidates=show_candidates,
            show_all_candidates=show_all_candidates,
        )

        for candidate in alternatives:
            self._circle(
                self.camera.world_to_screen(candidate.point),
                ALTERNATIVE_COLOR,
                4 if show_all_candidates else 5,
            )

    def draw_projection(
        self,
        vehicle_position: Point2D,
        projection: TrackProjection,
    ) -> None:
        vehicle_screen = self.camera.world_to_screen(vehicle_position)
        projection_screen = self.camera.world_to_screen(projection.point)

        self._line(
            vehicle_screen,
            projection_screen,
            PROJECTION_LINE_COLOR,
            width=3,
        )
        self._circle(
            projection_screen,
            PROJECTION_COLOR,
            8,
            outline=BACKGROUND,
        )
        self._circle(
            vehicle_screen,
            VEHICLE_COLOR,
            10,
            outline=BACKGROUND,
        )
        self._text(
            "PROJECTION",
            (projection_screen[0] + 12, projection_screen[1] - 19),
            color=PROJECTION_COLOR,
            font=self.small_font,
        )
        self._text(
            "VEHICLE",
            (vehicle_screen[0] + 12, vehicle_screen[1] + 7),
            color=VEHICLE_COLOR,
            font=self.small_font,
        )

    def _section(self, title: str, y: int) -> int:
        self._text(title, (18, y), color=ACCENT_COLOR, font=self.heading_font)
        return y + 23

    def _metric(self, label: str, value: str, y: int) -> int:
        self._text(label, (19, y), color=MUTED_TEXT_COLOR, font=self.small_font)
        self._text(value, (202, y - 1), color=TEXT_COLOR)
        return y + 20

    def _legend_item(
        self,
        label: str,
        color: tuple[int, int, int],
        x: int,
        y: int,
    ) -> None:
        self._circle((x + 5, y + 7), color, 4)
        self._text(label, (x + 15, y), color=TEXT_COLOR, font=self.small_font)

    def draw_sidebar(
        self,
        vehicle_position: Point2D,
        projection: TrackProjection,
        candidates: tuple[TrackProjection, ...],
        *,
        movement_speed: float,
        fast_mode: bool,
        show_candidates: bool,
        show_all_candidates: bool,
        show_help: bool,
    ) -> None:
        _, height = self.screen.get_size()

        pygame.draw.rect(
            self.screen,
            PANEL_BACKGROUND,
            (0, HEADER_HEIGHT, SIDEBAR_WIDTH, height - HEADER_HEIGHT),
        )
        pygame.draw.line(
            self.screen,
            PANEL_BORDER,
            (SIDEBAR_WIDTH - 1, HEADER_HEIGHT),
            (SIDEBAR_WIDTH - 1, height),
        )
        pygame.draw.rect(
            self.screen,
            HEADER_BACKGROUND,
            (0, 0, self.screen.get_width(), HEADER_HEIGHT),
        )

        self._text("APEXRL", (18, 10), color=ACCENT_COLOR, font=self.heading_font)
        self._text(
            "CENTRELINE PROJECTION DEBUGGER",
            (120, 13),
            color=TEXT_COLOR,
            font=self.small_font,
        )

        y = HEADER_HEIGHT + 13
        self._text(
            "LIVE PROJECTION",
            (18, y),
            color=ACCENT_COLOR,
            font=self.title_font,
        )
        y += 33

        y = self._section("VEHICLE POSITION", y)
        y = self._metric("World X", f"{vehicle_position.x:.2f} m", y)
        y = self._metric("World Y", f"{vehicle_position.y:.2f} m", y)
        effective_speed = movement_speed * (FAST_MOVEMENT_MULTIPLIER if fast_mode else 1.0)
        y = self._metric(
            "Target speed",
            f"{effective_speed:.1f} m/s",
            y,
        )

        y += 4
        y = self._section("NEAREST PROJECTION", y)
        y = self._metric("Segment index", str(projection.segment_index), y)
        y = self._metric("Segment parameter", f"{projection.segment_parameter:.4f}", y)
        y = self._metric("Along-track", f"{projection.along_track_distance:.2f} m", y)
        y = self._metric("Lateral offset", f"{projection.lateral_offset:+.2f} m", y)
        y = self._metric("Euclidean distance", f"{projection.distance:.2f} m", y)
        y = self._metric(
            "Segment heading",
            f"{math.degrees(projection.heading):.2f} deg",
            y,
        )

        second_distance = candidates[1].distance if len(candidates) > 1 else None
        candidate_gap = (
            second_distance - candidates[0].distance if second_distance is not None else None
        )
        near_tie = candidate_gap is not None and candidate_gap <= AMBIGUITY_GAP_THRESHOLD

        y += 4
        y = self._section("CANDIDATE ANALYSIS", y)
        y = self._metric("Total candidates", str(len(candidates)), y)
        y = self._metric(
            "Second-nearest",
            f"{second_distance:.3f} m" if second_distance is not None else "N/A",
            y,
        )
        y = self._metric(
            "Distance gap",
            f"{candidate_gap:.3f} m" if candidate_gap is not None else "N/A",
            y,
        )

        visible = 0
        if show_candidates:
            visible = (
                max(0, len(candidates) - 1)
                if show_all_candidates
                else min(2, max(0, len(candidates) - 1))
            )
        y = self._metric("Visible alternatives", str(visible), y)

        self._text(
            f"Projection status: {'NEAR TIE' if near_tie else 'CLEARER WINNER'}",
            (19, y),
            color=ACCENT_COLOR if near_tie else PROJECTION_COLOR,
            font=self.small_font,
        )

        y += 25
        y = self._section("VISUAL LEGEND", y)
        self._legend_item("Vehicle", VEHICLE_COLOR, 19, y)
        self._legend_item("Projection", PROJECTION_COLOR, 170, y)
        y += 20
        self._legend_item("Alternatives", ALTERNATIVE_COLOR, 19, y)
        self._legend_item("Segment", SELECTED_SEGMENT_COLOR, 170, y)
        y += 20
        self._legend_item("Distance", PROJECTION_LINE_COLOR, 19, y)

        if show_help:
            y += 25
            y = self._section("CONTROLS", y)
            controls = (
                "WASD / Arrows     Move",
                "SHIFT             Move faster",
                "R                 Reset position",
                "C                 Toggle alternatives",
                "V                 Show all / restore two",
                "- / =             Change base speed",
                "H                 Toggle controls",
                "ESC               Quit",
            )
            for line in controls:
                self._text(
                    line,
                    (20, y),
                    color=MUTED_TEXT_COLOR,
                    font=self.small_font,
                )
                y += 18

        if y > height - 4:
            self._text(
                "Resize window taller to see all controls.",
                (18, height - 22),
                color=ACCENT_COLOR,
                font=self.small_font,
            )

    def render(
        self,
        vehicle_position: Point2D,
        projection: TrackProjection,
        candidates: tuple[TrackProjection, ...],
        *,
        movement_speed: float,
        fast_mode: bool,
        show_candidates: bool,
        show_all_candidates: bool,
        show_help: bool,
    ) -> None:
        self.screen.fill(BACKGROUND)

        viewport = pygame.Rect(
            self.camera.viewport_x,
            self.camera.viewport_y,
            self.camera.viewport_width,
            self.camera.viewport_height,
        )
        old_clip = self.screen.get_clip()
        self.screen.set_clip(viewport)

        self.draw_track_surface()
        self.draw_centerline()
        self.draw_candidates(
            candidates,
            show_candidates=show_candidates,
            show_all_candidates=show_all_candidates,
        )
        self.draw_selected_segment(projection)
        self.draw_projection(vehicle_position, projection)

        self.screen.set_clip(old_clip)
        self.draw_sidebar(
            vehicle_position,
            projection,
            candidates,
            movement_speed=movement_speed,
            fast_mode=fast_mode,
            show_candidates=show_candidates,
            show_all_candidates=show_all_candidates,
            show_help=show_help,
        )


# =============================================================================
# Application
# =============================================================================


class ProjectionDebugger:
    """Interactive application for testing centreline projection."""

    def __init__(self, track: Track) -> None:
        os.environ.setdefault("SDL_VIDEO_CENTERED", "1")
        pygame.init()

        self.track = track
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.RESIZABLE)
        pygame.display.set_caption(WINDOW_TITLE)
        self.clock = pygame.time.Clock()
        self.running = True

        # Candidate display has three explicit states:
        # hidden, nearest two alternatives, and all alternatives.
        self.show_candidates = True
        self.show_all_candidates = False
        self.show_help = True

        self.initial_vehicle_position = Point2D(0.0, -22.0)
        self.vehicle_position = self.initial_vehicle_position
        self.movement_speed = DEFAULT_MOVEMENT_SPEED
        self.velocity_x = 0.0
        self.velocity_y = 0.0

        self._rebuild_layout()

    def _rebuild_layout(self) -> None:
        """Recreate the camera and renderer after a window resize."""
        width, height = self.screen.get_size()
        viewport_width = width - SIDEBAR_WIDTH
        viewport_height = height - HEADER_HEIGHT
        if viewport_width <= 2 * VIEWPORT_PADDING:
            raise ValueError("Window is too narrow for the track viewport.")
        if viewport_height <= 2 * VIEWPORT_PADDING:
            raise ValueError("Window is too short for the track viewport.")

        self.camera = create_camera(
            self.track,
            viewport=(
                SIDEBAR_WIDTH,
                HEADER_HEIGHT,
                viewport_width,
                viewport_height,
            ),
        )
        self.renderer = ProjectionDebugRenderer(self.screen, self.track, self.camera)

    @staticmethod
    def _move_towards_vector(
        current_x: float,
        current_y: float,
        target_x: float,
        target_y: float,
        max_delta: float,
    ) -> tuple[float, float]:
        """Move a 2D velocity vector towards a target without overshooting."""
        delta_x = target_x - current_x
        delta_y = target_y - current_y
        distance = math.hypot(delta_x, delta_y)
        if distance <= max_delta or distance == 0.0:
            return target_x, target_y
        scale = max_delta / distance
        return current_x + delta_x * scale, current_y + delta_y * scale

    def reset_vehicle(self) -> None:
        self.vehicle_position = self.initial_vehicle_position
        self.velocity_x = 0.0
        self.velocity_y = 0.0

    def handle_keydown(self, key: int) -> None:
        """Handle one key press; separated for deterministic unit testing."""
        if key == pygame.K_ESCAPE:
            self.running = False
        elif key == pygame.K_r:
            self.reset_vehicle()
        elif key == pygame.K_c:
            self.show_candidates = not self.show_candidates
            # C always returns to the normal two-alternative mode when enabled.
            if self.show_candidates:
                self.show_all_candidates = False
        elif key == pygame.K_v:
            # V switches between all alternatives and the normal two.
            # If C hid alternatives, V first restores visibility.
            if self.show_candidates and self.show_all_candidates:
                self.show_all_candidates = False
            else:
                self.show_candidates = True
                self.show_all_candidates = True
        elif key == pygame.K_h:
            self.show_help = not self.show_help
        elif key in (pygame.K_MINUS, pygame.K_KP_MINUS):
            self.movement_speed = max(
                MIN_MOVEMENT_SPEED,
                self.movement_speed - MOVEMENT_SPEED_INCREMENT,
            )
        elif key in (pygame.K_EQUALS, pygame.K_KP_PLUS):
            self.movement_speed = min(
                MAX_MOVEMENT_SPEED,
                self.movement_speed + MOVEMENT_SPEED_INCREMENT,
            )

    def handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.VIDEORESIZE:
                width = max(MIN_WINDOW_WIDTH, event.w)
                height = max(MIN_WINDOW_HEIGHT, event.h)
                self.screen = pygame.display.set_mode((width, height), pygame.RESIZABLE)
                self._rebuild_layout()
            elif event.type == pygame.KEYDOWN:
                self.handle_keydown(event.key)

    def update_motion(
        self,
        direction_x: float,
        direction_y: float,
        *,
        fast_mode: bool,
        dt: float,
    ) -> None:
        """Advance the debug marker using frame-rate-independent motion."""
        if not isfinite(dt) or dt < 0.0:
            raise ValueError("dt must be a finite non-negative number.")
        if dt == 0.0:
            return

        magnitude = math.hypot(direction_x, direction_y)
        if magnitude > 1.0:
            direction_x /= magnitude
            direction_y /= magnitude

        effective_speed = self.movement_speed * (FAST_MOVEMENT_MULTIPLIER if fast_mode else 1.0)
        target_x = direction_x * effective_speed
        target_y = direction_y * effective_speed

        self.velocity_x, self.velocity_y = self._move_towards_vector(
            self.velocity_x,
            self.velocity_y,
            target_x,
            target_y,
            MOVEMENT_ACCELERATION * dt,
        )

        self.vehicle_position = Point2D(
            self.vehicle_position.x + self.velocity_x * dt,
            self.vehicle_position.y + self.velocity_y * dt,
        )

    def update_vehicle(self, dt: float) -> None:
        keys = pygame.key.get_pressed()
        direction_x = float(keys[pygame.K_d] or keys[pygame.K_RIGHT]) - float(
            keys[pygame.K_a] or keys[pygame.K_LEFT]
        )
        direction_y = float(keys[pygame.K_w] or keys[pygame.K_UP]) - float(
            keys[pygame.K_s] or keys[pygame.K_DOWN]
        )
        fast_mode = bool(keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT])
        self.update_motion(
            direction_x,
            direction_y,
            fast_mode=fast_mode,
            dt=dt,
        )

    def run(self) -> None:
        try:
            while self.running:
                dt = min(
                    self.clock.tick(TARGET_FPS) / 1000.0,
                    MAX_FRAME_DT,
                )
                self.handle_events()
                self.update_vehicle(dt)

                candidates = self.track.project_candidates(self.vehicle_position)
                projection = candidates[0]

                keys = pygame.key.get_pressed()
                fast_mode = bool(keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT])
                self.renderer.render(
                    self.vehicle_position,
                    projection,
                    candidates,
                    movement_speed=self.movement_speed,
                    fast_mode=fast_mode,
                    show_candidates=self.show_candidates,
                    show_all_candidates=self.show_all_candidates,
                    show_help=self.show_help,
                )
                pygame.display.flip()
        finally:
            pygame.quit()


def main() -> None:
    application = ProjectionDebugger(create_demo_track())
    application.run()


if __name__ == "__main__":
    main()
