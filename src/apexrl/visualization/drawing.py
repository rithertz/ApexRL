"""Pygame drawing utilities for ApexRL visualization."""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, hypot, isfinite, sin
from numbers import Integral, Real

import pygame
import pygame.gfxdraw

from apexrl.sensors.ray_sensor_models import RangeReading
from apexrl.track.geometry import Point2D
from apexrl.track.track import Track
from apexrl.vehicle.dynamics import VehicleState
from apexrl.visualization.camera import Camera

Color = tuple[int, int, int]


def _validate_color(color: object, name: str) -> Color:
    """Validate and normalize an RGB color."""
    if (
        not isinstance(color, tuple)
        or len(color) != 3
        or any(
            not isinstance(channel, Integral)
            or isinstance(channel, bool)
            or not 0 <= channel <= 255
            for channel in color
        )
    ):
        raise ValueError(f"{name} must be an RGB tuple containing three integers in [0, 255].")

    return tuple(int(channel) for channel in color)


def _validate_positive_integer(value: object, name: str) -> int:
    """Validate a positive integer visual parameter."""
    if not isinstance(value, Integral) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")

    return int(value)


def _validate_positive_float(value: object, name: str) -> float:
    """Validate a positive finite real visual parameter."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a positive finite number.")

    try:
        result = float(value)
    except (OverflowError, TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a positive finite number.") from error

    if not isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be a positive finite number.")

    return result


@dataclass(frozen=True, slots=True)
class TrackStyle:
    """Visual configuration for layered racing-track rendering."""

    background_color: Color = (38, 55, 47)
    road_color: Color = (52, 59, 66)
    boundary_color: Color = (215, 221, 222)
    centerline_color: Color = (125, 137, 142)

    shoulder_color: Color = (89, 100, 95)
    runoff_color: Color = (119, 119, 109)
    kerb_red_color: Color = (199, 68, 66)
    kerb_light_color: Color = (231, 232, 226)
    road_marking_color: Color = (231, 232, 226)
    start_finish_depth: float = 0.55
    start_finish_cells: int = 12

    boundary_width: int = 2
    centerline_width: int = 1

    centerline_dash_length: float = 14.0
    centerline_gap_length: float = 10.0

    # Fractions of the boundary-to-centreline distance.
    runoff_fraction: float = 0.035
    shoulder_fraction: float = 0.035
    kerb_fraction: float = 0.075

    kerb_segment_count: int = 2

    def __post_init__(self) -> None:
        """Validate and normalize the visual configuration."""
        for field_name in (
            "background_color",
            "road_color",
            "boundary_color",
            "centerline_color",
            "shoulder_color",
            "runoff_color",
            "kerb_red_color",
            "kerb_light_color",
            "road_marking_color",
        ):
            object.__setattr__(
                self,
                field_name,
                _validate_color(getattr(self, field_name), field_name),
            )

        for field_name in (
            "boundary_width",
            "centerline_width",
            "kerb_segment_count",
            "start_finish_cells",
        ):
            object.__setattr__(
                self,
                field_name,
                _validate_positive_integer(getattr(self, field_name), field_name),
            )

        for field_name in (
            "start_finish_depth",
            "centerline_dash_length",
            "centerline_gap_length",
            "runoff_fraction",
            "shoulder_fraction",
            "kerb_fraction",
        ):
            object.__setattr__(
                self,
                field_name,
                _validate_positive_float(getattr(self, field_name), field_name),
            )

        if self.runoff_fraction + self.shoulder_fraction + self.kerb_fraction >= 0.5:
            raise ValueError("Combined runoff, shoulder, and kerb fractions must be below 0.5.")


@dataclass(frozen=True, slots=True)
class VehicleStyle:
    """Visual configuration for the GT3-inspired ApexRL vehicle."""

    body_color: Color = (34, 199, 201)
    outline_color: Color = (237, 241, 242)
    front_marker_color: Color = (230, 168, 75)
    trajectory_color: Color = (123, 205, 183)

    secondary_color: Color = (37, 46, 54)
    glass_color: Color = (20, 31, 39)
    tyre_color: Color = (13, 16, 19)
    shadow_color: Color = (10, 13, 16)
    highlight_color: Color = (128, 225, 223)

    # Visual envelope, independent of the physics model.
    length: float = 4.6
    width: float = 2.0

    outline_width: int = 2
    front_marker_radius: float = 0.10
    trajectory_width: int = 3

    def __post_init__(self) -> None:
        """Validate visual settings."""

        for field_name in (
            "body_color",
            "outline_color",
            "front_marker_color",
            "trajectory_color",
            "secondary_color",
            "glass_color",
            "tyre_color",
            "shadow_color",
            "highlight_color",
        ):
            object.__setattr__(
                self,
                field_name,
                _validate_color(
                    getattr(self, field_name),
                    field_name,
                ),
            )

        for field_name in ("outline_width", "trajectory_width"):
            object.__setattr__(
                self,
                field_name,
                _validate_positive_integer(
                    getattr(self, field_name),
                    field_name,
                ),
            )

        for field_name in (
            "length",
            "width",
            "front_marker_radius",
        ):
            object.__setattr__(
                self,
                field_name,
                _validate_positive_float(
                    getattr(self, field_name),
                    field_name,
                ),
            )


@dataclass(frozen=True, slots=True)
class PurePursuitStyle:
    """Visual configuration for Pure Pursuit diagnostics."""

    target_color: Color = (255, 75, 75)
    connection_color: Color = (255, 210, 65)

    target_radius: int = 7
    connection_width: int = 2

    def __post_init__(self) -> None:
        """Validate diagnostic drawing settings."""

        for field_name in ("target_color", "connection_color"):
            object.__setattr__(
                self,
                field_name,
                _validate_color(
                    getattr(self, field_name),
                    field_name,
                ),
            )

        for field_name in ("target_radius", "connection_width"):
            object.__setattr__(
                self,
                field_name,
                _validate_positive_integer(
                    getattr(self, field_name),
                    field_name,
                ),
            )


def _interpolate_boundary(
    boundary: tuple[Point2D, ...],
    centerline: tuple[Point2D, ...],
    fraction: float,
) -> tuple[Point2D, ...]:
    """Interpolate a boundary towards its corresponding centreline."""
    if len(boundary) != len(centerline):
        raise ValueError("Boundary and centreline point counts must match.")

    return tuple(
        Point2D(
            edge.x + (centre.x - edge.x) * fraction,
            edge.y + (centre.y - edge.y) * fraction,
        )
        for edge, centre in zip(boundary, centerline, strict=True)
    )


def _draw_track_band(
    surface: pygame.Surface,
    outer: tuple[Point2D, ...],
    inner: tuple[Point2D, ...],
    camera: Camera,
    color: Color,
) -> None:
    """Draw a closed band between corresponding track-boundary points."""
    if len(outer) != len(inner) or len(outer) < 3:
        return

    polygon = _transform_points(outer, camera)
    polygon.extend(reversed(_transform_points(inner, camera)))

    pygame.gfxdraw.filled_polygon(surface, polygon, color)
    pygame.gfxdraw.aapolygon(surface, polygon, color)


def _draw_kerbs(
    surface: pygame.Surface,
    boundary: tuple[Point2D, ...],
    centerline: tuple[Point2D, ...],
    camera: Camera,
    style: TrackStyle,
) -> None:
    """Draw alternating kerb sections using existing track segments."""
    if len(boundary) != len(centerline) or len(boundary) < 3:
        return

    kerb_inner = _interpolate_boundary(
        boundary,
        centerline,
        style.kerb_fraction,
    )

    count = len(boundary)

    for index in range(count):
        next_index = (index + 1) % count
        polygon = [
            camera.world_to_screen(boundary[index]),
            camera.world_to_screen(boundary[next_index]),
            camera.world_to_screen(kerb_inner[next_index]),
            camera.world_to_screen(kerb_inner[index]),
        ]
        screen_polygon = [(round(x), round(y)) for x, y in polygon]
        color = (
            style.kerb_red_color
            if (index // style.kerb_segment_count) % 2 == 0
            else style.kerb_light_color
        )
        pygame.draw.polygon(surface, color, screen_polygon)


def _draw_start_finish_marking(
    surface: pygame.Surface,
    track: Track,
    camera: Camera,
    style: TrackStyle,
) -> None:
    """Draw a two-row chequered marking at centreline index zero."""
    centerline = track.centerline
    inner = track.left_boundary
    outer = track.right_boundary

    if len(centerline) < 3:
        return

    previous = centerline[-1]
    following = centerline[1]
    tangent_x = following.x - previous.x
    tangent_y = following.y - previous.y
    tangent_length = hypot(tangent_x, tangent_y)

    if tangent_length <= 1e-12:
        return

    tangent_x /= tangent_length
    tangent_y /= tangent_length

    def point_at(fraction: float, longitudinal: float) -> Point2D:
        point = Point2D(
            inner[0].x + (outer[0].x - inner[0].x) * fraction,
            inner[0].y + (outer[0].y - inner[0].y) * fraction,
        )
        return Point2D(
            point.x + tangent_x * longitudinal,
            point.y + tangent_y * longitudinal,
        )

    half_depth = style.start_finish_depth / 2.0
    cells = style.start_finish_cells

    for row in range(2):
        longitudinal_start = -half_depth + row * half_depth
        longitudinal_end = longitudinal_start + half_depth

        for cell in range(cells):
            fraction_start = cell / cells
            fraction_end = (cell + 1) / cells
            world_polygon = (
                point_at(fraction_start, longitudinal_start),
                point_at(fraction_end, longitudinal_start),
                point_at(fraction_end, longitudinal_end),
                point_at(fraction_start, longitudinal_end),
            )
            screen_polygon = [
                tuple(round(value) for value in camera.world_to_screen(point))
                for point in world_polygon
            ]
            color = style.road_marking_color if (cell + row) % 2 == 0 else style.road_color
            pygame.gfxdraw.filled_polygon(surface, screen_polygon, color)
            pygame.gfxdraw.aapolygon(surface, screen_polygon, color)


def draw_track(
    surface: pygame.Surface,
    track: Track,
    camera: Camera,
    style: TrackStyle | None = None,
) -> None:
    """Draw a layered racing track with shoulders, runoff and kerbs.

    The track convention is counter-clockwise:
    - right_boundary is the outer boundary.
    - left_boundary is the inner boundary.

    All decorative geometry is derived from the existing boundaries
    and centreline. No authoritative track geometry is modified.
    """
    if not isinstance(surface, pygame.Surface):
        raise TypeError("surface must be a pygame.Surface.")

    if not isinstance(track, Track):
        raise TypeError("track must be a Track.")

    if not isinstance(camera, Camera):
        raise TypeError("camera must be a Camera.")

    if style is None:
        style = TrackStyle()
    elif not isinstance(style, TrackStyle):
        raise TypeError("style must be a TrackStyle or None.")

    outer = track.right_boundary
    inner = track.left_boundary
    centerline = track.centerline

    if len(outer) != len(centerline) or len(inner) != len(centerline):
        raise ValueError("Track boundaries and centreline must have matching point counts.")

    outer_screen = _transform_points(outer, camera)
    inner_screen = _transform_points(inner, camera)

    surface.fill(style.background_color)

    # 1. Main road polygon.
    pygame.gfxdraw.filled_polygon(surface, outer_screen, style.road_color)
    pygame.gfxdraw.aapolygon(surface, outer_screen, style.road_color)

    pygame.gfxdraw.filled_polygon(
        surface,
        inner_screen,
        style.background_color,
    )
    pygame.gfxdraw.aapolygon(
        surface,
        inner_screen,
        style.background_color,
    )

    # 2. Outer and inner runoff strips.
    runoff_outer = _interpolate_boundary(
        outer,
        centerline,
        style.runoff_fraction,
    )
    runoff_inner = _interpolate_boundary(
        inner,
        centerline,
        style.runoff_fraction,
    )

    _draw_track_band(
        surface,
        outer,
        runoff_outer,
        camera,
        style.runoff_color,
    )
    _draw_track_band(
        surface,
        inner,
        runoff_inner,
        camera,
        style.runoff_color,
    )

    # 3. Shoulder strips.
    shoulder_outer = _interpolate_boundary(
        outer,
        centerline,
        style.runoff_fraction + style.shoulder_fraction,
    )
    shoulder_inner = _interpolate_boundary(
        inner,
        centerline,
        style.runoff_fraction + style.shoulder_fraction,
    )

    _draw_track_band(
        surface,
        runoff_outer,
        shoulder_outer,
        camera,
        style.shoulder_color,
    )
    _draw_track_band(
        surface,
        runoff_inner,
        shoulder_inner,
        camera,
        style.shoulder_color,
    )

    # 4. Kerbs on both sides.
    _draw_kerbs(
        surface,
        outer,
        centerline,
        camera,
        style,
    )
    _draw_kerbs(
        surface,
        inner,
        centerline,
        camera,
        style,
    )

    # 5. Chequered start/finish marking.
    _draw_start_finish_marking(surface, track, camera, style)

    # 6. Track boundaries.
    _draw_boundary(
        surface,
        outer_screen,
        style.boundary_color,
        style.boundary_width,
    )
    _draw_boundary(
        surface,
        inner_screen,
        style.boundary_color,
        style.boundary_width,
    )

    # 7. Dashed centreline.
    centerline_points = _transform_points(centerline, camera)

    _draw_dashed_closed_polyline(
        surface=surface,
        points=centerline_points,
        color=style.centerline_color,
        dash_length=style.centerline_dash_length,
        gap_length=style.centerline_gap_length,
        width=style.centerline_width,
    )


def _vehicle_world_point(
    state: VehicleState,
    longitudinal: float,
    lateral: float,
) -> Point2D:
    """Transform a point from vehicle-local to world coordinates.

    Local +X is forward and local +Y is the vehicle's left side.
    """
    forward_x = cos(state.heading)
    forward_y = sin(state.heading)

    left_x = -forward_y
    left_y = forward_x

    return Point2D(
        state.x + longitudinal * forward_x + lateral * left_x,
        state.y + longitudinal * forward_y + lateral * left_y,
    )


def _vehicle_screen_polygon(
    points: tuple[tuple[float, float], ...],
    state: VehicleState,
    camera: Camera,
) -> list[tuple[int, int]]:
    """Transform vehicle-local polygon points into screen coordinates."""
    return [
        tuple(
            round(value)
            for value in camera.world_to_screen(_vehicle_world_point(state, longitudinal, lateral))
        )
        for longitudinal, lateral in points
    ]


def _draw_vehicle_polygon(
    surface: pygame.Surface,
    points: tuple[tuple[float, float], ...],
    state: VehicleState,
    camera: Camera,
    color: Color,
    outline_color: Color | None = None,
    outline_width: int = 1,
) -> None:
    """Draw an antialiased vehicle-local polygon through the active camera."""
    screen_points = _vehicle_screen_polygon(points, state, camera)

    if len(screen_points) < 3:
        return

    # Smooth the filled polygon boundary instead of relying on the
    # aliased edges produced by pygame.draw.polygon().
    pygame.gfxdraw.filled_polygon(surface, screen_points, color)
    pygame.gfxdraw.aapolygon(surface, screen_points, color)

    if outline_color is not None:
        # Preserve the configured outline thickness, then smooth its edge.
        if outline_width > 1:
            pygame.draw.polygon(
                surface,
                outline_color,
                screen_points,
                outline_width,
            )

        pygame.gfxdraw.aapolygon(surface, screen_points, outline_color)


def draw_vehicle(
    surface: pygame.Surface,
    state: VehicleState,
    camera: Camera,
    style: VehicleStyle | None = None,
) -> None:
    """Draw a layered, GT3-inspired top-down racing vehicle.

    The artwork is defined in vehicle-local metres:
    - +X points towards the front of the vehicle.
    - +Y points towards its left side.
    - VehicleState.x/y remain the visual centre.

    Visual dimensions are independent of the physical vehicle model.
    This function does not modify the supplied vehicle state.
    """
    if not isinstance(surface, pygame.Surface):
        raise TypeError("surface must be a pygame.Surface.")

    if not isinstance(state, VehicleState):
        raise TypeError("state must be a VehicleState.")

    if not isinstance(camera, Camera):
        raise TypeError("camera must be a Camera.")

    if style is None:
        style = VehicleStyle()
    elif not isinstance(style, VehicleStyle):
        raise TypeError("style must be a VehicleStyle or None.")

    half_length = style.length / 2.0
    half_width = style.width / 2.0

    # The body is slightly narrower than the complete tyre envelope.
    body_half_width = half_width * 0.76

    # 1. Contact shadow.
    shadow = (
        (-half_length * 0.91, -half_width * 0.77),
        (half_length * 0.88, -half_width * 0.77),
        (half_length * 1.02, -half_width * 0.48),
        (half_length * 1.02, half_width * 0.48),
        (half_length * 0.88, half_width * 0.77),
        (-half_length * 0.91, half_width * 0.77),
    )
    _draw_vehicle_polygon(
        surface,
        shadow,
        state,
        camera,
        style.shadow_color,
    )

    # 2. Four tyres. Their positions are symmetric around the body.
    tyre_length = style.length * 0.24
    tyre_width = style.width * 0.19

    front_axle_x = style.length * 0.29
    rear_axle_x = -style.length * 0.30
    tyre_offset_y = half_width * 0.79

    for axle_x in (front_axle_x, rear_axle_x):
        for side in (-1.0, 1.0):
            tyre_center_y = side * tyre_offset_y
            tyre_half_length = tyre_length / 2.0
            tyre_half_width = tyre_width / 2.0

            tyre = (
                (axle_x - tyre_half_length, tyre_center_y - tyre_half_width),
                (axle_x + tyre_half_length, tyre_center_y - tyre_half_width),
                (axle_x + tyre_half_length, tyre_center_y + tyre_half_width),
                (axle_x - tyre_half_length, tyre_center_y + tyre_half_width),
            )

            _draw_vehicle_polygon(
                surface,
                tyre,
                state,
                camera,
                style.tyre_color,
            )

    # 3. Main GT3 body shell.
    body = (
        (half_length * 0.98, -body_half_width * 0.48),
        (half_length * 0.80, -body_half_width * 0.83),
        (half_length * 0.36, -body_half_width),
        (-half_length * 0.57, -body_half_width * 0.94),
        (-half_length * 0.94, -body_half_width * 0.62),
        (-half_length, -body_half_width * 0.30),
        (-half_length, body_half_width * 0.30),
        (-half_length * 0.94, body_half_width * 0.62),
        (-half_length * 0.57, body_half_width * 0.94),
        (half_length * 0.36, body_half_width),
        (half_length * 0.80, body_half_width * 0.83),
        (half_length * 0.98, body_half_width * 0.48),
    )

    _draw_vehicle_polygon(
        surface,
        body,
        state,
        camera,
        style.body_color,
        style.outline_color,
        style.outline_width,
    )

    # 4. Extended GT3 rear wing.
    # The wing deliberately extends beyond the rear bodywork
    # and is wider than the main body shell.
    wing_half_width = body_half_width * 1.30

    rear_wing = (
        (-half_length * 1.22, -wing_half_width),
        (-half_length * 0.91, -wing_half_width),
        (-half_length * 0.91, wing_half_width),
        (-half_length * 1.22, wing_half_width),
    )

    _draw_vehicle_polygon(
        surface,
        rear_wing,
        state,
        camera,
        style.secondary_color,
        style.outline_color,
        2,
    )

    # Wing supports: two substantial mounts connecting the wing
    # to the rear deck.
    for support_y in (
        -body_half_width * 0.43,
        body_half_width * 0.43,
    ):
        support = (
            (-half_length * 0.98, support_y - 0.035),
            (-half_length * 0.65, support_y - 0.035),
            (-half_length * 0.65, support_y + 0.035),
            (-half_length * 0.98, support_y + 0.035),
        )

        _draw_vehicle_polygon(
            surface,
            support,
            state,
            camera,
            style.secondary_color,
            style.outline_color,
            1,
        )

    # 5. Rear engine cover.
    rear_panel = (
        (-half_length * 0.70, -body_half_width * 0.72),
        (-half_length * 0.17, -body_half_width * 0.72),
        (-half_length * 0.10, -body_half_width * 0.48),
        (-half_length * 0.10, body_half_width * 0.48),
        (-half_length * 0.17, body_half_width * 0.72),
        (-half_length * 0.70, body_half_width * 0.72),
        (-half_length * 0.83, body_half_width * 0.48),
        (-half_length * 0.83, -body_half_width * 0.48),
    )
    _draw_vehicle_polygon(
        surface,
        rear_panel,
        state,
        camera,
        style.secondary_color,
    )

    # 6. Cockpit/canopy.
    cockpit = (
        (half_length * 0.43, -body_half_width * 0.49),
        (half_length * 0.24, -body_half_width * 0.66),
        (-half_length * 0.40, -body_half_width * 0.55),
        (-half_length * 0.53, -body_half_width * 0.32),
        (-half_length * 0.53, body_half_width * 0.32),
        (-half_length * 0.40, body_half_width * 0.55),
        (half_length * 0.24, body_half_width * 0.66),
        (half_length * 0.43, body_half_width * 0.49),
    )
    _draw_vehicle_polygon(
        surface,
        cockpit,
        state,
        camera,
        style.glass_color,
        style.outline_color,
        1,
    )

    # 7. Subtle central canopy highlight.
    canopy_highlight = (
        (half_length * 0.31, -0.035),
        (-half_length * 0.34, -0.035),
        (-half_length * 0.34, 0.035),
        (half_length * 0.31, 0.035),
    )
    _draw_vehicle_polygon(
        surface,
        canopy_highlight,
        state,
        camera,
        style.highlight_color,
    )

    # 8. Front splitter.
    splitter = (
        (half_length * 0.91, -body_half_width * 0.91),
        (half_length, -body_half_width * 0.91),
        (half_length, body_half_width * 0.91),
        (half_length * 0.91, body_half_width * 0.91),
    )
    _draw_vehicle_polygon(
        surface,
        splitter,
        state,
        camera,
        style.secondary_color,
        style.outline_color,
        1,
    )

    # 9. Front identity marker.
    marker_position = camera.world_to_screen(
        _vehicle_world_point(
            state,
            half_length * 0.70,
            0.0,
        )
    )

    marker_radius = max(
        1,
        round(style.front_marker_radius * camera.scale),
    )

    pygame.draw.circle(
        surface,
        style.front_marker_color,
        tuple(round(value) for value in marker_position),
        marker_radius,
    )


def draw_trajectory(
    surface: pygame.Surface,
    positions: tuple[Point2D, ...],
    camera: Camera,
    style: VehicleStyle | None = None,
) -> None:
    """Draw an ordered trajectory from oldest to newest position."""

    if not isinstance(surface, pygame.Surface):
        raise TypeError("surface must be a pygame.Surface.")

    if not isinstance(positions, tuple):
        raise TypeError("positions must be a tuple of Point2D instances.")

    if not isinstance(camera, Camera):
        raise TypeError("camera must be a Camera.")

    if style is None:
        style = VehicleStyle()
    elif not isinstance(style, VehicleStyle):
        raise TypeError("style must be a VehicleStyle or None.")

    for index, position in enumerate(positions):
        if not isinstance(position, Point2D):
            raise TypeError(f"positions[{index}] must be a Point2D instance.")

    if not positions:
        return

    screen_points = [
        tuple(round(value) for value in camera.world_to_screen(position)) for position in positions
    ]

    if len(screen_points) == 1:
        pygame.draw.circle(
            surface,
            style.trajectory_color,
            screen_points[0],
            max(1, style.trajectory_width),
        )
        return

    pygame.draw.lines(
        surface,
        style.trajectory_color,
        False,
        screen_points,
        style.trajectory_width,
    )


def draw_pure_pursuit_diagnostics(
    surface: pygame.Surface,
    state: VehicleState,
    target: Point2D,
    camera: Camera,
    style: PurePursuitStyle | None = None,
) -> None:
    """Draw the Pure Pursuit lookahead target and connecting line.

    The target must come directly from
    PurePursuitController.compute_lookahead_target().
    """

    if not isinstance(surface, pygame.Surface):
        raise TypeError("surface must be a pygame.Surface.")

    if not isinstance(state, VehicleState):
        raise TypeError("state must be a VehicleState.")

    if not isinstance(target, Point2D):
        raise TypeError("target must be a Point2D.")

    if not isinstance(camera, Camera):
        raise TypeError("camera must be a Camera.")

    if style is None:
        style = PurePursuitStyle()
    elif not isinstance(style, PurePursuitStyle):
        raise TypeError("style must be a PurePursuitStyle or None.")

    vehicle_screen = camera.world_to_screen(Point2D(state.x, state.y))

    target_screen = camera.world_to_screen(target)

    vehicle_pixel = tuple(round(value) for value in vehicle_screen)
    target_pixel = tuple(round(value) for value in target_screen)

    pygame.draw.line(
        surface,
        style.connection_color,
        vehicle_pixel,
        target_pixel,
        style.connection_width,
    )

    pygame.draw.circle(
        surface,
        style.target_color,
        target_pixel,
        style.target_radius,
    )

    pygame.draw.circle(
        surface,
        style.connection_color,
        target_pixel,
        style.target_radius,
        2,
    )


def _transform_points(
    points: tuple[Point2D, ...],
    camera: Camera,
) -> list[tuple[int, int]]:
    """Transform world-space points into integer screen coordinates."""

    return [tuple(round(value) for value in camera.world_to_screen(point)) for point in points]


def _draw_boundary(
    surface: pygame.Surface,
    points: list[tuple[int, int]],
    color: Color,
    width: int,
) -> None:
    """Draw a closed polygon boundary with an anti-aliased edge."""

    pygame.draw.lines(
        surface,
        color,
        True,
        points,
        width,
    )

    pygame.draw.aalines(
        surface,
        color,
        True,
        points,
    )


def _draw_dashed_closed_polyline(
    surface: pygame.Surface,
    points: list[tuple[int, int]],
    color: Color,
    dash_length: float,
    gap_length: float,
    width: int,
) -> None:
    """Draw a dashed closed polyline with continuous dash spacing.

    Dash/gap state carries across segment boundaries so the pattern
    does not restart at every centreline vertex.
    """

    if len(points) < 2:
        return

    drawing_dash = True
    remaining_pattern_length = dash_length

    closed_points = [*points, points[0]]

    for start, end in zip(
        closed_points,
        closed_points[1:],
        strict=False,
    ):
        dx = end[0] - start[0]
        dy = end[1] - start[1]

        segment_length = hypot(dx, dy)

        if segment_length == 0:
            continue

        distance_along_segment = 0.0

        while distance_along_segment < segment_length:
            available = segment_length - distance_along_segment
            step_length = min(remaining_pattern_length, available)

            if drawing_dash and step_length > 0:
                start_ratio = distance_along_segment / segment_length
                end_ratio = (distance_along_segment + step_length) / segment_length

                dash_start = (
                    round(start[0] + dx * start_ratio),
                    round(start[1] + dy * start_ratio),
                )

                dash_end = (
                    round(start[0] + dx * end_ratio),
                    round(start[1] + dy * end_ratio),
                )

                pygame.draw.line(
                    surface,
                    color,
                    dash_start,
                    dash_end,
                    width,
                )

            distance_along_segment += step_length
            remaining_pattern_length -= step_length

            if remaining_pattern_length <= 1e-9:
                drawing_dash = not drawing_dash
                remaining_pattern_length = gap_length if not drawing_dash else dash_length


@dataclass(frozen=True, slots=True)
class SensorStyle:
    """Visual configuration for rendering ray-sensor measurements."""

    hit_ray_color: Color = (55, 220, 125)
    no_hit_ray_color: Color = (255, 190, 65)
    hit_marker_color: Color = (255, 75, 75)
    origin_marker_color: Color = (245, 245, 245)

    ray_width: int = 2
    hit_marker_radius: int = 5
    origin_marker_radius: int = 3

    def __post_init__(self) -> None:
        """Validate and normalize the visual configuration."""

        for field_name in (
            "hit_ray_color",
            "no_hit_ray_color",
            "hit_marker_color",
            "origin_marker_color",
        ):
            object.__setattr__(
                self,
                field_name,
                _validate_color(
                    getattr(self, field_name),
                    field_name,
                ),
            )

        for field_name in (
            "ray_width",
            "hit_marker_radius",
            "origin_marker_radius",
        ):
            object.__setattr__(
                self,
                field_name,
                _validate_positive_integer(
                    getattr(self, field_name),
                    field_name,
                ),
            )


def draw_sensor_rays(
    surface: pygame.Surface,
    readings: tuple[RangeReading, ...],
    camera: Camera,
    style: SensorStyle | None = None,
) -> None:
    """Draw existing ray-sensor measurements onto a Pygame surface.

    This function is strictly a visualization operation. It does not
    perform ray casting, recalculate intersections, or modify readings.

    Hit rays terminate at the exact intersection point stored in
    RangeReading.hit_details.

    No-hit rays terminate at:
        origin + direction * distance

    Each reading supplies its own origin and direction. This preserves
    sensor-origin offsets and supports arbitrary valid ray configurations.

    Args:
        surface: Destination Pygame surface.
        readings: Immutable readings returned by RaySensor.measure().
        camera: World-to-screen coordinate transformer.
        style: Optional visual configuration.

    Raises:
        TypeError: If an input has an invalid type.
    """

    if not isinstance(surface, pygame.Surface):
        raise TypeError("surface must be a pygame.Surface.")

    if not isinstance(readings, tuple):
        raise TypeError("readings must be a tuple of RangeReading instances.")

    if not all(isinstance(reading, RangeReading) for reading in readings):
        raise TypeError("Every item in readings must be a RangeReading instance.")

    if not isinstance(camera, Camera):
        raise TypeError("camera must be a Camera.")

    if style is None:
        style = SensorStyle()
    elif not isinstance(style, SensorStyle):
        raise TypeError("style must be a SensorStyle or None.")

    if not readings:
        return

    # Draw every ray using only its supplied measurement data.
    # Keep track of origins so coincident origins are marked only once.
    drawn_origins: set[tuple[int, int]] = set()

    for reading in readings:
        origin_world = reading.origin

        if reading.hit:
            # A valid hit reading always contains RayHit metadata.
            # Use the exact intersection point rather than reconstructing it.
            hit_details = reading.hit_details

            if hit_details is None:
                raise ValueError("A hit reading must contain hit_details.")

            endpoint_world = hit_details.point
            ray_color = style.hit_ray_color

        else:
            # A no-hit reading extends to its measured range limit.
            endpoint_world = Point2D(
                reading.origin.x + reading.direction.x * reading.distance,
                reading.origin.y + reading.direction.y * reading.distance,
            )
            ray_color = style.no_hit_ray_color

        origin_screen = tuple(round(value) for value in camera.world_to_screen(origin_world))

        endpoint_screen = tuple(round(value) for value in camera.world_to_screen(endpoint_world))

        # Draw a solid line plus an anti-aliased edge.
        pygame.draw.line(
            surface,
            ray_color,
            origin_screen,
            endpoint_screen,
            style.ray_width,
        )

        pygame.draw.aaline(
            surface,
            ray_color,
            origin_screen,
            endpoint_screen,
        )

        if reading.hit:
            pygame.draw.circle(
                surface,
                style.hit_marker_color,
                endpoint_screen,
                style.hit_marker_radius,
            )

        if origin_screen not in drawn_origins:
            pygame.draw.circle(
                surface,
                style.origin_marker_color,
                origin_screen,
                style.origin_marker_radius,
            )
            drawn_origins.add(origin_screen)
