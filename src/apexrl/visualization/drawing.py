"""Pygame drawing utilities for ApexRL visualization."""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, hypot, isfinite, sin
from numbers import Integral, Real

import pygame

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
    """Visual configuration for rendering a racing track."""

    background_color: Color = (42, 112, 58)
    road_color: Color = (65, 68, 74)
    boundary_color: Color = (235, 235, 235)
    centerline_color: Color = (185, 188, 192)

    boundary_width: int = 2
    centerline_width: int = 1

    centerline_dash_length: float = 14.0
    centerline_gap_length: float = 10.0

    def __post_init__(self) -> None:
        """Validate and normalize the visual configuration."""

        for field_name in (
            "background_color",
            "road_color",
            "boundary_color",
            "centerline_color",
        ):
            object.__setattr__(
                self,
                field_name,
                _validate_color(
                    getattr(self, field_name),
                    field_name,
                ),
            )

        for field_name in ("boundary_width", "centerline_width"):
            object.__setattr__(
                self,
                field_name,
                _validate_positive_integer(
                    getattr(self, field_name),
                    field_name,
                ),
            )

        for field_name in (
            "centerline_dash_length",
            "centerline_gap_length",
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
class VehicleStyle:
    """Visual configuration for the vehicle and its trajectory."""

    body_color: Color = (45, 145, 235)
    outline_color: Color = (245, 245, 245)
    front_marker_color: Color = (255, 210, 65)
    trajectory_color: Color = (255, 220, 90)

    length: float = 4.2
    width: float = 1.9

    outline_width: int = 2
    front_marker_radius: float = 0.16
    trajectory_width: int = 3

    def __post_init__(self) -> None:
        """Validate visual settings."""

        for field_name in (
            "body_color",
            "outline_color",
            "front_marker_color",
            "trajectory_color",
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


def draw_track(
    surface: pygame.Surface,
    track: Track,
    camera: Camera,
    style: TrackStyle | None = None,
) -> None:
    """Draw a complete track onto a Pygame surface.

    The track convention is counter-clockwise:
    - right_boundary is the outer boundary.
    - left_boundary is the inner boundary.

    This function does not modify the track, camera, or simulation state.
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

    outer_points = _transform_points(track.right_boundary, camera)
    inner_points = _transform_points(track.left_boundary, camera)
    centerline_points = _transform_points(track.centerline, camera)

    surface.fill(style.background_color)

    pygame.draw.polygon(
        surface,
        style.road_color,
        outer_points,
    )

    pygame.draw.polygon(
        surface,
        style.background_color,
        inner_points,
    )

    _draw_boundary(
        surface,
        outer_points,
        style.boundary_color,
        style.boundary_width,
    )

    _draw_boundary(
        surface,
        inner_points,
        style.boundary_color,
        style.boundary_width,
    )

    _draw_dashed_closed_polyline(
        surface=surface,
        points=centerline_points,
        color=style.centerline_color,
        dash_length=style.centerline_dash_length,
        gap_length=style.centerline_gap_length,
        width=style.centerline_width,
    )


def draw_vehicle(
    surface: pygame.Surface,
    state: VehicleState,
    camera: Camera,
    style: VehicleStyle | None = None,
) -> None:
    """Draw an oriented vehicle using its world-space state.

    The vehicle is represented by a pointed polygon. Its front tip and
    contrasting marker make its heading visually unambiguous.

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

    forward_x = cos(state.heading)
    forward_y = sin(state.heading)

    left_x = -forward_y
    left_y = forward_x

    half_length = style.length / 2.0
    half_width = style.width / 2.0

    local_vertices = (
        (half_length, 0.0),
        (half_length * 0.25, half_width),
        (-half_length, half_width),
        (-half_length, -half_width),
        (half_length * 0.25, -half_width),
    )

    screen_vertices = []

    for longitudinal, lateral in local_vertices:
        world_point = Point2D(
            state.x + longitudinal * forward_x + lateral * left_x,
            state.y + longitudinal * forward_y + lateral * left_y,
        )

        screen_point = camera.world_to_screen(world_point)

        screen_vertices.append(tuple(round(value) for value in screen_point))

    pygame.draw.polygon(
        surface,
        style.body_color,
        screen_vertices,
    )

    pygame.draw.polygon(
        surface,
        style.outline_color,
        screen_vertices,
        style.outline_width,
    )

    marker_position = Point2D(
        state.x + half_length * 0.55 * forward_x,
        state.y + half_length * 0.55 * forward_y,
    )

    marker_screen = camera.world_to_screen(marker_position)

    marker_radius = max(
        1,
        round(style.front_marker_radius * camera.scale),
    )

    pygame.draw.circle(
        surface,
        style.front_marker_color,
        tuple(round(value) for value in marker_screen),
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
