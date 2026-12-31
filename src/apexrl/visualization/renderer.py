"""Composed racing-scene renderer for ApexRL."""

import pygame

from apexrl.models.simulation import SimulationSnapshot
from apexrl.track.geometry import Point2D
from apexrl.track.track import Track
from apexrl.visualization.camera import Camera
from apexrl.visualization.drawing import (
    PurePursuitStyle,
    SensorStyle,
    TrackStyle,
    VehicleStyle,
    draw_pure_pursuit_diagnostics,
    draw_sensor_rays,
    draw_track,
    draw_trajectory,
    draw_vehicle,
)
from apexrl.visualization.theme import ApexTheme


class SimulationRenderer:
    """Render a complete racing scene from immutable simulation data.

    The renderer composes existing drawing primitives. It does not
    advance simulation state, process input, manage a window, or own
    trajectory history.

    Optional trajectory and Pure Pursuit data are supplied by the
    application layer.
    """

    __slots__ = (
        "_theme",
        "_track_style",
        "_vehicle_style",
        "_pursuit_style",
        "_sensor_style",
    )

    def __init__(self, theme: ApexTheme | None = None) -> None:
        """Create a renderer using the supplied theme or default theme."""
        if theme is None:
            theme = ApexTheme()
        elif not isinstance(theme, ApexTheme):
            raise TypeError("theme must be an ApexTheme instance or None.")

        self._theme = theme

        palette = theme.palette

        self._track_style = TrackStyle(
            background_color=palette.terrain,
            road_color=palette.road,
            boundary_color=palette.road_boundary,
            centerline_color=palette.centerline,
            shoulder_color=palette.road_shoulder,
            runoff_color=palette.runoff,
            kerb_red_color=palette.kerb_red,
            kerb_light_color=palette.kerb_light,
            road_marking_color=palette.road_marking,
            runoff_fraction=0.035,
            shoulder_fraction=0.035,
            kerb_fraction=0.075,
            kerb_segment_count=2,
        )

        self._vehicle_style = VehicleStyle(
            body_color=palette.vehicle,
            outline_color=palette.vehicle_outline,
            front_marker_color=palette.warning,
            trajectory_color=palette.trajectory,
            secondary_color=palette.vehicle_secondary,
            glass_color=palette.vehicle_glass,
            tyre_color=palette.vehicle_tyre,
            shadow_color=palette.vehicle_shadow,
            highlight_color=palette.accent_hover,
        )

        self._pursuit_style = PurePursuitStyle(
            target_color=palette.pursuit_target,
            connection_color=palette.pursuit_connection,
        )

        self._sensor_style = SensorStyle(
            hit_ray_color=palette.sensor_hit,
            no_hit_ray_color=palette.sensor_clear,
            hit_marker_color=palette.danger,
            origin_marker_color=palette.sensor_origin,
        )

    @property
    def theme(self) -> ApexTheme:
        """Return the immutable theme used by this renderer."""
        return self._theme

    def render(
        self,
        surface: pygame.Surface,
        track: Track,
        snapshot: SimulationSnapshot,
        camera: Camera,
        *,
        trajectory: tuple[Point2D, ...] = (),
        pursuit_target: Point2D | None = None,
        show_sensor_rays: bool = True,
    ) -> None:
        """Draw one complete racing scene.

        Args:
            surface: Destination Pygame surface.
            track: Immutable circuit geometry.
            snapshot: Latest immutable simulator snapshot.
            camera: Camera used for world-to-screen conversion.
            trajectory: Optional ordered vehicle positions, oldest first.
            pursuit_target: Optional exact lookahead target from the
                Pure Pursuit controller.
            show_sensor_rays: Whether to draw snapshot sensor readings.

        The renderer does not modify any supplied object.
        """

        if not isinstance(surface, pygame.Surface):
            raise TypeError("surface must be a pygame.Surface.")

        if not isinstance(track, Track):
            raise TypeError("track must be a Track instance.")

        if not isinstance(snapshot, SimulationSnapshot):
            raise TypeError("snapshot must be a SimulationSnapshot instance.")

        if not isinstance(camera, Camera):
            raise TypeError("camera must be a Camera.")

        if not isinstance(trajectory, tuple):
            raise TypeError("trajectory must be a tuple of Point2D instances.")

        for index, position in enumerate(trajectory):
            if not isinstance(position, Point2D):
                raise TypeError(f"trajectory[{index}] must be a Point2D instance.")

        if pursuit_target is not None and not isinstance(pursuit_target, Point2D):
            raise TypeError("pursuit_target must be a Point2D instance or None.")

        if not isinstance(show_sensor_rays, bool):
            raise TypeError("show_sensor_rays must be a boolean.")

        # 1. Base track and road surface.
        draw_track(
            surface,
            track,
            camera,
            self._track_style,
        )

        # 2. Historical vehicle path.
        if trajectory:
            draw_trajectory(
                surface,
                trajectory,
                camera,
                self._vehicle_style,
            )

        # 3. Sensor measurements from the supplied snapshot.
        if show_sensor_rays and snapshot.sensor_readings:
            draw_sensor_rays(
                surface,
                snapshot.sensor_readings,
                camera,
                self._sensor_style,
            )

        # 4. Optional Pure Pursuit diagnostics.
        if pursuit_target is not None:
            draw_pure_pursuit_diagnostics(
                surface,
                snapshot.vehicle_state,
                pursuit_target,
                camera,
                self._pursuit_style,
            )

        # 5. Vehicle is drawn last so it remains visually prominent.
        draw_vehicle(
            surface,
            snapshot.vehicle_state,
            camera,
            self._vehicle_style,
        )
