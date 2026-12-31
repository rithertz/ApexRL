"""Stateful camera framing, follow tracking and zoom controls for ApexRL."""

from math import exp, isfinite, log, pi
from numbers import Integral, Real

from apexrl.track.geometry import Point2D
from apexrl.track.track import Track
from apexrl.visualization.camera import Camera


def _positive_finite(value: object, name: str) -> float:
    """Validate a positive finite real number."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a positive finite number.")

    try:
        result = float(value)
    except (OverflowError, TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a positive finite number.") from error

    if not isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be a positive finite number.")

    return result


def _validate_viewport(
    viewport: object,
    padding: int,
) -> tuple[int, int, int, int]:
    """Validate a viewport rectangle."""
    if not isinstance(viewport, tuple) or len(viewport) != 4:
        raise ValueError("viewport must be a tuple of (x, y, width, height).")

    values = []

    for index, value in enumerate(viewport):
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise ValueError("viewport values must be integers.")

        value = int(value)

        if index < 2 and value < 0:
            raise ValueError("viewport origin cannot be negative.")

        if index >= 2 and value <= 2 * padding:
            raise ValueError("viewport dimensions must be greater than twice the padding.")

        values.append(value)

    return tuple(values)


def _wrap_angle(angle: float) -> float:
    """Normalize an angle to the interval [-pi, pi)."""
    return (angle + pi) % (2.0 * pi) - pi


class CameraRig:
    """Manage overview and smoothed vehicle-follow camera states.

    The rig does not render, process input events or depend on Pygame.

    Overview state and follow state are independent. The follow camera
    can be updated using vehicle position, heading and elapsed time.
    """

    __slots__ = (
        "_track",
        "_viewport",
        "_padding",
        "_world_margin",
        "_min_zoom",
        "_max_zoom",
        "_zoom",
        "_initial_zoom",
        "_overview_center",
        "_center",
        "_base_width",
        "_base_height",
        "_follow_position",
        "_follow_heading",
        "_follow_anchor_y",
        "_position_smoothing_time",
        "_heading_smoothing_time",
        "_follow_zoom",
    )

    def __init__(
        self,
        track: Track,
        *,
        viewport: tuple[int, int, int, int],
        padding: int = 40,
        world_margin: float = 0.10,
        min_zoom: float = 0.5,
        max_zoom: float = 4.0,
        initial_zoom: float = 1.0,
        follow_anchor_y: float = 0.58,
        position_smoothing_time: float = 0.12,
        heading_smoothing_time: float = 0.10,
    ) -> None:
        """Create a camera rig fitted to a racing track."""
        if not isinstance(track, Track):
            raise TypeError("track must be a Track instance.")

        if isinstance(padding, bool) or not isinstance(padding, Integral):
            raise ValueError("padding must be a non-negative integer.")

        padding = int(padding)

        if padding < 0:
            raise ValueError("padding must be a non-negative integer.")

        if isinstance(world_margin, bool) or not isinstance(world_margin, Real):
            raise ValueError("world_margin must be a finite non-negative number.")

        world_margin = float(world_margin)

        if not isfinite(world_margin) or world_margin < 0.0:
            raise ValueError("world_margin must be a finite non-negative number.")

        min_zoom = _positive_finite(min_zoom, "min_zoom")
        max_zoom = _positive_finite(max_zoom, "max_zoom")
        initial_zoom = _positive_finite(initial_zoom, "initial_zoom")

        if max_zoom < min_zoom:
            raise ValueError("max_zoom must be greater than or equal to min_zoom.")

        if not min_zoom <= initial_zoom <= max_zoom:
            raise ValueError("initial_zoom must be within the configured zoom limits.")

        if isinstance(follow_anchor_y, bool) or not isinstance(follow_anchor_y, Real):
            raise ValueError("follow_anchor_y must be between 0.5 and 1.0.")

        follow_anchor_y = float(follow_anchor_y)

        if not isfinite(follow_anchor_y) or not 0.5 <= follow_anchor_y <= 1.0:
            raise ValueError("follow_anchor_y must be between 0.5 and 1.0.")

        position_smoothing_time = _positive_finite(
            position_smoothing_time,
            "position_smoothing_time",
        )
        heading_smoothing_time = _positive_finite(
            heading_smoothing_time,
            "heading_smoothing_time",
        )

        self._viewport = _validate_viewport(viewport, padding)

        self._track = track
        self._padding = padding
        self._world_margin = world_margin
        self._min_zoom = min_zoom
        self._max_zoom = max_zoom
        self._zoom = initial_zoom
        self._follow_zoom = initial_zoom
        self._initial_zoom = initial_zoom

        self._follow_anchor_y = follow_anchor_y
        self._position_smoothing_time = position_smoothing_time
        self._heading_smoothing_time = heading_smoothing_time

        boundary_points = track.left_boundary + track.right_boundary

        min_x = min(point.x for point in boundary_points)
        max_x = max(point.x for point in boundary_points)
        min_y = min(point.y for point in boundary_points)
        max_y = max(point.y for point in boundary_points)

        margin_x = (max_x - min_x) * world_margin
        margin_y = (max_y - min_y) * world_margin

        self._base_width = (max_x - min_x) + 2.0 * margin_x
        self._base_height = (max_y - min_y) + 2.0 * margin_y

        self._overview_center = Point2D(
            (min_x + max_x) / 2.0,
            (min_y + max_y) / 2.0,
        )
        self._center = self._overview_center

        self._follow_position: Point2D | None = None
        self._follow_heading: float | None = None

    @property
    def zoom(self) -> float:
        """Return the current overview zoom multiplier."""
        return self._zoom

    @property
    def viewport(self) -> tuple[int, int, int, int]:
        """Return the current screen-space viewport."""
        return self._viewport

    @property
    def overview_zoom(self) -> float:
        """Return the current overview camera zoom."""
        return self._zoom

    @property
    def follow_zoom(self) -> float:
        """Return the current follow camera zoom."""
        return self._follow_zoom

    @property
    def follow_position(self) -> Point2D | None:
        """Return the current smoothed follow position."""
        return self._follow_position

    @property
    def follow_heading(self) -> float | None:
        """Return the current smoothed follow heading."""
        return self._follow_heading

    @property
    def follow_anchor(self) -> tuple[float, float]:
        """Return the follow camera's screen-space vehicle anchor."""
        x, y, width, height = self._viewport
        return (
            x + width / 2.0,
            y + height * self._follow_anchor_y,
        )

    def get_camera(self, focus: Point2D | None = None) -> Camera:
        """Build the existing overview camera or a temporary centred focus view."""
        if focus is None:
            center = self._center
        elif isinstance(focus, Point2D):
            center = focus
        else:
            raise TypeError("focus must be a Point2D instance or None.")

        half_width = self._base_width / (2.0 * self._zoom)
        half_height = self._base_height / (2.0 * self._zoom)

        return Camera(
            viewport_x=self._viewport[0],
            viewport_y=self._viewport[1],
            viewport_width=self._viewport[2],
            viewport_height=self._viewport[3],
            min_x=center.x - half_width,
            max_x=center.x + half_width,
            min_y=center.y - half_height,
            max_y=center.y + half_height,
            padding=self._padding,
        )

    def update_follow(
        self,
        position: Point2D,
        heading: float,
        delta_time: float,
    ) -> None:
        """Update smoothed follow state from a vehicle pose.

        The first update initializes the follow state immediately.
        Subsequent updates use time-based exponential smoothing.
        """
        if not isinstance(position, Point2D):
            raise TypeError("position must be a Point2D instance.")

        if isinstance(heading, bool) or not isinstance(heading, Real):
            raise ValueError("heading must be a finite number.")

        heading = float(heading)

        if not isfinite(heading):
            raise ValueError("heading must be a finite number.")

        if isinstance(delta_time, bool) or not isinstance(delta_time, Real):
            raise ValueError("delta_time must be a finite non-negative number.")

        delta_time = float(delta_time)

        if not isfinite(delta_time) or delta_time < 0.0:
            raise ValueError("delta_time must be a finite non-negative number.")

        heading = _wrap_angle(heading)

        if self._follow_position is None or self._follow_heading is None:
            self._follow_position = position
            self._follow_heading = heading
            return

        position_alpha = 1.0 - exp(-delta_time / self._position_smoothing_time)
        heading_alpha = 1.0 - exp(-delta_time / self._heading_smoothing_time)

        current_position = self._follow_position

        self._follow_position = Point2D(
            current_position.x + (position.x - current_position.x) * position_alpha,
            current_position.y + (position.y - current_position.y) * position_alpha,
        )

        heading_difference = _wrap_angle(heading - self._follow_heading)

        self._follow_heading = _wrap_angle(
            self._follow_heading + heading_difference * heading_alpha
        )

    def get_follow_camera(self) -> Camera:
        """Build a camera using the current smoothed follow state."""
        if self._follow_position is None or self._follow_heading is None:
            raise RuntimeError(
                "Follow camera has not been initialized. Call update_follow() first."
            )

        half_width = self._base_width / (2.0 * self._follow_zoom)
        half_height = self._base_height / (2.0 * self._follow_zoom)

        anchor_x, anchor_y = self.follow_anchor

        return Camera(
            viewport_x=self._viewport[0],
            viewport_y=self._viewport[1],
            viewport_width=self._viewport[2],
            viewport_height=self._viewport[3],
            min_x=self._follow_position.x - half_width,
            max_x=self._follow_position.x + half_width,
            min_y=self._follow_position.y - half_height,
            max_y=self._follow_position.y + half_height,
            padding=self._padding,
            rotation=pi / 2.0 - self._follow_heading,
            target_screen_x=anchor_x,
            target_screen_y=anchor_y,
        )

    @staticmethod
    def interpolate_cameras(
        start: Camera,
        target: Camera,
        progress: float,
    ) -> Camera:
        """Interpolate smoothly between two compatible camera views.

        World-space centre and screen-space anchor are interpolated
        linearly. World bounds are interpolated logarithmically to
        produce smooth multiplicative zoom transitions. Rotation follows
        the shortest angular path.

        Args:
            start: Camera representing the beginning of the transition.
            target: Camera representing the destination view.
            progress: Transition progress in the inclusive range [0, 1].

        Returns:
            A new interpolated Camera.

        Raises:
            TypeError: If either camera is not a Camera instance.
            ValueError: If progress or camera compatibility is invalid.
        """
        if not isinstance(start, Camera):
            raise TypeError("start must be a Camera instance.")

        if not isinstance(target, Camera):
            raise TypeError("target must be a Camera instance.")

        if isinstance(progress, bool) or not isinstance(progress, Real):
            raise ValueError("progress must be a finite number between 0 and 1.")

        progress = float(progress)

        if not isfinite(progress) or not 0.0 <= progress <= 1.0:
            raise ValueError("progress must be a finite number between 0 and 1.")

        if (
            start.viewport_x != target.viewport_x
            or start.viewport_y != target.viewport_y
            or start.viewport_width != target.viewport_width
            or start.viewport_height != target.viewport_height
            or start.padding != target.padding
        ):
            raise ValueError("Cameras must have matching viewport and padding.")

        if progress == 0.0:
            return start

        if progress == 1.0:
            return target

        def interpolate_linear(first: float, second: float) -> float:
            return first + (second - first) * progress

        def interpolate_logarithmic(first: float, second: float) -> float:
            return exp((1.0 - progress) * log(first) + progress * log(second))

        start_center = start.center
        target_center = target.center

        center_x = interpolate_linear(start_center.x, target_center.x)
        center_y = interpolate_linear(start_center.y, target_center.y)

        world_width = interpolate_logarithmic(
            start.world_width,
            target.world_width,
        )
        world_height = interpolate_logarithmic(
            start.world_height,
            target.world_height,
        )

        rotation_difference = _wrap_angle(target.rotation - start.rotation)
        rotation = _wrap_angle(start.rotation + rotation_difference * progress)

        start_anchor = start.screen_anchor
        target_anchor = target.screen_anchor

        anchor_x = interpolate_linear(start_anchor[0], target_anchor[0])
        anchor_y = interpolate_linear(start_anchor[1], target_anchor[1])

        return Camera(
            viewport_x=start.viewport_x,
            viewport_y=start.viewport_y,
            viewport_width=start.viewport_width,
            viewport_height=start.viewport_height,
            min_x=center_x - world_width / 2.0,
            max_x=center_x + world_width / 2.0,
            min_y=center_y - world_height / 2.0,
            max_y=center_y + world_height / 2.0,
            padding=start.padding,
            rotation=rotation,
            target_screen_x=anchor_x,
            target_screen_y=anchor_y,
        )

    def set_viewport(self, viewport: tuple[int, int, int, int]) -> None:
        """Update the viewport, preserving the current world-space centre."""
        self._viewport = _validate_viewport(viewport, self._padding)

    def zoom_at(
        self,
        screen_position: tuple[float, float],
        factor: float,
    ) -> float:
        """Zoom around a screen-space position and return the new zoom."""
        if not isinstance(screen_position, tuple) or len(screen_position) != 2:
            raise ValueError("screen_position must be a tuple of (x, y).")

        coordinates = []

        for value in screen_position:
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError("screen_position coordinates must be finite numbers.")

            value = float(value)

            if not isfinite(value):
                raise ValueError("screen_position coordinates must be finite numbers.")

            coordinates.append(value)

        factor = _positive_finite(factor, "factor")

        anchor = self.get_camera().screen_to_world(*coordinates)

        self._zoom = max(
            self._min_zoom,
            min(self._zoom * factor, self._max_zoom),
        )

        zoomed_camera = self.get_camera()
        anchor_after_zoom = zoomed_camera.screen_to_world(*coordinates)

        self._center = Point2D(
            self._center.x + anchor.x - anchor_after_zoom.x,
            self._center.y + anchor.y - anchor_after_zoom.y,
        )

        return self._zoom

    def zoom_follow(self, factor: float) -> float:
        """Adjust follow-camera zoom independently of the overview camera.

        The vehicle remains at the configured follow screen anchor because
        the follow camera's world-space centre and screen-space anchor do
        not change during zoom.

        Args:
            factor: Positive zoom multiplier. Values greater than one zoom in.

        Returns:
            The updated follow zoom multiplier.
        """
        factor = _positive_finite(factor, "factor")

        self._follow_zoom = max(
            self._min_zoom,
            min(self._follow_zoom * factor, self._max_zoom),
        )

        return self._follow_zoom

    def reset_follow(self) -> None:
        """Clear follow tracking so the next update initializes immediately."""
        self._follow_position = None
        self._follow_heading = None

    def reset(self) -> None:
        """Restore the original overview centre and initial zoom."""
        self._zoom = self._initial_zoom
        self._follow_zoom = self._initial_zoom
        self._center = self._overview_center
        self.reset_follow()
