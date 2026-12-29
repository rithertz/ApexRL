"""Stateful camera framing and zoom controls for ApexRL."""

from math import isfinite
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


class CameraRig:
    """Manage camera framing, viewport dimensions and cursor-centred zoom.

    The rig does not render, process input events or depend on Pygame.
    It produces immutable Camera instances for the visualization layer.

    A focus point can be supplied to get_camera() to create a follow
    view without changing the rig's stored overview centre.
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

        self._viewport = _validate_viewport(viewport, padding)

        self._track = track
        self._padding = padding
        self._world_margin = world_margin
        self._min_zoom = min_zoom
        self._max_zoom = max_zoom
        self._zoom = initial_zoom
        self._initial_zoom = initial_zoom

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

    @property
    def zoom(self) -> float:
        """Return the current zoom multiplier."""
        return self._zoom

    @property
    def viewport(self) -> tuple[int, int, int, int]:
        """Return the current screen-space viewport."""
        return self._viewport

    def get_camera(self, focus: Point2D | None = None) -> Camera:
        """Build a camera for overview or a supplied world-space focus."""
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

    def set_viewport(self, viewport: tuple[int, int, int, int]) -> None:
        """Update the viewport, preserving the current world-space centre."""
        self._viewport = _validate_viewport(viewport, self._padding)

    def zoom_at(
        self,
        screen_position: tuple[float, float],
        factor: float,
    ) -> float:
        """Zoom around a screen-space position and return the new zoom.

        The world-space point beneath the cursor remains at the same
        screen-space position, subject only to zoom-limit clamping.
        """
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

    def reset(self) -> None:
        """Restore the original overview centre and initial zoom."""
        self._zoom = self._initial_zoom
        self._center = self._overview_center
