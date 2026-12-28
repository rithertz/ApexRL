"""World-to-screen camera transformations for ApexRL visualization."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real

from apexrl.track.geometry import Point2D
from apexrl.track.track import Track


@dataclass(frozen=True, slots=True)
class Camera:
    """Immutable camera mapping world coordinates into a screen viewport.

    World coordinates use +X right and +Y up.
    Screen coordinates use +X right and +Y down.

    The camera preserves the world aspect ratio and centres the rendered
    world bounds inside the viewport.
    """

    viewport_x: int
    viewport_y: int
    viewport_width: int
    viewport_height: int

    min_x: float
    max_x: float
    min_y: float
    max_y: float

    padding: int = 40

    def __post_init__(self) -> None:
        """Validate and normalize camera configuration."""

        for name in (
            "viewport_x",
            "viewport_y",
            "viewport_width",
            "viewport_height",
            "padding",
        ):
            value = getattr(self, name)

            if isinstance(value, bool) or not isinstance(value, Integral):
                raise ValueError(f"{name} must be an integer.")

            value = int(value)

            if name in ("viewport_x", "viewport_y", "padding") and value < 0:
                raise ValueError(f"{name} cannot be negative.")

            if name in ("viewport_width", "viewport_height") and value <= 0:
                raise ValueError(f"{name} must be positive.")

            object.__setattr__(self, name, value)

        for name in ("min_x", "max_x", "min_y", "max_y"):
            value = getattr(self, name)

            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"{name} must be a finite number.")

            try:
                value = float(value)
            except (OverflowError, TypeError, ValueError) as error:
                raise ValueError(f"{name} must be a finite number.") from error

            if not isfinite(value):
                raise ValueError(f"{name} must be a finite number.")

            object.__setattr__(self, name, value)

        if self.max_x <= self.min_x:
            raise ValueError("World bounds must have positive width.")

        if self.max_y <= self.min_y:
            raise ValueError("World bounds must have positive height.")

        if self.viewport_width <= 2 * self.padding:
            raise ValueError("Horizontal padding leaves no usable viewport.")

        if self.viewport_height <= 2 * self.padding:
            raise ValueError("Vertical padding leaves no usable viewport.")

    @classmethod
    def from_track(
        cls,
        track: Track,
        *,
        viewport: tuple[int, int, int, int],
        padding: int = 40,
        world_margin: float = 0.10,
    ) -> Camera:
        """Create a camera that fits the complete track into a viewport.

        The bounds are calculated from the actual track boundaries,
        expanded by a proportional world-space margin.

        Args:
            track: Validated racing track.
            viewport: (x, y, width, height) screen rectangle.
            padding: Minimum screen-space padding in pixels.
            world_margin: Extra world-space margin as a fraction of
                the track's width and height.

        Returns:
            A camera fitted to the track.

        Raises:
            TypeError: If track is not a Track.
            ValueError: If viewport or world_margin is invalid.
        """

        if not isinstance(track, Track):
            raise TypeError("track must be a Track instance.")

        if not isinstance(viewport, tuple) or len(viewport) != 4:
            raise ValueError("viewport must be a tuple of (x, y, width, height).")

        if isinstance(world_margin, bool) or not isinstance(world_margin, Real):
            raise ValueError("world_margin must be a finite non-negative number.")

        try:
            world_margin = float(world_margin)
        except (OverflowError, TypeError, ValueError) as error:
            raise ValueError("world_margin must be a finite non-negative number.") from error

        if not isfinite(world_margin) or world_margin < 0.0:
            raise ValueError("world_margin must be a finite non-negative number.")

        boundary_points = track.left_boundary + track.right_boundary

        min_x = min(point.x for point in boundary_points)
        max_x = max(point.x for point in boundary_points)
        min_y = min(point.y for point in boundary_points)
        max_y = max(point.y for point in boundary_points)

        margin_x = (max_x - min_x) * world_margin
        margin_y = (max_y - min_y) * world_margin

        return cls(
            viewport_x=viewport[0],
            viewport_y=viewport[1],
            viewport_width=viewport[2],
            viewport_height=viewport[3],
            min_x=min_x - margin_x,
            max_x=max_x + margin_x,
            min_y=min_y - margin_y,
            max_y=max_y + margin_y,
            padding=padding,
        )

    @property
    def world_width(self) -> float:
        """Width of the camera's world-space bounds."""
        return self.max_x - self.min_x

    @property
    def world_height(self) -> float:
        """Height of the camera's world-space bounds."""
        return self.max_y - self.min_y

    @property
    def scale(self) -> float:
        """Uniform number of screen pixels per world-space metre."""

        available_width = self.viewport_width - 2 * self.padding
        available_height = self.viewport_height - 2 * self.padding

        return min(
            available_width / self.world_width,
            available_height / self.world_height,
        )

    @property
    def rendered_width(self) -> float:
        """Width occupied by the world bounds on screen."""
        return self.world_width * self.scale

    @property
    def rendered_height(self) -> float:
        """Height occupied by the world bounds on screen."""
        return self.world_height * self.scale

    @property
    def offset_x(self) -> float:
        """Horizontal screen offset used to centre the world bounds."""
        return self.viewport_x + (self.viewport_width - self.rendered_width) / 2.0

    @property
    def offset_y(self) -> float:
        """Vertical screen offset used to centre the world bounds."""
        return self.viewport_y + (self.viewport_height - self.rendered_height) / 2.0

    def world_to_screen(
        self,
        point: Point2D,
    ) -> tuple[float, float]:
        """Convert a world-space point into floating-point screen coordinates.

        The returned coordinates are deliberately not rounded.
        Drawing code can round them when passing them to Pygame.
        """

        if not isinstance(point, Point2D):
            raise TypeError("point must be a Point2D instance.")

        screen_x = self.offset_x + (point.x - self.min_x) * self.scale

        screen_y = self.offset_y + self.rendered_height - (point.y - self.min_y) * self.scale

        return screen_x, screen_y

    def screen_to_world(
        self,
        screen_x: float,
        screen_y: float,
    ) -> Point2D:
        """Convert screen coordinates back into world-space coordinates."""

        coordinates = []

        for name, value in (
            ("screen_x", screen_x),
            ("screen_y", screen_y),
        ):
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"{name} must be a finite number.")

            try:
                value = float(value)
            except (OverflowError, TypeError, ValueError) as error:
                raise ValueError(f"{name} must be a finite number.") from error

            if not isfinite(value):
                raise ValueError(f"{name} must be a finite number.")

            coordinates.append(value)

        screen_x, screen_y = coordinates

        world_x = self.min_x + (screen_x - self.offset_x) / self.scale

        world_y = self.min_y + (self.offset_y + self.rendered_height - screen_y) / self.scale

        return Point2D(world_x, world_y)
