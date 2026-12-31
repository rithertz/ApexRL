"""World-to-screen camera transformations for ApexRL visualization."""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, isfinite, sin
from numbers import Integral, Real

from apexrl.track.geometry import Point2D
from apexrl.track.track import Track


@dataclass(frozen=True, slots=True)
class Camera:
    """Immutable camera mapping world coordinates into a screen viewport.

    World coordinates use +X right and +Y up.
    Screen coordinates use +X right and +Y down.

    The camera preserves world aspect ratio and supports rotation around
    a world-space centre, with an optional off-centre screen-space anchor.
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
    rotation: float = 0.0
    target_screen_x: float | None = None
    target_screen_y: float | None = None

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

        for name in ("min_x", "max_x", "min_y", "max_y", "rotation"):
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

        for name in ("target_screen_x", "target_screen_y"):
            value = getattr(self, name)

            if value is not None:
                if isinstance(value, bool) or not isinstance(value, Real):
                    raise ValueError(f"{name} must be a finite number or None.")

                try:
                    value = float(value)
                except (OverflowError, TypeError, ValueError) as error:
                    raise ValueError(f"{name} must be a finite number or None.") from error

                if not isfinite(value):
                    raise ValueError(f"{name} must be a finite number or None.")

                object.__setattr__(self, name, value)

    @classmethod
    def from_track(
        cls,
        track: Track,
        *,
        viewport: tuple[int, int, int, int],
        padding: int = 40,
        world_margin: float = 0.10,
    ) -> Camera:
        """Create a camera that fits the complete track into a viewport."""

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
    def center(self) -> Point2D:
        """Return the world-space camera centre."""
        return Point2D(
            (self.min_x + self.max_x) / 2.0,
            (self.min_y + self.max_y) / 2.0,
        )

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
        """Horizontal offset of the unrotated world rectangle."""
        return self.viewport_x + (self.viewport_width - self.rendered_width) / 2.0

    @property
    def offset_y(self) -> float:
        """Vertical offset of the unrotated world rectangle."""
        return self.viewport_y + (self.viewport_height - self.rendered_height) / 2.0

    @property
    def screen_anchor(self) -> tuple[float, float]:
        """Screen position corresponding to the world-space camera centre."""
        return (
            self.target_screen_x
            if self.target_screen_x is not None
            else self.viewport_x + self.viewport_width / 2.0,
            self.target_screen_y
            if self.target_screen_y is not None
            else self.viewport_y + self.viewport_height / 2.0,
        )

    def world_to_screen(
        self,
        point: Point2D,
    ) -> tuple[float, float]:
        """Convert a world-space point into floating-point screen coordinates.

        Rotation is applied around the camera centre. Positive rotation
        follows the mathematical counterclockwise convention in world space.
        """

        if not isinstance(point, Point2D):
            raise TypeError("point must be a Point2D instance.")

        center = self.center
        dx = point.x - center.x
        dy = point.y - center.y

        cos_angle = cos(self.rotation)
        sin_angle = sin(self.rotation)

        rotated_x = dx * cos_angle - dy * sin_angle
        rotated_y = dx * sin_angle + dy * cos_angle

        anchor_x, anchor_y = self.screen_anchor

        screen_x = anchor_x + rotated_x * self.scale
        screen_y = anchor_y - rotated_y * self.scale

        return screen_x, screen_y

    def screen_to_world(
        self,
        screen_x: float,
        screen_y: float,
    ) -> Point2D:
        """Convert screen coordinates back into world coordinates."""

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
        anchor_x, anchor_y = self.screen_anchor

        rotated_x = (screen_x - anchor_x) / self.scale
        rotated_y = (anchor_y - screen_y) / self.scale

        cos_angle = cos(self.rotation)
        sin_angle = sin(self.rotation)

        dx = rotated_x * cos_angle + rotated_y * sin_angle
        dy = -rotated_x * sin_angle + rotated_y * cos_angle

        center = self.center

        return Point2D(
            center.x + dx,
            center.y + dy,
        )
