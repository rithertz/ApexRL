"""Validated configuration for the ApexRL interactive application."""

from dataclasses import dataclass, field
from math import isfinite
from numbers import Integral, Real


def _positive_integer(value: object, name: str) -> int:
    """Validate a positive integer and return its normalized value."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be a positive integer.")

    result = int(value)

    if result <= 0:
        raise ValueError(f"{name} must be a positive integer.")

    return result


def _positive_float(value: object, name: str) -> float:
    """Validate a finite positive real number and return it as a float."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite positive number.")

    try:
        result = float(value)
    except (OverflowError, TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite positive number.") from error

    if not isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be a finite positive number.")

    return result


@dataclass(frozen=True, slots=True)
class TimingConfig:
    """Wall-clock scheduling limits for the fixed-step application loop.

    physics_dt is intentionally not stored here. It is supplied by the
    simulator so the vehicle configuration remains authoritative.
    """

    max_frame_delta: float = 0.25
    max_catch_up_steps: int = 8

    def __post_init__(self) -> None:
        """Validate and normalize timing limits."""
        object.__setattr__(
            self,
            "max_frame_delta",
            _positive_float(self.max_frame_delta, "max_frame_delta"),
        )
        object.__setattr__(
            self,
            "max_catch_up_steps",
            _positive_integer(self.max_catch_up_steps, "max_catch_up_steps"),
        )


@dataclass(frozen=True, slots=True)
class ApplicationConfig:
    """Immutable configuration for the ApexRL interactive application."""

    title: str = "ApexRL | Apex Performance Lab"
    window_width: int = 1440
    window_height: int = 900
    start_maximized: bool = True
    render_fps: int = 60
    timing: TimingConfig = field(default_factory=TimingConfig)

    def __post_init__(self) -> None:
        """Validate the public application configuration."""
        if not isinstance(self.title, str) or not self.title.strip():
            raise ValueError("title must be a non-empty string.")

        object.__setattr__(self, "title", self.title.strip())

        object.__setattr__(
            self,
            "window_width",
            _positive_integer(self.window_width, "window_width"),
        )
        object.__setattr__(
            self,
            "window_height",
            _positive_integer(self.window_height, "window_height"),
        )
        object.__setattr__(
            self,
            "render_fps",
            _positive_integer(self.render_fps, "render_fps"),
        )

        if not isinstance(self.timing, TimingConfig):
            raise TypeError("timing must be a TimingConfig instance.")
        if not isinstance(self.start_maximized, bool):
            raise ValueError("start_maximized must be a boolean.")
