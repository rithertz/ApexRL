"""Configuration parameters for the ApexRL track system."""

from dataclasses import dataclass
from math import isfinite
from numbers import Real


def _validate_positive_finite(name: str, value: float) -> None:
    """Validate a positive finite numeric configuration value."""

    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not isfinite(value)
        or value <= 0.0
    ):
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")


@dataclass(frozen=True, slots=True)
class TrackConfig:
    """Geometric constraints and dimensions for a racing track."""

    track_width: float = 10.0
    min_segment_length: float = 0.05
    geometry_tolerance: float = 1e-9
    max_miter_ratio: float = 4.0

    def __post_init__(self) -> None:
        """Validate all track configuration parameters."""

        _validate_positive_finite("track_width", self.track_width)
        _validate_positive_finite("min_segment_length", self.min_segment_length)
        _validate_positive_finite("geometry_tolerance", self.geometry_tolerance)
        _validate_positive_finite("max_miter_ratio", self.max_miter_ratio)

        if self.geometry_tolerance >= self.min_segment_length:
            raise ValueError("geometry_tolerance must be smaller than min_segment_length.")

        if self.max_miter_ratio < 1.0:
            raise ValueError("max_miter_ratio must be at least 1.0.")
