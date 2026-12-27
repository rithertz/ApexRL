"""Configuration parameters for the ApexRL progress tracker."""

from dataclasses import dataclass
from math import isfinite
from numbers import Real


def _is_finite_real(value: object) -> bool:
    """Return whether value is a finite real number, excluding booleans."""
    if isinstance(value, bool) or not isinstance(value, Real):
        return False

    try:
        return isfinite(value)
    except (OverflowError, TypeError):
        return False


def _validate_positive_finite(name: str, value: float) -> None:
    """Validate a finite numeric value greater than zero."""
    if not _is_finite_real(value) or value <= 0.0:
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")


def _validate_non_negative_finite(name: str, value: float) -> None:
    """Validate a finite numeric value greater than or equal to zero."""
    if not _is_finite_real(value) or value < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")


@dataclass(frozen=True, slots=True)
class ProgressConfig:
    """Movement and candidate-selection constraints for progress tracking.

    Distances are measured in metres and speed in metres per second.

    The candidate score combines:
      - disagreement between observed displacement and predicted
        along-track displacement;
      - distance from the vehicle to the candidate centreline projection.

    Both terms have units of metres. A distance_weight of 1.0 gives
    them equal weight.

    These parameters describe tracker behaviour, not vehicle dynamics.
    max_speed should be chosen to accommodate the fastest physically
    possible vehicle movement in the simulation.
    """

    max_speed: float = 40.0
    movement_tolerance: float = 0.25
    distance_weight: float = 1.0
    ambiguity_score_margin: float = 0.25
    ambiguity_progress_separation: float = 2.0
    direction_epsilon: float = 0.02

    def __post_init__(self) -> None:
        """Validate all progress-tracking parameters."""
        _validate_positive_finite("max_speed", self.max_speed)
        _validate_positive_finite("movement_tolerance", self.movement_tolerance)
        _validate_non_negative_finite("distance_weight", self.distance_weight)
        _validate_positive_finite("ambiguity_score_margin", self.ambiguity_score_margin)
        _validate_positive_finite(
            "ambiguity_progress_separation",
            self.ambiguity_progress_separation,
        )
        _validate_positive_finite("direction_epsilon", self.direction_epsilon)
