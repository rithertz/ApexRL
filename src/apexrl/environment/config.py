"""Configuration parameters for the ApexRL Gymnasium racing environment."""

from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real


def _finite_real(value: object, name: str) -> float:
    """Validate a finite real scalar and return it as a float."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number.")

    try:
        result = float(value)
    except (OverflowError, TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite real number.") from error

    if not isfinite(result):
        raise ValueError(f"{name} must be a finite real number.")

    return result


def _non_negative_finite(value: object, name: str) -> float:
    """Validate a finite non-negative real scalar."""
    result = _finite_real(value, name)

    if result < 0.0:
        raise ValueError(f"{name} must be non-negative.")

    return result


@dataclass(frozen=True, slots=True)
class RacingEnvConfig:
    """Immutable configuration for one Gymnasium racing environment.

    These settings describe agent-level transitions and reward calculation.
    Vehicle physics, sensor geometry and progress tracking remain configured
    by their respective existing configuration classes.
    """

    action_repeat: int = 4
    episode_time_limit: float = 60.0

    progress_reward_weight: float = 2.0
    shaping_reward_weight: float = 0.2

    lap_completion_bonus: float = 5.0
    off_track_penalty: float = -5.0

    gamma_decision: float = 0.99

    def __post_init__(self) -> None:
        """Validate and normalise all environment settings."""

        if (
            isinstance(self.action_repeat, bool)
            or not isinstance(self.action_repeat, Integral)
            or self.action_repeat <= 0
        ):
            raise ValueError("action_repeat must be a positive integer.")

        episode_time_limit = _finite_real(
            self.episode_time_limit,
            "episode_time_limit",
        )
        if episode_time_limit <= 0.0:
            raise ValueError("episode_time_limit must be positive.")

        progress_reward_weight = _non_negative_finite(
            self.progress_reward_weight,
            "progress_reward_weight",
        )
        shaping_reward_weight = _non_negative_finite(
            self.shaping_reward_weight,
            "shaping_reward_weight",
        )

        lap_completion_bonus = _non_negative_finite(
            self.lap_completion_bonus,
            "lap_completion_bonus",
        )
        off_track_penalty = _finite_real(
            self.off_track_penalty,
            "off_track_penalty",
        )
        if off_track_penalty > 0.0:
            raise ValueError("off_track_penalty must be non-positive.")

        gamma_decision = _finite_real(
            self.gamma_decision,
            "gamma_decision",
        )
        if not 0.0 <= gamma_decision <= 1.0:
            raise ValueError("gamma_decision must be between 0.0 and 1.0.")

        object.__setattr__(self, "action_repeat", int(self.action_repeat))
        object.__setattr__(self, "episode_time_limit", episode_time_limit)
        object.__setattr__(self, "progress_reward_weight", progress_reward_weight)
        object.__setattr__(self, "shaping_reward_weight", shaping_reward_weight)
        object.__setattr__(self, "lap_completion_bonus", lap_completion_bonus)
        object.__setattr__(self, "off_track_penalty", off_track_penalty)
        object.__setattr__(self, "gamma_decision", gamma_decision)
