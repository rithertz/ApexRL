"""Metrics and statistical summaries for ApexRL evaluations."""

from dataclasses import dataclass
from math import isfinite, sqrt
from numbers import Integral, Real


def _finite_number(value: object, name: str) -> float:
    """Validate a finite numeric metric."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number.")

    result = float(value)

    if not isfinite(result):
        raise ValueError(f"{name} must be finite.")

    return result


@dataclass(frozen=True, slots=True)
class EpisodeMetrics:
    """Metrics collected from one completed evaluation episode."""

    episode_index: int
    seed: int | None
    episode_return: float
    elapsed_time: float
    physics_ticks: int
    decisions: int
    net_progress: float
    total_path_distance: float
    average_speed: float
    lap_completed: bool
    off_track: bool
    terminated: bool
    truncated: bool
    termination_reason: str | None = None

    def __post_init__(self) -> None:
        """Validate episode metrics."""
        if (
            isinstance(self.episode_index, bool)
            or not isinstance(self.episode_index, Integral)
            or self.episode_index < 0
        ):
            raise ValueError("episode_index must be a non-negative integer.")

        if self.seed is not None and (
            isinstance(self.seed, bool) or not isinstance(self.seed, Integral)
        ):
            raise ValueError("seed must be an integer or None.")

        for name in (
            "episode_return",
            "elapsed_time",
            "net_progress",
            "total_path_distance",
            "average_speed",
        ):
            value = _finite_number(getattr(self, name), name)

            if (
                name
                in (
                    "elapsed_time",
                    "total_path_distance",
                    "average_speed",
                )
                and value < 0.0
            ):
                raise ValueError(f"{name} must be non-negative.")

            object.__setattr__(self, name, value)

        for name in ("physics_ticks", "decisions"):
            value = getattr(self, name)

            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer.")

            object.__setattr__(self, name, int(value))

        for name in ("lap_completed", "off_track", "terminated", "truncated"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean.")

        if self.terminated and self.truncated:
            raise ValueError("An episode cannot be both terminated and truncated.")

        if self.lap_completed and not self.terminated:
            raise ValueError("A completed lap must be a terminated episode.")

        if self.off_track and not self.terminated:
            raise ValueError("An off-track episode must be terminated.")

        if self.termination_reason is not None and not isinstance(self.termination_reason, str):
            raise ValueError("termination_reason must be a string or None.")


@dataclass(frozen=True, slots=True)
class EvaluationSummary:
    """Aggregate statistics across multiple evaluation episodes."""

    episodes: tuple[EpisodeMetrics, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.episodes, tuple) or not self.episodes:
            raise ValueError("episodes must be a non-empty tuple.")

        if not all(isinstance(item, EpisodeMetrics) for item in self.episodes):
            raise TypeError("Every item must be an EpisodeMetrics instance.")

    @property
    def episode_count(self) -> int:
        return len(self.episodes)

    @property
    def success_rate(self) -> float:
        return sum(item.lap_completed for item in self.episodes) / self.episode_count

    @property
    def off_track_rate(self) -> float:
        return sum(item.off_track for item in self.episodes) / self.episode_count

    @property
    def mean_return(self) -> float:
        return self._mean(item.episode_return for item in self.episodes)

    @property
    def std_return(self) -> float:
        return self._population_std(item.episode_return for item in self.episodes)

    @property
    def mean_elapsed_time(self) -> float:
        return self._mean(item.elapsed_time for item in self.episodes)

    @property
    def mean_average_speed(self) -> float:
        return self._mean(item.average_speed for item in self.episodes)

    @property
    def mean_net_progress(self) -> float:
        return self._mean(item.net_progress for item in self.episodes)

    @property
    def mean_lap_time(self) -> float | None:
        successful = [item.elapsed_time for item in self.episodes if item.lap_completed]

        if not successful:
            return None

        return self._mean(successful)

    @staticmethod
    def _mean(values) -> float:
        values = tuple(values)
        return sum(values) / len(values)

    @staticmethod
    def _population_std(values) -> float:
        values = tuple(values)
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        return sqrt(variance)
