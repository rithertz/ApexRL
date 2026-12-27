"""State definitions for ApexRL's stateful progress tracker."""

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from numbers import Real

from apexrl.track.projection import TrackProjection


class ProgressDirection(StrEnum):
    """Direction of movement along the directed track centreline."""

    FORWARD = "forward"
    REVERSE = "reverse"
    STATIONARY = "stationary"
    UNRESOLVED = "unresolved"


class ProgressStatus(StrEnum):
    """Outcome of the most recent progress-tracking operation."""

    INITIALIZED = "initialized"
    TRACKING = "tracking"
    AMBIGUOUS = "ambiguous"
    REJECTED = "rejected"


@dataclass(frozen=True, slots=True)
class ProgressState:
    """Immutable snapshot of accepted progress and the latest update.

    The projection and progress fields always describe the last accepted
    sample.

    Status and diagnostic fields describe the latest tracker operation.
    Therefore, an ambiguous or rejected update does not erase the last
    accepted progress.

    progress_delta is zero for initialization, ambiguity and rejection.
    For accepted tracking updates, it is the signed geometric progress
    change. It can be positive, negative or very close to zero.
    """

    projection: TrackProjection
    along_track_distance: float
    total_progress: float
    lap_index: int
    progress_delta: float
    direction: ProgressDirection
    status: ProgressStatus
    candidate_count: int = 0
    score_margin: float | None = None
    reason: str | None = None

    def __post_init__(self) -> None:
        """Validate the state snapshot's public data contract."""

        if not isinstance(self.projection, TrackProjection):
            raise TypeError("projection must be a TrackProjection instance.")

        for name in (
            "along_track_distance",
            "total_progress",
            "progress_delta",
        ):
            value = getattr(self, name)

            if isinstance(value, bool) or not isinstance(value, Real) or not self._is_finite(value):
                raise ValueError(f"{name} must be a finite number.")

        if isinstance(self.lap_index, bool) or not isinstance(self.lap_index, int):
            raise ValueError("lap_index must be an integer.")

        if (
            isinstance(self.candidate_count, bool)
            or not isinstance(self.candidate_count, int)
            or self.candidate_count < 0
        ):
            raise ValueError("candidate_count must be a non-negative integer.")

        if self.score_margin is not None:
            if (
                isinstance(self.score_margin, bool)
                or not isinstance(self.score_margin, Real)
                or not self._is_finite(self.score_margin)
                or self.score_margin < 0.0
            ):
                raise ValueError("score_margin must be None or a finite non-negative number.")

        if self.reason is not None and not isinstance(self.reason, str):
            raise TypeError("reason must be None or a string.")

        if not isinstance(self.direction, ProgressDirection):
            raise TypeError("direction must be a ProgressDirection.")

        if not isinstance(self.status, ProgressStatus):
            raise TypeError("status must be a ProgressStatus.")

        if self.status is not ProgressStatus.TRACKING:
            if self.progress_delta != 0.0:
                raise ValueError("progress_delta must be zero unless status is TRACKING.")

        if self.status in (
            ProgressStatus.INITIALIZED,
            ProgressStatus.AMBIGUOUS,
            ProgressStatus.REJECTED,
        ):
            if self.direction is not ProgressDirection.UNRESOLVED:
                raise ValueError("direction must be UNRESOLVED for this status.")

    @staticmethod
    def _is_finite(value: Real) -> bool:
        """Check finiteness without leaking overflow errors."""
        try:
            return isfinite(value)
        except (OverflowError, TypeError):
            return False
