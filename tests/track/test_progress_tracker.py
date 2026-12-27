"""Stateful, movement-aware progress tracking for ApexRL."""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, floor, hypot, isfinite, sin
from numbers import Real

import pytest

from apexrl.track.geometry import Point2D
from apexrl.track.progress import (
    ProgressDirection,
    ProgressState,
    ProgressStatus,
)
from apexrl.track.progress_config import ProgressConfig
from apexrl.track.projection import TrackProjection
from apexrl.track.track import Track


@dataclass(frozen=True, slots=True)
class _ScoredCandidate:
    """Internal candidate data used during one tracker update."""

    projection: TrackProjection
    progress_delta: float
    predicted_delta: float
    score: float


class ProgressTracker:
    """Track signed, temporally consistent progress around a closed circuit.

    Track.project_candidates() provides geometric possibilities.

    ProgressTracker uses temporal information to select a plausible
    route location and maintain signed, unwrapped progress.

    Ambiguous and rejected updates never modify the last accepted sample.

    Call reset() after initialization, teleportation or respawning.
    """

    def __init__(
        self,
        track: Track,
        config: ProgressConfig | None = None,
    ) -> None:
        if not isinstance(track, Track):
            raise TypeError("track must be a Track instance.")

        if config is None:
            config = ProgressConfig()
        elif not isinstance(config, ProgressConfig):
            raise TypeError("config must be a ProgressConfig instance.")

        if not isfinite(track.length) or track.length <= 0.0:
            raise ValueError("Track length must be finite and positive.")

        self.track = track
        self.config = config

        self._state: ProgressState | None = None
        self._last_accepted_position: Point2D | None = None
        self._elapsed_since_accepted = 0.0

    @property
    def state(self) -> ProgressState:
        """Return the latest state, or raise if uninitialized."""
        if self._state is None:
            raise RuntimeError("ProgressTracker has not been initialized. Call reset() first.")

        return self._state

    @property
    def is_initialized(self) -> bool:
        """Whether reset() has successfully initialized this tracker."""
        return self._state is not None

    def reset(
        self,
        position: Point2D,
        segment_index_hint: int | None = None,
    ) -> ProgressState:
        """Initialize progress at a position on the track.

        If multiple distinct route locations are equally close to the
        supplied position, segment_index_hint is required.

        The hint must identify one of the geometrically nearest candidates.

        Reset establishes a new progress origin. It does not infer any
        progress or lap history before the reset.
        """
        self._validate_position(position)

        if segment_index_hint is not None:
            if isinstance(segment_index_hint, bool) or not isinstance(segment_index_hint, int):
                raise ValueError("segment_index_hint must be an integer or None.")

            if not (0 <= segment_index_hint < len(self.track.segment_lengths)):
                raise ValueError("segment_index_hint is outside the track.")

        candidates = self.track.project_candidates(position)

        if not candidates:
            raise RuntimeError("Track projection returned no candidates.")

        nearest_distance = candidates[0].distance
        tolerance = self.track.config.geometry_tolerance

        nearest_candidates = [
            candidate
            for candidate in candidates
            if candidate.distance <= nearest_distance + tolerance
        ]

        if segment_index_hint is not None:
            hinted = [
                candidate
                for candidate in nearest_candidates
                if candidate.segment_index == segment_index_hint
            ]

            if not hinted:
                raise ValueError(
                    "segment_index_hint must identify a geometrically nearest projection candidate."
                )

            selected = min(
                hinted,
                key=lambda candidate: (
                    candidate.distance,
                    candidate.segment_index,
                ),
            )

        else:
            route_groups = self._group_reset_candidates(nearest_candidates)

            if len(route_groups) > 1:
                raise ValueError(
                    "Reset position is ambiguous between distinct "
                    "route locations. Supply segment_index_hint."
                )

            selected = min(
                nearest_candidates,
                key=lambda candidate: (
                    candidate.distance,
                    candidate.segment_index,
                ),
            )

        self._last_accepted_position = position
        self._elapsed_since_accepted = 0.0

        along_track_distance = selected.along_track_distance

        self._state = ProgressState(
            projection=selected,
            along_track_distance=along_track_distance,
            total_progress=along_track_distance,
            lap_index=0,
            progress_delta=0.0,
            direction=ProgressDirection.UNRESOLVED,
            status=ProgressStatus.INITIALIZED,
            candidate_count=len(candidates),
        )

        return self._state

    def update(
        self,
        position: Point2D,
        dt: float,
    ) -> ProgressState:
        """Update progress using a new position and elapsed simulation time.

        dt is elapsed time since the preceding attempted update.

        Ambiguous intervals accumulate until a sample is accepted.

        Rejected intervals do not accumulate. A rejected observation
        cannot become plausible merely because time passes afterward.

        The caller must reset after a teleport or respawn.
        """
        if self._state is None or self._last_accepted_position is None:
            raise RuntimeError("ProgressTracker has not been initialized. Call reset() first.")

        self._validate_position(position)
        self._validate_dt(dt)

        dt_value = float(dt)
        elapsed = self._elapsed_since_accepted + dt_value

        if not isfinite(elapsed):
            return self._reject(
                "Elapsed time became non-finite.",
                candidate_count=0,
            )

        max_movement = self.config.max_speed * elapsed + self.config.movement_tolerance

        if not isfinite(max_movement) or max_movement >= self.track.length / 2.0:
            return self._reject(
                "Elapsed time permits movement of at least half the track.",
                candidate_count=0,
            )

        world_displacement = self._subtract(
            position,
            self._last_accepted_position,
        )

        world_distance = hypot(
            world_displacement.x,
            world_displacement.y,
        )

        if not isfinite(world_distance) or world_distance > max_movement:
            return self._reject(
                "World-space displacement exceeds the plausible movement bound.",
                candidate_count=0,
            )

        projections = self.track.project_candidates(position)

        if not projections:
            return self._reject(
                "Track projection returned no candidates.",
                candidate_count=0,
            )

        previous_projection = self._state.projection
        previous_distance = self._state.along_track_distance

        scored_candidates: list[_ScoredCandidate] = []

        for projection in projections:
            progress_delta = self._signed_wrapped_delta(
                projection.along_track_distance,
                previous_distance,
            )

            if abs(progress_delta) > max_movement:
                continue

            predicted_delta = self._predict_progress_delta(
                world_displacement,
                previous_projection.heading,
                projection.heading,
            )

            # Both terms are measured in metres:
            # 1. disagreement with predicted along-track movement;
            # 2. geometric distance from the projected route.
            score = (
                abs(progress_delta - predicted_delta)
                + self.config.distance_weight * projection.distance
            )

            if not isfinite(score):
                continue

            scored_candidates.append(
                _ScoredCandidate(
                    projection=projection,
                    progress_delta=progress_delta,
                    predicted_delta=predicted_delta,
                    score=score,
                )
            )

        if not scored_candidates:
            return self._reject(
                "No projection candidate satisfies the movement bound.",
                candidate_count=len(projections),
            )

        scored_candidates.sort(
            key=lambda candidate: (
                candidate.score,
                candidate.projection.distance,
                candidate.projection.segment_index,
            )
        )

        groups = self._group_scored_candidates(scored_candidates)

        best_group = groups[0]
        best = best_group[0]

        score_margin: float | None = None

        if len(groups) > 1:
            second_group = groups[1]
            second = second_group[0]

            score_margin = max(0.0, second.score - best.score)

            route_separation = abs(second.progress_delta - best.progress_delta)

            if (
                route_separation >= self.config.ambiguity_progress_separation
                and score_margin <= self.config.ambiguity_score_margin
            ):
                self._elapsed_since_accepted = elapsed

                self._state = self._diagnostic_state(
                    status=ProgressStatus.AMBIGUOUS,
                    candidate_count=len(projections),
                    score_margin=score_margin,
                    reason=(
                        "Two distinct route locations have similarly plausible movement scores."
                    ),
                )

                return self._state

        return self._accept(
            position=position,
            candidate=best,
            candidate_count=len(projections),
            score_margin=score_margin,
        )

    def _accept(
        self,
        position: Point2D,
        candidate: _ScoredCandidate,
        candidate_count: int,
        score_margin: float | None,
    ) -> ProgressState:
        """Commit one selected candidate as the latest accepted sample."""
        delta = candidate.progress_delta
        total_progress = self._state.total_progress + delta

        if not isfinite(total_progress):
            return self._reject(
                "Accumulated total progress became non-finite.",
                candidate_count=candidate_count,
            )

        if delta > self.config.direction_epsilon:
            direction = ProgressDirection.FORWARD
        elif delta < -self.config.direction_epsilon:
            direction = ProgressDirection.REVERSE
        else:
            direction = ProgressDirection.STATIONARY

        self._last_accepted_position = position
        self._elapsed_since_accepted = 0.0

        self._state = ProgressState(
            projection=candidate.projection,
            along_track_distance=(candidate.projection.along_track_distance),
            total_progress=total_progress,
            lap_index=floor(total_progress / self.track.length),
            progress_delta=delta,
            direction=direction,
            status=ProgressStatus.TRACKING,
            candidate_count=candidate_count,
            score_margin=score_margin,
        )

        return self._state

    def _reject(
        self,
        reason: str,
        candidate_count: int,
    ) -> ProgressState:
        """Report rejection without changing accepted progress."""
        self._state = self._diagnostic_state(
            status=ProgressStatus.REJECTED,
            candidate_count=candidate_count,
            score_margin=None,
            reason=reason,
        )

        return self._state

    def _diagnostic_state(
        self,
        status: ProgressStatus,
        candidate_count: int,
        score_margin: float | None,
        reason: str,
    ) -> ProgressState:
        """Build diagnostics around the last accepted sample."""
        accepted = self._state

        return ProgressState(
            projection=accepted.projection,
            along_track_distance=accepted.along_track_distance,
            total_progress=accepted.total_progress,
            lap_index=accepted.lap_index,
            progress_delta=0.0,
            direction=ProgressDirection.UNRESOLVED,
            status=status,
            candidate_count=candidate_count,
            score_margin=score_margin,
            reason=reason,
        )

    def _group_reset_candidates(
        self,
        candidates: list[TrackProjection],
    ) -> list[list[TrackProjection]]:
        """Group projections representing the same wrapped route location."""
        tolerance = self.track.config.geometry_tolerance
        groups: list[list[TrackProjection]] = []

        for candidate in sorted(
            candidates,
            key=lambda item: (
                item.along_track_distance,
                item.segment_index,
            ),
        ):
            for group in groups:
                representative = group[0]

                separation = self._wrapped_distance(
                    candidate.along_track_distance,
                    representative.along_track_distance,
                )

                if separation <= tolerance:
                    group.append(candidate)
                    break
            else:
                groups.append([candidate])

        return groups

    def _group_scored_candidates(
        self,
        candidates: list[_ScoredCandidate],
    ) -> list[list[_ScoredCandidate]]:
        """Group equivalent route positions without transitive chaining."""
        tolerance = self.track.config.geometry_tolerance
        groups: list[list[_ScoredCandidate]] = []

        # Candidates arrive in score order. The first candidate remains
        # the fixed representative of its group.
        for candidate in candidates:
            for group in groups:
                representative = group[0]

                separation = abs(candidate.progress_delta - representative.progress_delta)

                if separation <= tolerance:
                    group.append(candidate)
                    break
            else:
                groups.append([candidate])

        return groups

    def _predict_progress_delta(
        self,
        displacement: Point2D,
        previous_heading: float,
        candidate_heading: float,
    ) -> float:
        """Estimate along-track movement using a midpoint tangent.

        This is a local prediction, not a replacement for geometric
        projection. The projection distance remains part of candidate
        scoring.

        If the two tangents nearly oppose one another, the midpoint
        direction is ill-conditioned, so the previous tangent is used.
        """
        previous_tangent = Point2D(
            cos(previous_heading),
            sin(previous_heading),
        )

        candidate_tangent = Point2D(
            cos(candidate_heading),
            sin(candidate_heading),
        )

        midpoint_x = previous_tangent.x + candidate_tangent.x
        midpoint_y = previous_tangent.y + candidate_tangent.y

        midpoint_length = hypot(midpoint_x, midpoint_y)

        if midpoint_length <= self.track.config.geometry_tolerance:
            tangent = previous_tangent
        else:
            tangent = Point2D(
                midpoint_x / midpoint_length,
                midpoint_y / midpoint_length,
            )

        return displacement.x * tangent.x + displacement.y * tangent.y

    def _signed_wrapped_delta(
        self,
        candidate_distance: float,
        previous_distance: float,
    ) -> float:
        """Return shortest signed progress difference in [-L/2, L/2)."""
        length = self.track.length

        return ((candidate_distance - previous_distance + length / 2.0) % length) - length / 2.0

    def _wrapped_distance(
        self,
        first: float,
        second: float,
    ) -> float:
        """Return shortest unsigned separation between wrapped distances."""
        difference = abs(first - second)

        return min(
            difference,
            self.track.length - difference,
        )

    @staticmethod
    def _subtract(
        first: Point2D,
        second: Point2D,
    ) -> Point2D:
        """Return first minus second."""
        return Point2D(
            first.x - second.x,
            first.y - second.y,
        )

    @staticmethod
    def _is_finite_real(value: object) -> bool:
        """Check whether a value is a finite real number."""
        if isinstance(value, bool) or not isinstance(value, Real):
            return False

        try:
            return isfinite(value)
        except (OverflowError, TypeError):
            return False

    @classmethod
    def _validate_position(cls, position: Point2D) -> None:
        """Validate the type and coordinates of a world position."""
        if not isinstance(position, Point2D):
            raise TypeError("position must be a Point2D instance.")

        if not cls._is_finite_real(position.x) or not cls._is_finite_real(position.y):
            raise ValueError("Position coordinates must be finite real numbers.")

    @classmethod
    def _validate_dt(cls, dt: float) -> None:
        """Validate a finite, positive elapsed time."""
        if not cls._is_finite_real(dt) or dt <= 0.0:
            raise ValueError("dt must be a finite positive number.")

    def test_tracker_prefers_geometrically_correct_corner_projection(tracker):
        """A corner candidate must not beat the correct projection."""

        tracker.reset(Point2D(0.0, 5.0))
        tracker.update(Point2D(0.0, 1.0), 0.2)

        state = tracker.update(Point2D(1.0, 0.0), 0.1)

        assert state.status is ProgressStatus.TRACKING
        assert state.along_track_distance == pytest.approx(1.0)
        assert state.progress_delta == pytest.approx(2.0)

    def test_tracker_handles_multiple_forward_laps(tracker):
        """Unwrapped progress should continue increasing across laps."""

        tracker.reset(Point2D(10.0, 0.0))

        # Move around the track in short, plausible increments.
        positions = [
            Point2D(20.0, 0.0),
            Point2D(20.0, 10.0),
            Point2D(20.0, 20.0),
            Point2D(10.0, 20.0),
            Point2D(0.0, 20.0),
            Point2D(0.0, 10.0),
            Point2D(0.0, 0.0),
            Point2D(10.0, 0.0),
        ]

        state = None
        for position in positions:
            state = tracker.update(position, 0.3)

        assert state is not None
        assert state.status is ProgressStatus.TRACKING
        assert state.total_progress == pytest.approx(90.0)
        assert state.lap_index == 1

    def test_tracker_does_not_advance_progress_when_ambiguous(tracker):
        """An ambiguous update must never create a progress reward."""

        tracker.reset(Point2D(10.0, 0.0))
        previous_total = tracker.state.total_progress

        # The centre of the square is equally close to multiple route sections.
        # The movement bound is deliberately large enough to permit the move.
        state = tracker.update(Point2D(10.0, 10.0), 0.4)

        assert state.status in (
            ProgressStatus.AMBIGUOUS,
            ProgressStatus.REJECTED,
        )
        assert state.progress_delta == 0.0
        assert state.total_progress == pytest.approx(previous_total)

    def test_tracker_rejected_update_has_zero_reward_delta(tracker):
        tracker.reset(Point2D(10.0, 0.0))

        state = tracker.update(Point2D(10.0, 10.0), 0.01)

        assert state.status is ProgressStatus.REJECTED
        assert state.progress_delta == 0.0
        assert state.direction is ProgressDirection.UNRESOLVED

    def test_tracker_accepts_reverse_movement_after_forward_movement(tracker):
        tracker.reset(Point2D(10.0, 0.0))

        forward = tracker.update(Point2D(12.0, 0.0), 0.1)
        reverse = tracker.update(Point2D(10.0, 0.0), 0.1)

        assert forward.progress_delta == pytest.approx(2.0)
        assert reverse.progress_delta == pytest.approx(-2.0)
        assert reverse.direction is ProgressDirection.REVERSE
        assert reverse.total_progress == pytest.approx(10.0)

    def test_tracker_rejects_non_finite_position_coordinates(tracker):
        tracker.reset(Point2D(10.0, 0.0))

        with pytest.raises(ValueError):
            tracker.update(Point2D(float("nan"), 0.0), 0.1)

    def test_tracker_rejects_extremely_large_elapsed_time(tracker):
        tracker.reset(Point2D(10.0, 0.0))

        state = tracker.update(Point2D(10.0, 0.0), 1e300)

        assert state.status is ProgressStatus.REJECTED
        assert state.progress_delta == 0.0
        assert state.total_progress == pytest.approx(10.0)

    def test_tracker_rejected_update_does_not_change_last_projection(tracker):
        initial = tracker.reset(Point2D(10.0, 0.0))

        state = tracker.update(Point2D(10.0, 10.0), 0.01)

        assert state.projection == initial.projection
        assert state.along_track_distance == initial.along_track_distance
        assert state.total_progress == initial.total_progress

    def test_tracker_small_accepted_delta_is_preserved(tracker):
        """Direction deadband must not silently erase geometric progress."""

        tracker.reset(Point2D(10.0, 0.0))

        state = tracker.update(Point2D(10.005, 0.0), 0.1)

        assert state.status is ProgressStatus.TRACKING
        assert state.direction is ProgressDirection.STATIONARY
        assert state.progress_delta == pytest.approx(0.005)
