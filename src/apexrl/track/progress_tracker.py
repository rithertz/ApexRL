"""Stateful, movement-aware progress tracking for ApexRL."""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, floor, hypot, isfinite, sin
from numbers import Real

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

    The tracker maintains the last accepted position and projection.
    Ambiguous and rejected updates never modify that accepted sample.

    Call reset() after initialization, teleportation, or respawning.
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

        self.track = track
        self.config = config

        self._state: ProgressState | None = None
        self._last_accepted_position: Point2D | None = None
        self._elapsed_since_accepted = 0.0

    @property
    def state(self) -> ProgressState:
        """Return the latest state, or raise if the tracker is uninitialized."""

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
        position, segment_index_hint is required to select the intended one.

        The hint must identify one of the geometrically nearest candidates.
        """

        self._validate_position(position)

        if segment_index_hint is not None:
            if isinstance(segment_index_hint, bool) or not isinstance(segment_index_hint, int):
                raise ValueError("segment_index_hint must be an integer or None.")

            if not 0 <= segment_index_hint < len(self.track.segment_lengths):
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
                    "Reset position is ambiguous between distinct route "
                    "locations. Supply segment_index_hint."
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

    def update(self, position: Point2D, dt: float) -> ProgressState:
        """Update progress using a new position and elapsed simulation time.

        dt is the time elapsed since the preceding attempted update.
        Ambiguous intervals accumulate until an update is accepted.
        Rejected intervals do not accumulate.
        """

        if self._state is None or self._last_accepted_position is None:
            raise RuntimeError("ProgressTracker has not been initialized. Call reset() first.")

        self._validate_position(position)
        self._validate_dt(dt)

        elapsed = self._elapsed_since_accepted + float(dt)
        if not isfinite(elapsed):
            raise ValueError("dt produces a non-finite elapsed tracking interval.")

        max_movement = self.config.max_speed * elapsed + self.config.movement_tolerance
        if not isfinite(max_movement):
            raise ValueError("dt produces a non-finite movement plausibility bound.")

        # A displacement of half a lap or more cannot be uniquely
        # interpreted using wrapped centreline progress.
        if max_movement >= self.track.length / 2.0:
            return self._reject(
                "Elapsed time permits movement of at least half the track.",
                candidate_count=0,
            )

        world_displacement = self._subtract(
            position,
            self._last_accepted_position,
        )
        world_distance = hypot(world_displacement.x, world_displacement.y)

        if world_distance > max_movement:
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

            score = (
                abs(progress_delta - predicted_delta)
                + self.config.distance_weight * projection.distance
            )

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
            score_margin = second.score - best.score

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
            along_track_distance=candidate.projection.along_track_distance,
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
        """Report a rejected attempt without changing accepted progress."""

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
        """Build a diagnostic state around the last accepted sample."""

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

        # Candidates arrive in score order. Each group's first candidate
        # remains its fixed representative, avoiding transitive chaining.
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
        """Estimate along-track movement using a midpoint tangent."""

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
        """Return the shortest signed progress difference in [-L/2, L/2)."""

        length = self.track.length

        return ((candidate_distance - previous_distance + length / 2.0) % length) - length / 2.0

    def _wrapped_distance(self, first: float, second: float) -> float:
        """Return the shortest unsigned separation between wrapped distances."""

        difference = abs(first - second)
        return min(difference, self.track.length - difference)

    @staticmethod
    def _subtract(first: Point2D, second: Point2D) -> Point2D:
        return Point2D(first.x - second.x, first.y - second.y)

    @staticmethod
    def _validate_position(position: Point2D) -> None:
        if not isinstance(position, Point2D):
            raise TypeError("position must be a Point2D instance.")

    @staticmethod
    def _validate_dt(dt: float) -> None:
        if isinstance(dt, bool) or not isinstance(dt, Real):
            raise ValueError("dt must be a finite positive number.")
        try:
            numeric_dt = float(dt)
        except (OverflowError, TypeError, ValueError) as error:
            raise ValueError("dt must be a finite positive number.") from error
        if not isfinite(numeric_dt) or numeric_dt <= 0.0:
            raise ValueError("dt must be a finite positive number.")
