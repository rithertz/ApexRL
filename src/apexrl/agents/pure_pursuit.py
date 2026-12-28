"""Pure Pursuit steering controller for ApexRL."""

from bisect import bisect_right
from dataclasses import dataclass
from math import atan2, hypot, isfinite, sin
from numbers import Real

from apexrl.track.geometry import Point2D
from apexrl.track.track import Track
from apexrl.vehicle.dynamics import (
    VehicleState,
    clamp,
    normalize_angle,
)
from apexrl.vehicle.vehicle_config import VehicleConfig


@dataclass(frozen=True, slots=True)
class PurePursuitConfig:
    """Configuration for the Pure Pursuit steering controller."""

    lookahead_distance: float = 8.0

    def __post_init__(self) -> None:
        value = self.lookahead_distance

        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError("lookahead_distance must be a finite positive number.")

        try:
            value = float(value)
        except (OverflowError, TypeError, ValueError) as error:
            raise ValueError("lookahead_distance must be a finite positive number.") from error

        if not isfinite(value) or value <= 0.0:
            raise ValueError("lookahead_distance must be a finite positive number.")

        object.__setattr__(self, "lookahead_distance", value)


class PurePursuitController:
    """Calculate normalized steering commands using Pure Pursuit."""

    __slots__ = ("_vehicle_config", "_config")

    def __init__(
        self,
        vehicle_config: VehicleConfig | None = None,
        config: PurePursuitConfig | None = None,
    ) -> None:
        if vehicle_config is None:
            vehicle_config = VehicleConfig()
        elif not isinstance(vehicle_config, VehicleConfig):
            raise TypeError("vehicle_config must be a VehicleConfig instance.")

        if config is None:
            config = PurePursuitConfig()
        elif not isinstance(config, PurePursuitConfig):
            raise TypeError("config must be a PurePursuitConfig instance.")

        self._vehicle_config = vehicle_config
        self._config = config

    @property
    def config(self) -> PurePursuitConfig:
        """Return the immutable controller configuration."""
        return self._config

    def compute_lookahead_target(
        self,
        track: Track,
        state: VehicleState,
    ) -> Point2D:
        """Return the exact lookahead target used by Pure Pursuit.

        The target is selected by projecting the vehicle onto the
        centreline and advancing by the configured lookahead distance.
        """

        if not isinstance(track, Track):
            raise TypeError("track must be a Track instance.")

        if not isinstance(state, VehicleState):
            raise TypeError("state must be a VehicleState instance.")

        lookahead = self._config.lookahead_distance

        if lookahead >= track.length / 2.0:
            raise ValueError("lookahead_distance must be less than half the track length.")

        position = Point2D(state.x, state.y)
        projection = track.project(position)

        return self._lookahead_point(
            track,
            projection.along_track_distance,
        )

    def compute_steering(
        self,
        track: Track,
        state: VehicleState,
    ) -> float:
        """Calculate a normalized steering command.

        Args:
            track: Validated closed racing circuit.
            state: Current vehicle state.

        Returns:
            Steering command in the range [-1, 1].
            Negative values steer right; positive values steer left.
        """

        if not isinstance(track, Track):
            raise TypeError("track must be a Track instance.")

        if not isinstance(state, VehicleState):
            raise TypeError("state must be a VehicleState instance.")

        target = self.compute_lookahead_target(track, state)

        dx = target.x - state.x
        dy = target.y - state.y

        target_distance = hypot(dx, dy)

        if target_distance <= track.config.geometry_tolerance:
            raise RuntimeError("Pure Pursuit target is too close to the vehicle.")

        target_heading = atan2(dy, dx)
        alpha = normalize_angle(target_heading - state.heading)

        steering_angle = atan2(
            2.0 * self._vehicle_config.wheelbase * sin(alpha),
            target_distance,
        )

        normalized_steering = steering_angle / self._vehicle_config.max_steering_angle

        return clamp(normalized_steering, -1.0, 1.0)

    def _lookahead_point(
        self,
        track: Track,
        current_distance: float,
    ) -> Point2D:
        """Interpolate a point at the configured distance ahead."""

        target_distance = (current_distance + self._config.lookahead_distance) % track.length

        segment_index = (
            bisect_right(
                track.cumulative_lengths,
                target_distance,
            )
            - 1
        )

        segment_index = max(0, segment_index)

        segment_start_distance = track.cumulative_lengths[segment_index]
        segment_length = track.segment_lengths[segment_index]

        parameter = (target_distance - segment_start_distance) / segment_length
        parameter = clamp(parameter, 0.0, 1.0)

        start = track.centerline[segment_index]
        end = track.centerline[(segment_index + 1) % len(track.centerline)]

        return Point2D(
            x=start.x + parameter * (end.x - start.x),
            y=start.y + parameter * (end.y - start.y),
        )
