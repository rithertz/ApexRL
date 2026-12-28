"""Headless racing simulation orchestration for ApexRL."""

from math import atan2, isfinite

from apexrl.models.simulation import (
    SimulationSnapshot,
    TerminationReason,
)
from apexrl.sensors.ray_sensor import RaySensor
from apexrl.sensors.ray_sensor_config import RaySensorConfig
from apexrl.track.geometry import Point2D
from apexrl.track.progress_config import ProgressConfig
from apexrl.track.progress_tracker import ProgressTracker
from apexrl.track.track import Track
from apexrl.vehicle.dynamics import VehicleControl, VehicleState
from apexrl.vehicle.vehicle import Vehicle
from apexrl.vehicle.vehicle_config import VehicleConfig


class RacingSimulator:
    """Coordinate vehicle physics, track progress and range sensing.

    The simulator advances in fixed physics timesteps.

    It is deliberately headless: no rendering, window management,
    keyboard input or reinforcement-learning framework is involved.

    Call reset() before accessing snapshot or calling step().
    """

    __slots__ = (
        "_track",
        "_vehicle_config",
        "_sensor_config",
        "_progress_config",
        "_vehicle",
        "_progress_tracker",
        "_sensor",
        "_snapshot",
    )

    def __init__(
        self,
        track: Track,
        vehicle_config: VehicleConfig | None = None,
        sensor_config: RaySensorConfig | None = None,
        progress_config: ProgressConfig | None = None,
    ) -> None:
        """Create a simulator for one immutable racing track.

        Args:
            track: Validated closed racing circuit.
            vehicle_config: Optional vehicle physics configuration.
            sensor_config: Optional ray sensor configuration.
            progress_config: Optional progress tracking configuration.

        Raises:
            TypeError: If an argument has an invalid type.
            ValueError: If progress tracking cannot accommodate the
                configured vehicle maximum speed.
        """

        if not isinstance(track, Track):
            raise TypeError("track must be a Track instance.")

        if vehicle_config is None:
            vehicle_config = VehicleConfig()
        elif not isinstance(vehicle_config, VehicleConfig):
            raise TypeError("vehicle_config must be a VehicleConfig instance.")

        if sensor_config is None:
            sensor_config = RaySensorConfig()
        elif not isinstance(sensor_config, RaySensorConfig):
            raise TypeError("sensor_config must be a RaySensorConfig instance.")

        if progress_config is None:
            progress_config = ProgressConfig()
        elif not isinstance(progress_config, ProgressConfig):
            raise TypeError("progress_config must be a ProgressConfig instance.")

        if progress_config.max_speed < vehicle_config.max_speed:
            raise ValueError(
                "progress_config.max_speed must be greater than or equal to "
                "vehicle_config.max_speed."
            )

        self._track = track
        self._vehicle_config = vehicle_config
        self._sensor_config = sensor_config
        self._progress_config = progress_config

        self._vehicle: Vehicle | None = None
        self._progress_tracker: ProgressTracker | None = None

        self._sensor = RaySensor(sensor_config)
        self._snapshot: SimulationSnapshot | None = None

    @property
    def track(self) -> Track:
        """Return the immutable track used by this simulator."""
        return self._track

    @property
    def dt(self) -> float:
        """Return the fixed physics timestep in seconds."""
        return self._vehicle_config.dt

    @property
    def snapshot(self) -> SimulationSnapshot:
        """Return the latest immutable simulation snapshot."""

        if self._snapshot is None:
            raise RuntimeError("Simulator has not been initialized. Call reset() first.")

        return self._snapshot

    def reset(
        self,
        initial_state: VehicleState | None = None,
        *,
        segment_index_hint: int | None = None,
    ) -> SimulationSnapshot:
        """Initialize or restart the simulation.

        When initial_state is omitted, the vehicle starts at the first
        centreline point, facing along the first centreline segment.

        The default initial speed and steering angle are zero.

        An explicit initial state must place the vehicle reference point
        inside the drivable track area.

        Args:
            initial_state: Optional initial physical vehicle state.
            segment_index_hint: Optional segment hint for resolving
                an ambiguous initial progress projection.

        Returns:
            The initial immutable simulation snapshot.

        Raises:
            TypeError: If initial_state has an invalid type.
            ValueError: If the initial position is outside the track,
                or the progress reset cannot resolve its projection.
        """

        if initial_state is None:
            start = self._track.centerline[0]
            following = self._track.centerline[1]

            heading = atan2(
                following.y - start.y,
                following.x - start.x,
            )

            initial_state = VehicleState(
                x=start.x,
                y=start.y,
                heading=heading,
            )
        elif not isinstance(initial_state, VehicleState):
            raise TypeError("initial_state must be a VehicleState instance.")

        initial_position = Point2D(
            initial_state.x,
            initial_state.y,
        )

        if not self._track.contains_point(initial_position):
            raise ValueError("Initial vehicle position must be inside the drivable track area.")

        # Build replacement components locally. If initialization fails,
        # an existing simulator episode remains untouched.
        vehicle = Vehicle(
            config=self._vehicle_config,
            initial_state=initial_state,
        )

        progress_tracker = ProgressTracker(
            track=self._track,
            config=self._progress_config,
        )

        progress_state = progress_tracker.reset(
            initial_position,
            segment_index_hint=segment_index_hint,
        )

        sensor_readings = self._sensor.measure(
            self._track,
            initial_state,
        )

        initial_snapshot = SimulationSnapshot(
            step_count=0,
            elapsed_time=0.0,
            vehicle_state=initial_state,
            progress_state=progress_state,
            sensor_readings=sensor_readings,
            on_track=True,
            terminated=False,
            termination_reason=None,
        )

        # Commit the new episode only after all initialization succeeds.
        self._vehicle = vehicle
        self._progress_tracker = progress_tracker
        self._snapshot = initial_snapshot

        return initial_snapshot

    def step(self, control: VehicleControl) -> SimulationSnapshot:
        """Advance the simulation by exactly one physics timestep.

        The update sequence is:

            1. Advance vehicle dynamics.
            2. Check drivable track containment.
            3. Update progress if the vehicle remains on track.
            4. Measure the range sensors.
            5. Update simulation time and step count.
            6. Produce an immutable snapshot.

        Leaving the drivable area terminates the episode.

        The final off-track snapshot still contains the vehicle state
        and sensor measurements. Its progress state remains the last
        progress-tracker state from before leaving the track.

        Args:
            control: Normalised steering, throttle and brake inputs.

        Returns:
            The new immutable simulation snapshot.

        Raises:
            TypeError: If control is not a VehicleControl.
            RuntimeError: If reset() has not been called or the episode
                has already terminated.
            ValueError: If the simulation time would become non-finite.
        """

        if not isinstance(control, VehicleControl):
            raise TypeError("control must be a VehicleControl instance.")

        if self._snapshot is None or self._vehicle is None or self._progress_tracker is None:
            raise RuntimeError("Simulator has not been initialized. Call reset() first.")

        if self._snapshot.terminated:
            raise RuntimeError("Cannot step a terminated simulation. Call reset() first.")

        next_elapsed_time = self._snapshot.elapsed_time + self.dt

        if not isfinite(next_elapsed_time):
            raise ValueError("Simulation elapsed time would become non-finite.")

        # Advance one fixed physics timestep.
        vehicle_state = self._vehicle.update(control)

        position = Point2D(
            vehicle_state.x,
            vehicle_state.y,
        )

        on_track = self._track.contains_point(position)

        if on_track:
            progress_state = self._progress_tracker.update(
                position,
                self.dt,
            )
            termination_reason = None
        else:
            # Do not project an off-track position onto the circuit.
            # Preserve the last accepted progress state.
            progress_state = self._progress_tracker.state
            termination_reason = TerminationReason.OFF_TRACK

        sensor_readings = self._sensor.measure(
            self._track,
            vehicle_state,
        )

        next_snapshot = SimulationSnapshot(
            step_count=self._snapshot.step_count + 1,
            elapsed_time=next_elapsed_time,
            vehicle_state=vehicle_state,
            progress_state=progress_state,
            sensor_readings=sensor_readings,
            on_track=on_track,
            terminated=not on_track,
            termination_reason=termination_reason,
        )

        self._snapshot = next_snapshot

        return next_snapshot
