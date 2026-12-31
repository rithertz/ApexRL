"""Headless application session orchestration for ApexRL."""

from collections import deque
from dataclasses import dataclass
from numbers import Integral

from apexrl.agents.classical_racing_agent import ClassicalRacingAgent
from apexrl.application.config import TimingConfig
from apexrl.application.state import (
    ApplicationState,
    ApplicationStatus,
    CameraMode,
    DrivingMode,
)
from apexrl.application.timing import FixedStepScheduler, FrameTiming
from apexrl.core.simulator import RacingSimulator
from apexrl.models.simulation import SimulationSnapshot
from apexrl.track.geometry import Point2D
from apexrl.track.track import Track
from apexrl.vehicle.dynamics import VehicleControl, VehicleState


@dataclass(frozen=True, slots=True)
class SessionFrame:
    """Diagnostics and resulting state for one application frame.

    physics_steps in FrameTiming describes scheduled work.
    executed_physics_steps describes work actually performed by the
    simulator. These can differ if an episode terminates mid-frame.
    """

    timing: FrameTiming
    executed_physics_steps: int
    snapshot: SimulationSnapshot


class ApplicationSession:
    """Coordinate simulation and application state without rendering.

    The session owns the application-facing lifecycle, fixed-step scheduler,
    latest simulation snapshot and bounded vehicle trajectory history.

    It deliberately has no dependency on Pygame or wall-clock APIs.
    """

    __slots__ = (
        "_simulator",
        "_classical_agent",
        "_scheduler",
        "_state",
        "_trajectory",
        "_latest_snapshot",
        "_last_frame",
    )

    def __init__(
        self,
        simulator: RacingSimulator,
        *,
        classical_agent: ClassicalRacingAgent | None = None,
        timing_config: TimingConfig | None = None,
        trajectory_capacity: int = 1200,
        initial_state: VehicleState | None = None,
        application_state: ApplicationState | None = None,
    ) -> None:
        """Create and initialize an application session."""

        if not isinstance(simulator, RacingSimulator):
            raise TypeError("simulator must be a RacingSimulator instance.")

        if classical_agent is not None and not isinstance(
            classical_agent,
            ClassicalRacingAgent,
        ):
            raise TypeError("classical_agent must be a ClassicalRacingAgent instance or None.")

        if timing_config is not None and not isinstance(
            timing_config,
            TimingConfig,
        ):
            raise TypeError("timing_config must be a TimingConfig instance or None.")

        if (
            isinstance(trajectory_capacity, bool)
            or not isinstance(trajectory_capacity, Integral)
            or trajectory_capacity <= 0
        ):
            raise ValueError("trajectory_capacity must be a positive integer.")

        if initial_state is not None and not isinstance(initial_state, VehicleState):
            raise TypeError("initial_state must be a VehicleState instance or None.")

        if application_state is None:
            application_state = ApplicationState()
        elif not isinstance(application_state, ApplicationState):
            raise TypeError("application_state must be an ApplicationState instance.")

        if application_state.status is ApplicationStatus.TERMINATED:
            raise ValueError("Cannot create a session with a terminated application.")

        self._simulator = simulator
        self._classical_agent = classical_agent
        self._scheduler = FixedStepScheduler(
            physics_dt=simulator.dt,
            config=timing_config,
        )
        self._state = application_state
        self._trajectory: deque[Point2D] = deque(
            maxlen=int(trajectory_capacity),
        )
        self._last_frame: SessionFrame | None = None

        self._latest_snapshot = simulator.reset(initial_state)
        self._record_position(self._latest_snapshot)

    @property
    def latest_snapshot(self) -> SimulationSnapshot:
        """Return the latest immutable simulation snapshot."""
        return self._latest_snapshot

    @property
    def track(self) -> Track:
        """Return the track associated with this session."""
        return self._simulator.track

    @property
    def state(self) -> ApplicationState:
        """Return the immutable application state."""
        return self._state

    @property
    def driving_mode(self) -> DrivingMode:
        """Return the currently selected driving mode."""
        return self._state.driving_mode

    @property
    def camera_mode(self) -> CameraMode:
        """Return the currently selected camera mode."""
        return self._state.camera_mode

    @property
    def status(self) -> ApplicationStatus:
        """Return the application lifecycle status."""
        return self._state.status

    @property
    def trajectory_history(self) -> tuple[Point2D, ...]:
        """Return an immutable copy of the retained vehicle positions."""
        return tuple(self._trajectory)

    @property
    def simulation_time(self) -> float:
        """Return elapsed simulation time in seconds."""
        return self._latest_snapshot.elapsed_time

    @property
    def last_frame(self) -> SessionFrame | None:
        """Return the most recent frame diagnostics, if available."""
        return self._last_frame

    def _record_position(self, snapshot: SimulationSnapshot) -> None:
        """Append a snapshot's vehicle position to bounded history."""
        state = snapshot.vehicle_state
        self._trajectory.append(Point2D(state.x, state.y))

    def reset(
        self,
        initial_state: VehicleState | None = None,
    ) -> SimulationSnapshot:
        """Restart simulation and synchronize session-owned state.

        The current application lifecycle and selected driving/camera modes
        are preserved.
        """

        if self._state.status is ApplicationStatus.TERMINATED:
            raise RuntimeError("Cannot reset a terminated application session.")

        if initial_state is not None and not isinstance(initial_state, VehicleState):
            raise TypeError("initial_state must be a VehicleState instance or None.")

        snapshot = self._simulator.reset(initial_state)

        self._scheduler.reset_accumulator()
        self._trajectory.clear()
        self._latest_snapshot = snapshot
        self._last_frame = None
        self._record_position(snapshot)

        return snapshot

    def pause(self) -> None:
        """Pause the application session.

        Pausing clears any partially accumulated frame time so that
        resuming does not cause unexpected catch-up physics steps.

        Raises:
            RuntimeError: If the application is already paused or terminated.
        """

        if self._state.status is not ApplicationStatus.RUNNING:
            raise RuntimeError(
                f"Cannot pause an application session in {self._state.status.name} state."
            )

        self._state = self._state.transition_to(ApplicationStatus.PAUSED)
        self._scheduler.reset_accumulator()

    def resume(self) -> None:
        """Resume a paused application session.

        Raises:
            RuntimeError: If the application is not currently paused.
        """

        if self._state.status is not ApplicationStatus.PAUSED:
            raise RuntimeError(
                f"Cannot resume an application session in {self._state.status.name} state."
            )

        self._state = self._state.transition_to(ApplicationStatus.RUNNING)

    def terminate(self) -> None:
        """Permanently terminate the application session.

        A terminated session cannot be resumed, reset, or advanced.

        Raises:
            RuntimeError: If the application is already terminated.
        """

        if self._state.status is ApplicationStatus.TERMINATED:
            raise RuntimeError("Application session is already terminated.")

        self._state = self._state.transition_to(ApplicationStatus.TERMINATED)
        self._scheduler.reset_accumulator()

    def set_driving_mode(self, mode: DrivingMode) -> None:
        """Change the source of vehicle control without resetting simulation.

        Switching modes does not modify vehicle state, progress, or
        simulation time.

        Raises:
            TypeError: If mode is not a DrivingMode.
            RuntimeError: If classical mode is selected without a controller.
        """

        if not isinstance(mode, DrivingMode):
            raise TypeError("mode must be a DrivingMode instance.")

        if mode is DrivingMode.CLASSICAL and self._classical_agent is None:
            raise RuntimeError("Cannot select classical driving without a ClassicalRacingAgent.")

        if self._state.status is ApplicationStatus.TERMINATED:
            raise RuntimeError("Cannot change driving mode of a terminated application session.")

        self._state = ApplicationState(
            status=self._state.status,
            driving_mode=mode,
            camera_mode=self._state.camera_mode,
        )

    def set_camera_mode(self, mode: CameraMode) -> None:
        """Change the selected camera mode without modifying simulation."""

        if not isinstance(mode, CameraMode):
            raise TypeError("mode must be a CameraMode instance.")

        if self._state.status is ApplicationStatus.TERMINATED:
            raise RuntimeError("Cannot change camera mode of a terminated application session.")

        self._state = ApplicationState(
            status=self._state.status,
            driving_mode=self._state.driving_mode,
            camera_mode=mode,
        )

    def advance_frame(
        self,
        frame_delta: float,
        manual_control: VehicleControl | None = None,
    ) -> SessionFrame:
        """Advance the simulation for one explicitly timed application frame.

        Manual control is sampled once per frame and reused for every
        physics step scheduled during that frame. When no manual control
        is supplied, neutral control is used.

        Classical driving recomputes its control command before every
        physics update using the latest vehicle state.

        Args:
            frame_delta: Wall-clock seconds since the previous frame.
            manual_control: Optional manual command for this frame.

        Returns:
            Frame timing diagnostics, actual physics step count and
            the latest simulation snapshot.

        Raises:
            RuntimeError: If the application is terminated, or classical
                driving is selected without a configured controller.
            TypeError: If manual_control has an invalid type.
            ValueError: If frame_delta is invalid.
        """

        if self._state.status is ApplicationStatus.TERMINATED:
            raise RuntimeError("Cannot advance a terminated application session.")

        if manual_control is not None and not isinstance(
            manual_control,
            VehicleControl,
        ):
            raise TypeError("manual_control must be a VehicleControl instance or None.")

        if self._state.driving_mode is DrivingMode.CLASSICAL and self._classical_agent is None:
            raise RuntimeError("Classical driving requires a configured ClassicalRacingAgent.")

        simulation_terminated = self._latest_snapshot.terminated
        physics_suspended = self._state.status is ApplicationStatus.PAUSED or simulation_terminated

        timing = self._scheduler.advance(
            frame_delta,
            paused=physics_suspended,
        )

        executed_steps = 0

        for _ in range(timing.physics_steps):
            if self._state.driving_mode is DrivingMode.CLASSICAL:
                # Recompute control using the latest state before every
                # physics update.
                assert self._classical_agent is not None

                control = self._classical_agent.compute_control(
                    self._simulator.track,
                    self._latest_snapshot.vehicle_state,
                )
            else:
                # Manual input is sampled once per rendered frame and reused
                # for every physics update scheduled in that frame.
                control = manual_control if manual_control is not None else VehicleControl()

            snapshot = self._simulator.step(control)

            self._latest_snapshot = snapshot
            self._record_position(snapshot)
            executed_steps += 1

            if snapshot.terminated:
                break

        frame = SessionFrame(
            timing=timing,
            executed_physics_steps=executed_steps,
            snapshot=self._latest_snapshot,
        )
        self._last_frame = frame

        return frame
