"""Deterministic fixed-step scheduling for the ApexRL application."""

from dataclasses import dataclass
from math import floor, isfinite
from numbers import Real

from apexrl.application.config import TimingConfig


@dataclass(frozen=True, slots=True)
class FrameTiming:
    """Timing decisions made for one rendered application frame.

    Wall-clock measurements and simulation-time scheduling are kept
    separate. Scheduled simulation time is not proof that the simulator
    has advanced; the application must execute the requested physics steps.
    """

    wall_delta: float
    accepted_wall_time: float
    discarded_wall_time: float

    physics_steps: int
    scheduled_simulation_time: float

    dropped_physics_steps: int
    dropped_simulation_time: float

    remaining_accumulator: float
    interpolation_alpha: float
    paused: bool


class FixedStepScheduler:
    """Schedule fixed-duration physics updates independently of rendering.

    Each call to advance() consumes a wall-clock frame delta and returns
    the number of fixed physics updates the application should execute.

    If the frame delta exceeds max_frame_delta, excess wall time is
    discarded and reported.

    If more physics updates are due than max_catch_up_steps, only the
    configured maximum is scheduled. Excess whole physics steps are
    discarded and reported. The fractional accumulator remainder is kept.

    The scheduler never advances a simulator or owns simulation state.
    """

    __slots__ = ("_physics_dt", "_config", "_accumulator")

    def __init__(
        self,
        physics_dt: float,
        config: TimingConfig | None = None,
    ) -> None:
        """Create a scheduler using the simulator's fixed physics timestep."""

        if isinstance(physics_dt, bool) or not isinstance(physics_dt, Real):
            raise ValueError("physics_dt must be a finite positive number.")

        try:
            physics_dt = float(physics_dt)
        except (OverflowError, TypeError, ValueError) as error:
            raise ValueError("physics_dt must be a finite positive number.") from error

        if not isfinite(physics_dt) or physics_dt <= 0.0:
            raise ValueError("physics_dt must be a finite positive number.")

        if config is None:
            config = TimingConfig()
        elif not isinstance(config, TimingConfig):
            raise TypeError("config must be a TimingConfig instance.")

        self._physics_dt = physics_dt
        self._config = config
        self._accumulator = 0.0

    @property
    def physics_dt(self) -> float:
        """Return the fixed duration of one physics update."""
        return self._physics_dt

    @property
    def accumulator(self) -> float:
        """Return the currently retained fractional wall-time remainder."""
        return self._accumulator

    def reset_accumulator(self) -> None:
        """Discard any accumulated fractional time.

        Call this when starting a new episode or when the application
        deliberately needs to synchronize its timing state.
        """
        self._accumulator = 0.0

    def advance(
        self,
        frame_delta: float,
        *,
        paused: bool = False,
    ) -> FrameTiming:
        """Calculate the physics updates due for one rendered frame.

        Args:
            frame_delta: Wall-clock seconds since the previous frame.
            paused: Whether physics updates are currently suspended.

        Returns:
            A FrameTiming report describing accepted wall time,
            scheduled physics updates and any deliberately discarded time.

        Raises:
            ValueError: If frame_delta is not finite and non-negative.
            TypeError: If paused is not a boolean.
        """

        if isinstance(frame_delta, bool) or not isinstance(frame_delta, Real):
            raise ValueError("frame_delta must be a finite non-negative number.")

        try:
            frame_delta = float(frame_delta)
        except (OverflowError, TypeError, ValueError) as error:
            raise ValueError("frame_delta must be a finite non-negative number.") from error

        if not isfinite(frame_delta) or frame_delta < 0.0:
            raise ValueError("frame_delta must be a finite non-negative number.")

        if not isinstance(paused, bool):
            raise TypeError("paused must be a boolean.")

        # Paused wall time must never accumulate into future physics work.
        if paused:
            self.reset_accumulator()

            return FrameTiming(
                wall_delta=frame_delta,
                accepted_wall_time=0.0,
                discarded_wall_time=frame_delta,
                physics_steps=0,
                scheduled_simulation_time=0.0,
                dropped_physics_steps=0,
                dropped_simulation_time=0.0,
                remaining_accumulator=0.0,
                interpolation_alpha=0.0,
                paused=True,
            )

        # Clamp unusually long frames to prevent an unbounded catch-up burst.
        accepted_wall_time = min(
            frame_delta,
            self._config.max_frame_delta,
        )
        discarded_wall_time = frame_delta - accepted_wall_time

        self._accumulator += accepted_wall_time

        # A small relative tolerance avoids losing a step to floating-point
        # representation when accumulated time is effectively a whole tick.
        tolerance = self._physics_dt * 1e-12

        due_steps = floor((self._accumulator + tolerance) / self._physics_dt)

        physics_steps = min(
            due_steps,
            self._config.max_catch_up_steps,
        )

        dropped_physics_steps = due_steps - physics_steps

        # Consume all whole ticks, including explicitly dropped ticks.
        # Only the fractional remainder carries over to the next frame.
        self._accumulator -= due_steps * self._physics_dt

        if self._accumulator < 0.0 and abs(self._accumulator) <= tolerance:
            self._accumulator = 0.0

        interpolation_alpha = self._accumulator / self._physics_dt

        return FrameTiming(
            wall_delta=frame_delta,
            accepted_wall_time=accepted_wall_time,
            discarded_wall_time=discarded_wall_time,
            physics_steps=physics_steps,
            scheduled_simulation_time=physics_steps * self._physics_dt,
            dropped_physics_steps=dropped_physics_steps,
            dropped_simulation_time=dropped_physics_steps * self._physics_dt,
            remaining_accumulator=self._accumulator,
            interpolation_alpha=interpolation_alpha,
            paused=False,
        )
