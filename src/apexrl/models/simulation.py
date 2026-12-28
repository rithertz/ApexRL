"""Immutable simulation state models for ApexRL."""

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from numbers import Integral, Real

from apexrl.sensors.ray_sensor_models import RangeReading
from apexrl.track.progress import ProgressState
from apexrl.vehicle.dynamics import VehicleState


class TerminationReason(StrEnum):
    """Reason why a simulation episode ended."""

    OFF_TRACK = "off_track"


@dataclass(frozen=True, slots=True)
class SimulationSnapshot:
    """Immutable snapshot of the complete racing simulation state.

    A snapshot represents the simulation at one particular physics step.

    It contains:
        - Simulation time and step count.
        - The vehicle's physical state.
        - Track progress information.
        - Range sensor measurements.
        - Track containment and episode termination status.

    This model is independent of rendering and reinforcement-learning
    frameworks.
    """

    step_count: int
    elapsed_time: float
    vehicle_state: VehicleState
    progress_state: ProgressState
    sensor_readings: tuple[RangeReading, ...]
    on_track: bool
    terminated: bool
    termination_reason: TerminationReason | None = None

    def __post_init__(self) -> None:
        """Validate the snapshot's public data contract."""

        if (
            isinstance(self.step_count, bool)
            or not isinstance(self.step_count, Integral)
            or self.step_count < 0
        ):
            raise ValueError("step_count must be a non-negative integer.")

        if (
            isinstance(self.elapsed_time, bool)
            or not isinstance(self.elapsed_time, Real)
            or not self._is_finite(self.elapsed_time)
            or self.elapsed_time < 0.0
        ):
            raise ValueError("elapsed_time must be a finite non-negative number.")

        if not isinstance(self.vehicle_state, VehicleState):
            raise TypeError("vehicle_state must be a VehicleState instance.")

        if not isinstance(self.progress_state, ProgressState):
            raise TypeError("progress_state must be a ProgressState instance.")

        if not isinstance(self.sensor_readings, tuple):
            raise TypeError("sensor_readings must be a tuple.")

        if not all(isinstance(reading, RangeReading) for reading in self.sensor_readings):
            raise TypeError("Every sensor reading must be a RangeReading instance.")

        if not isinstance(self.on_track, bool):
            raise TypeError("on_track must be a boolean.")

        if not isinstance(self.terminated, bool):
            raise TypeError("terminated must be a boolean.")

        if self.termination_reason is not None and not isinstance(
            self.termination_reason,
            TerminationReason,
        ):
            raise TypeError("termination_reason must be a TerminationReason or None.")

        if self.terminated and self.on_track:
            raise ValueError("A terminated simulation cannot be on track.")

        if not self.terminated and not self.on_track:
            raise ValueError("An off-track simulation must be terminated.")

        if self.terminated != (self.termination_reason is not None):
            raise ValueError(
                "A terminated simulation must have a termination reason, "
                "and an active simulation must not have one."
            )

        object.__setattr__(self, "step_count", int(self.step_count))
        object.__setattr__(self, "elapsed_time", float(self.elapsed_time))

    @staticmethod
    def _is_finite(value: Real) -> bool:
        """Check finiteness without leaking overflow errors."""
        try:
            return isfinite(value)
        except (OverflowError, TypeError):
            return False
