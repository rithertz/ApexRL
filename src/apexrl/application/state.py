"""Explicit application lifecycle and interaction modes for ApexRL."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum


class ApplicationStatus(StrEnum):
    """Permitted lifecycle states of the interactive application."""

    RUNNING = "running"
    PAUSED = "paused"
    TERMINATED = "terminated"


class DrivingMode(StrEnum):
    """Source of vehicle control commands."""

    MANUAL = "manual"
    CLASSICAL = "classical"


class CameraMode(StrEnum):
    """Available application camera presentations."""

    OVERVIEW = "overview"
    FOLLOW = "follow"


@dataclass(frozen=True, slots=True)
class ApplicationState:
    """Immutable application state with validated lifecycle transitions.

    Driving and camera modes are presentation/application choices.
    They do not change the underlying simulation state.
    """

    status: ApplicationStatus = ApplicationStatus.RUNNING
    driving_mode: DrivingMode = DrivingMode.MANUAL
    camera_mode: CameraMode = CameraMode.OVERVIEW

    def __post_init__(self) -> None:
        """Validate application state values."""
        if not isinstance(self.status, ApplicationStatus):
            raise TypeError("status must be an ApplicationStatus.")

        if not isinstance(self.driving_mode, DrivingMode):
            raise TypeError("driving_mode must be a DrivingMode.")

        if not isinstance(self.camera_mode, CameraMode):
            raise TypeError("camera_mode must be a CameraMode.")

    def transition_to(self, target: ApplicationStatus) -> ApplicationState:
        """Return a new state after a permitted lifecycle transition.

        Permitted transitions:
            RUNNING -> PAUSED
            RUNNING -> TERMINATED
            PAUSED -> RUNNING
            PAUSED -> TERMINATED

        TERMINATED is final. Repeated transitions are rejected.
        """

        if not isinstance(target, ApplicationStatus):
            raise TypeError("target must be an ApplicationStatus.")

        if target is self.status:
            raise ValueError(f"Application is already {self.status.value}.")

        permitted = {
            ApplicationStatus.RUNNING: {
                ApplicationStatus.PAUSED,
                ApplicationStatus.TERMINATED,
            },
            ApplicationStatus.PAUSED: {
                ApplicationStatus.RUNNING,
                ApplicationStatus.TERMINATED,
            },
            ApplicationStatus.TERMINATED: set(),
        }

        if target not in permitted[self.status]:
            raise ValueError(
                f"Cannot transition application from {self.status.value} to {target.value}."
            )

        return replace(self, status=target)
