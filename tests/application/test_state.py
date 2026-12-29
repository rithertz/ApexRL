"""Tests for application lifecycle and mode state."""

import pytest

from apexrl.application.state import (
    ApplicationState,
    ApplicationStatus,
    CameraMode,
    DrivingMode,
)


def test_application_state_defaults() -> None:
    state = ApplicationState()

    assert state.status is ApplicationStatus.RUNNING
    assert state.driving_mode is DrivingMode.MANUAL
    assert state.camera_mode is CameraMode.OVERVIEW


def test_running_can_transition_to_paused() -> None:
    state = ApplicationState()

    paused = state.transition_to(ApplicationStatus.PAUSED)

    assert paused.status is ApplicationStatus.PAUSED
    assert state.status is ApplicationStatus.RUNNING


def test_paused_can_transition_to_running() -> None:
    state = ApplicationState(
        status=ApplicationStatus.PAUSED,
    )

    running = state.transition_to(ApplicationStatus.RUNNING)

    assert running.status is ApplicationStatus.RUNNING
    assert state.status is ApplicationStatus.PAUSED


@pytest.mark.parametrize(
    "initial_status",
    [
        ApplicationStatus.RUNNING,
        ApplicationStatus.PAUSED,
    ],
)
def test_active_application_can_terminate(
    initial_status: ApplicationStatus,
) -> None:
    state = ApplicationState(status=initial_status)

    terminated = state.transition_to(ApplicationStatus.TERMINATED)

    assert terminated.status is ApplicationStatus.TERMINATED
    assert state.status is initial_status


def test_terminated_state_cannot_transition() -> None:
    state = ApplicationState(
        status=ApplicationStatus.TERMINATED,
    )

    with pytest.raises(ValueError):
        state.transition_to(ApplicationStatus.RUNNING)

    with pytest.raises(ValueError):
        state.transition_to(ApplicationStatus.PAUSED)


def test_repeated_transition_is_rejected() -> None:
    state = ApplicationState()

    with pytest.raises(ValueError):
        state.transition_to(ApplicationStatus.RUNNING)


def test_transition_preserves_other_modes() -> None:
    state = ApplicationState(
        driving_mode=DrivingMode.CLASSICAL,
        camera_mode=CameraMode.FOLLOW,
    )

    paused = state.transition_to(ApplicationStatus.PAUSED)

    assert paused.driving_mode is DrivingMode.CLASSICAL
    assert paused.camera_mode is CameraMode.FOLLOW


def test_invalid_status_type_is_rejected() -> None:
    with pytest.raises(TypeError):
        ApplicationState(status="running")  # type: ignore[arg-type]


def test_invalid_driving_mode_type_is_rejected() -> None:
    with pytest.raises(TypeError):
        ApplicationState(driving_mode="manual")  # type: ignore[arg-type]


def test_invalid_camera_mode_type_is_rejected() -> None:
    with pytest.raises(TypeError):
        ApplicationState(camera_mode="overview")  # type: ignore[arg-type]


def test_invalid_transition_target_type_is_rejected() -> None:
    state = ApplicationState()

    with pytest.raises(TypeError):
        state.transition_to("paused")  # type: ignore[arg-type]
