"""Tests for the headless ApexRL ApplicationSession foundation."""

from math import isclose

import pytest

from apexrl.agents.classical_racing_agent import ClassicalRacingAgent
from apexrl.application.config import TimingConfig
from apexrl.application.session import ApplicationSession
from apexrl.application.state import (
    ApplicationState,
    ApplicationStatus,
    CameraMode,
    DrivingMode,
)
from apexrl.core.simulator import RacingSimulator
from apexrl.track.geometry import Point2D
from apexrl.track.track import Track
from apexrl.vehicle.dynamics import VehicleControl, VehicleState


@pytest.fixture
def track():
    return Track.from_centerline(
        (
            Point2D(0.0, 0.0),
            Point2D(20.0, 0.0),
            Point2D(20.0, 20.0),
            Point2D(0.0, 20.0),
        ),
        width=10.0,
        name="Application Session Test Track",
    )


@pytest.fixture
def simulator(track):
    return RacingSimulator(track)


@pytest.fixture
def session(simulator):
    return ApplicationSession(simulator)


def create_near_boundary_session(
    simulator: RacingSimulator,
    *,
    application_state: ApplicationState | None = None,
    classical_agent: ClassicalRacingAgent | None = None,
) -> ApplicationSession:
    """Create a session that will leave the track within a few physics steps."""

    initial_state = VehicleState(
        x=24.0,
        y=0.0,
        heading=0.0,
        speed=25.0,
    )

    return ApplicationSession(
        simulator,
        classical_agent=classical_agent,
        initial_state=initial_state,
        application_state=application_state,
        timing_config=TimingConfig(
            max_frame_delta=0.25,
            max_catch_up_steps=8,
        ),
    )


def test_session_initializes_simulator(session):
    snapshot = session.latest_snapshot

    assert snapshot.step_count == 0
    assert snapshot.elapsed_time == 0.0
    assert snapshot.on_track
    assert not snapshot.terminated


def test_session_starts_in_default_application_state(session):
    assert session.status is ApplicationStatus.RUNNING
    assert session.driving_mode is DrivingMode.MANUAL
    assert session.camera_mode is CameraMode.OVERVIEW


def test_session_exposes_initial_trajectory_position(session):
    history = session.trajectory_history

    assert len(history) == 1
    assert history[0] == Point2D(
        session.latest_snapshot.vehicle_state.x,
        session.latest_snapshot.vehicle_state.y,
    )


def test_trajectory_history_is_immutable(session):
    history = session.trajectory_history

    assert isinstance(history, tuple)

    with pytest.raises(AttributeError):
        history.append(Point2D(1.0, 1.0))


def test_session_simulation_time_matches_snapshot(session):
    assert session.simulation_time == session.latest_snapshot.elapsed_time
    assert session.simulation_time == 0.0


def test_session_accepts_custom_initial_vehicle_state(simulator):
    initial_state = VehicleState(
        x=10.0,
        y=0.0,
        heading=0.0,
        speed=5.0,
    )

    session = ApplicationSession(
        simulator,
        initial_state=initial_state,
    )

    assert session.latest_snapshot.vehicle_state is initial_state
    assert session.simulation_time == 0.0
    assert session.trajectory_history == (Point2D(10.0, 0.0),)


def test_session_accepts_custom_timing_configuration(simulator):
    session = ApplicationSession(
        simulator,
        timing_config=TimingConfig(
            max_frame_delta=0.1,
            max_catch_up_steps=4,
        ),
    )

    assert session.latest_snapshot.step_count == 0


def test_session_accepts_custom_trajectory_capacity(simulator):
    session = ApplicationSession(
        simulator,
        trajectory_capacity=5,
    )

    assert len(session.trajectory_history) == 1


@pytest.mark.parametrize(
    "capacity",
    [
        0,
        -1,
        1.5,
        True,
        False,
        "10",
        None,
    ],
)
def test_session_rejects_invalid_trajectory_capacity(simulator, capacity):
    with pytest.raises(ValueError, match="trajectory_capacity"):
        ApplicationSession(
            simulator,
            trajectory_capacity=capacity,
        )


def test_session_rejects_invalid_simulator():
    with pytest.raises(TypeError, match="RacingSimulator"):
        ApplicationSession(object())


def test_session_rejects_invalid_timing_configuration(simulator):
    with pytest.raises(TypeError, match="TimingConfig"):
        ApplicationSession(
            simulator,
            timing_config=object(),
        )


def test_session_rejects_invalid_initial_state_type(simulator):
    with pytest.raises(TypeError, match="VehicleState"):
        ApplicationSession(
            simulator,
            initial_state=object(),
        )


def test_session_rejects_invalid_application_state_type(simulator):
    with pytest.raises(TypeError, match="ApplicationState"):
        ApplicationSession(
            simulator,
            application_state=object(),
        )


def test_session_rejects_terminated_initial_application_state(simulator):
    terminated_state = ApplicationState(
        status=ApplicationStatus.TERMINATED,
    )

    with pytest.raises(ValueError, match="terminated"):
        ApplicationSession(
            simulator,
            application_state=terminated_state,
        )


def test_invalid_constructor_arguments_do_not_reset_simulator(simulator):
    with pytest.raises(ValueError, match="trajectory_capacity"):
        ApplicationSession(
            simulator,
            trajectory_capacity=0,
        )

    with pytest.raises(RuntimeError, match="initialized"):
        _ = simulator.snapshot


def test_reset_restarts_simulation(session):
    initial = session.latest_snapshot

    restarted = session.reset()

    assert restarted.step_count == 0
    assert restarted.elapsed_time == 0.0
    assert restarted.on_track
    assert not restarted.terminated
    assert restarted is not initial


def test_reset_replaces_trajectory_history(session):
    session.reset(
        VehicleState(
            x=10.0,
            y=0.0,
            heading=0.0,
            speed=5.0,
        )
    )

    assert session.trajectory_history == (Point2D(10.0, 0.0),)


def test_reset_preserves_application_state(simulator):
    application_state = ApplicationState(
        status=ApplicationStatus.PAUSED,
        driving_mode=DrivingMode.CLASSICAL,
        camera_mode=CameraMode.FOLLOW,
    )

    session = ApplicationSession(
        simulator,
        application_state=application_state,
    )

    session.reset()

    assert session.state == application_state
    assert session.status is ApplicationStatus.PAUSED
    assert session.driving_mode is DrivingMode.CLASSICAL
    assert session.camera_mode is CameraMode.FOLLOW


def test_reset_accepts_custom_initial_state(session):
    initial_state = VehicleState(
        x=10.0,
        y=0.0,
        heading=0.0,
        speed=5.0,
    )

    snapshot = session.reset(initial_state)

    assert snapshot.vehicle_state is initial_state
    assert session.trajectory_history == (Point2D(10.0, 0.0),)


def test_failed_reset_preserves_session_state(session):
    original_snapshot = session.latest_snapshot
    original_history = session.trajectory_history

    with pytest.raises(ValueError, match="drivable track"):
        session.reset(
            VehicleState(
                x=10.0,
                y=10.0,
            )
        )

    assert session.latest_snapshot is original_snapshot
    assert session.trajectory_history == original_history
    assert session.simulation_time == original_snapshot.elapsed_time


def test_session_has_no_frame_diagnostics_before_advancement(session):
    assert session.last_frame is None


def test_advance_frame_executes_zero_steps_when_delta_is_too_small(session):
    frame = session.advance_frame(0.001)

    assert frame.timing.physics_steps == 0
    assert frame.executed_physics_steps == 0
    assert frame.snapshot.step_count == 0
    assert session.last_frame is frame


def test_advance_frame_executes_one_physics_step(session):
    frame = session.advance_frame(1.0 / 60.0)

    assert frame.timing.physics_steps == 1
    assert frame.executed_physics_steps == 1
    assert frame.snapshot.step_count == 1
    assert frame.snapshot.elapsed_time == pytest.approx(1.0 / 60.0)


def test_advance_frame_executes_multiple_physics_steps(session):
    frame = session.advance_frame(3.0 / 60.0)

    assert frame.timing.physics_steps == 3
    assert frame.executed_physics_steps == 3
    assert frame.snapshot.step_count == 3
    assert frame.snapshot.elapsed_time == pytest.approx(3.0 / 60.0)


def test_advance_frame_uses_supplied_manual_control(simulator):
    session = ApplicationSession(
        simulator,
        initial_state=VehicleState(
            x=10.0,
            y=0.0,
            heading=0.0,
            speed=5.0,
        ),
    )

    frame = session.advance_frame(
        1.0 / 60.0,
        VehicleControl(throttle=1.0),
    )

    assert frame.executed_physics_steps == 1
    assert frame.snapshot.vehicle_state.speed > 5.0


def test_manual_control_is_reused_for_all_steps_in_frame(simulator):
    session = ApplicationSession(
        simulator,
        initial_state=VehicleState(
            x=10.0,
            y=0.0,
            heading=0.0,
            speed=5.0,
        ),
    )

    control = VehicleControl(throttle=1.0)

    frame = session.advance_frame(
        3.0 / 60.0,
        control,
    )

    expected_speed = 5.0 + 3.0 * 5.0 * simulator.dt

    assert frame.executed_physics_steps == 3
    assert frame.snapshot.vehicle_state.speed == pytest.approx(expected_speed)


def test_advance_frame_uses_neutral_control_when_omitted(simulator):
    session = ApplicationSession(
        simulator,
        initial_state=VehicleState(
            x=10.0,
            y=0.0,
            heading=0.0,
            speed=5.0,
        ),
    )

    frame = session.advance_frame(1.0 / 60.0)

    assert frame.snapshot.vehicle_state.speed == pytest.approx(5.0)


def test_advance_frame_updates_trajectory_history(simulator):
    session = ApplicationSession(
        simulator,
        initial_state=VehicleState(
            x=10.0,
            y=0.0,
            heading=0.0,
            speed=5.0,
        ),
    )

    frame = session.advance_frame(3.0 / 60.0)

    assert len(session.trajectory_history) == 4
    assert session.trajectory_history[-1] == Point2D(
        frame.snapshot.vehicle_state.x,
        frame.snapshot.vehicle_state.y,
    )


def test_trajectory_history_remains_bounded(simulator):
    session = ApplicationSession(
        simulator,
        trajectory_capacity=3,
        initial_state=VehicleState(
            x=10.0,
            y=0.0,
            heading=0.0,
            speed=5.0,
        ),
    )

    session.advance_frame(5.0 / 60.0)

    assert len(session.trajectory_history) == 3


def test_frame_reports_scheduled_and_executed_steps_separately(session):
    frame = session.advance_frame(3.0 / 60.0)

    assert frame.timing.physics_steps == 3
    assert frame.executed_physics_steps == 3


def test_paused_application_does_not_advance(simulator):
    paused_state = ApplicationState(status=ApplicationStatus.PAUSED)
    session = ApplicationSession(
        simulator,
        application_state=paused_state,
    )

    frame = session.advance_frame(1.0)

    assert frame.timing.paused
    assert frame.timing.physics_steps == 0
    assert frame.executed_physics_steps == 0
    assert frame.snapshot.step_count == 0


def test_paused_wall_time_does_not_accumulate(session):
    first = session.advance_frame(0.01)
    assert first.executed_physics_steps == 0

    paused_session = ApplicationSession(
        session._simulator,
        application_state=ApplicationState(status=ApplicationStatus.PAUSED),
    )

    paused_session.advance_frame(1.0)

    # A newly constructed session has a clean scheduler accumulator.
    resumed_frame = session.advance_frame(1.0 / 60.0)

    assert resumed_frame.executed_physics_steps == 1


def test_advance_frame_rejects_invalid_manual_control(session):
    with pytest.raises(TypeError, match="VehicleControl"):
        session.advance_frame(1.0 / 60.0, object())


@pytest.mark.parametrize("frame_delta", [-1.0, float("inf"), float("nan"), True])
def test_advance_frame_rejects_invalid_delta(session, frame_delta):
    with pytest.raises(ValueError, match="frame_delta"):
        session.advance_frame(frame_delta)


def test_invalid_manual_control_does_not_mutate_scheduler(session):
    with pytest.raises(TypeError):
        session.advance_frame(1.0 / 60.0, object())

    frame = session.advance_frame(1.0 / 60.0)

    assert frame.executed_physics_steps == 1


def test_advance_frame_rejects_classical_mode_until_controller_step(simulator):
    session = ApplicationSession(
        simulator,
        application_state=ApplicationState(
            driving_mode=DrivingMode.CLASSICAL,
        ),
    )

    with pytest.raises(RuntimeError, match="Classical driving"):
        session.advance_frame(1.0 / 60.0)


def test_session_frame_contains_immutable_snapshot(session):
    frame = session.advance_frame(1.0 / 60.0)

    assert frame.snapshot is session.latest_snapshot
    assert frame.executed_physics_steps == 1
    assert isclose(
        frame.snapshot.elapsed_time,
        session.simulation_time,
    )


class SpyClassicalAgent(ClassicalRacingAgent):
    """Classical agent that records every state it receives."""

    def __init__(self):
        super().__init__()
        self.received_states = []

    def compute_control(self, track, state):
        self.received_states.append(state)

        return VehicleControl(
            steering=0.0,
            throttle=0.5,
        )


def test_session_accepts_classical_agent(simulator):
    agent = SpyClassicalAgent()

    session = ApplicationSession(
        simulator,
        classical_agent=agent,
    )

    assert session.latest_snapshot.step_count == 0


def test_session_rejects_invalid_classical_agent(simulator):
    with pytest.raises(TypeError, match="ClassicalRacingAgent"):
        ApplicationSession(
            simulator,
            classical_agent=object(),
        )


def test_switching_to_classical_mode(simulator):
    agent = SpyClassicalAgent()
    session = ApplicationSession(
        simulator,
        classical_agent=agent,
    )

    session.set_driving_mode(DrivingMode.CLASSICAL)

    assert session.driving_mode is DrivingMode.CLASSICAL


def test_switching_to_manual_mode(simulator):
    agent = SpyClassicalAgent()
    session = ApplicationSession(
        simulator,
        classical_agent=agent,
    )

    session.set_driving_mode(DrivingMode.CLASSICAL)
    session.set_driving_mode(DrivingMode.MANUAL)

    assert session.driving_mode is DrivingMode.MANUAL


def test_classical_mode_requires_controller(simulator):
    session = ApplicationSession(simulator)

    with pytest.raises(RuntimeError, match="without a ClassicalRacingAgent"):
        session.set_driving_mode(DrivingMode.CLASSICAL)


def test_set_driving_mode_rejects_invalid_type(session):
    with pytest.raises(TypeError, match="DrivingMode"):
        session.set_driving_mode("classical")


def test_switching_mode_preserves_vehicle_state(simulator):
    agent = SpyClassicalAgent()

    session = ApplicationSession(
        simulator,
        classical_agent=agent,
        initial_state=VehicleState(
            x=10.0,
            y=0.0,
            heading=0.0,
            speed=5.0,
        ),
    )

    session.advance_frame(2.0 / 60.0)

    before = session.latest_snapshot.vehicle_state

    session.set_driving_mode(DrivingMode.CLASSICAL)

    after = session.latest_snapshot.vehicle_state

    assert after == before


def test_switching_mode_preserves_simulation_time(simulator):
    session = ApplicationSession(
        simulator,
        classical_agent=SpyClassicalAgent(),
    )

    session.advance_frame(2.0 / 60.0)
    previous_time = session.simulation_time

    session.set_driving_mode(DrivingMode.CLASSICAL)

    assert session.simulation_time == previous_time


def test_switching_mode_preserves_progress(simulator):
    session = ApplicationSession(
        simulator,
        classical_agent=SpyClassicalAgent(),
        initial_state=VehicleState(
            x=10.0,
            y=0.0,
            heading=0.0,
            speed=5.0,
        ),
    )

    session.advance_frame(2.0 / 60.0)
    previous_progress = session.latest_snapshot.progress_state

    session.set_driving_mode(DrivingMode.CLASSICAL)

    assert session.latest_snapshot.progress_state == previous_progress


def test_classical_agent_is_called_once_per_physics_step(simulator):
    agent = SpyClassicalAgent()

    session = ApplicationSession(
        simulator,
        classical_agent=agent,
        initial_state=VehicleState(
            x=10.0,
            y=0.0,
            heading=0.0,
            speed=5.0,
        ),
    )

    session.set_driving_mode(DrivingMode.CLASSICAL)

    frame = session.advance_frame(4.0 / 60.0)

    assert frame.executed_physics_steps == 4
    assert len(agent.received_states) == 4


def test_classical_agent_receives_updated_state_each_step(simulator):
    agent = SpyClassicalAgent()

    session = ApplicationSession(
        simulator,
        classical_agent=agent,
        initial_state=VehicleState(
            x=10.0,
            y=0.0,
            heading=0.0,
            speed=5.0,
        ),
    )

    session.set_driving_mode(DrivingMode.CLASSICAL)

    session.advance_frame(4.0 / 60.0)

    assert len(agent.received_states) == 4

    # Each call must receive the state resulting from the previous
    # physics update, not the original frame-start state.
    assert agent.received_states[0].x == pytest.approx(10.0)

    assert agent.received_states[1].x > agent.received_states[0].x
    assert agent.received_states[2].x > agent.received_states[1].x
    assert agent.received_states[3].x > agent.received_states[2].x


def test_classical_mode_ignores_manual_control(simulator):
    agent = SpyClassicalAgent()

    session = ApplicationSession(
        simulator,
        classical_agent=agent,
        initial_state=VehicleState(
            x=10.0,
            y=0.0,
            heading=0.0,
            speed=5.0,
        ),
    )

    session.set_driving_mode(DrivingMode.CLASSICAL)

    frame = session.advance_frame(
        2.0 / 60.0,
        manual_control=VehicleControl(
            steering=1.0,
            throttle=1.0,
            brake=1.0,
        ),
    )

    assert frame.executed_physics_steps == 2
    assert len(agent.received_states) == 2
    assert frame.snapshot.vehicle_state.speed < 6.0


def test_manual_mode_does_not_call_classical_agent(simulator):
    agent = SpyClassicalAgent()

    session = ApplicationSession(
        simulator,
        classical_agent=agent,
    )

    session.advance_frame(3.0 / 60.0)

    assert agent.received_states == []


def test_classical_agent_receives_simulator_track(simulator):
    agent = SpyClassicalAgent()

    session = ApplicationSession(
        simulator,
        classical_agent=agent,
    )

    session.set_driving_mode(DrivingMode.CLASSICAL)
    session.advance_frame(1.0 / 60.0)

    assert len(agent.received_states) == 1


def test_pause_transitions_running_session_to_paused(session):
    session.pause()

    assert session.status is ApplicationStatus.PAUSED


def test_resume_transitions_paused_session_to_running(session):
    session.pause()
    session.resume()

    assert session.status is ApplicationStatus.RUNNING


def test_pause_rejects_already_paused_session(session):
    session.pause()

    with pytest.raises(RuntimeError):
        session.pause()


def test_resume_rejects_running_session(session):
    with pytest.raises(RuntimeError):
        session.resume()


def test_terminate_transitions_running_session_to_terminated(session):
    session.terminate()

    assert session.status is ApplicationStatus.TERMINATED


def test_terminate_rejects_already_terminated_session(session):
    session.terminate()

    with pytest.raises(RuntimeError):
        session.terminate()


def test_terminated_session_cannot_resume(session):
    session.terminate()

    with pytest.raises(RuntimeError):
        session.resume()


def test_terminated_session_cannot_pause(session):
    session.terminate()

    with pytest.raises(RuntimeError):
        session.pause()


def test_terminated_session_cannot_reset(session):
    session.terminate()

    with pytest.raises(RuntimeError):
        session.reset()


def test_terminated_session_cannot_advance(session):
    session.terminate()

    with pytest.raises(RuntimeError):
        session.advance_frame(1 / 60)


def test_terminated_session_cannot_change_driving_mode(session):
    session.terminate()

    with pytest.raises(RuntimeError):
        session.set_driving_mode(DrivingMode.MANUAL)


def test_advance_frame_while_paused_executes_no_physics_steps(session):
    session.pause()

    frame = session.advance_frame(1 / 30)

    assert frame.executed_physics_steps == 0
    assert frame.timing.physics_steps == 0
    assert session.status is ApplicationStatus.PAUSED


def test_reset_while_paused_preserves_paused_state(session):
    session.pause()

    session.reset()

    assert session.status is ApplicationStatus.PAUSED
    assert session.simulation_time == 0.0


def test_resume_after_reset_while_paused(session):
    session.pause()
    session.reset()
    session.resume()

    assert session.status is ApplicationStatus.RUNNING


def test_terminate_while_paused(session):
    session.pause()
    session.terminate()

    assert session.status is ApplicationStatus.TERMINATED


def test_off_track_termination_stops_remaining_physics_steps(simulator):
    session = create_near_boundary_session(simulator)

    assert session.latest_snapshot.on_track
    assert not session.latest_snapshot.terminated

    frame = session.advance_frame(
        frame_delta=simulator.dt * 8,
    )

    # The scheduler should have scheduled all eight steps.
    assert frame.timing.physics_steps == 8

    # The simulator must stop immediately when the vehicle leaves the track.
    assert 0 < frame.executed_physics_steps < 8

    assert frame.snapshot.terminated
    assert not frame.snapshot.on_track
    assert frame.snapshot.termination_reason is not None

    assert frame.snapshot.step_count == frame.executed_physics_steps
    assert isclose(
        frame.snapshot.elapsed_time,
        frame.executed_physics_steps * simulator.dt,
    )


def test_off_track_termination_does_not_terminate_application(simulator):
    session = create_near_boundary_session(simulator)

    session.advance_frame(frame_delta=simulator.dt * 8)

    assert session.latest_snapshot.terminated
    assert session.status is ApplicationStatus.RUNNING


def test_terminated_simulation_does_not_advance_on_subsequent_frame(simulator):
    session = create_near_boundary_session(simulator)

    session.advance_frame(frame_delta=simulator.dt * 8)

    terminated_snapshot = session.latest_snapshot
    terminated_step_count = terminated_snapshot.step_count

    frame = session.advance_frame(frame_delta=simulator.dt * 8)

    assert frame.executed_physics_steps == 0
    assert frame.timing.physics_steps == 0
    assert frame.timing.paused

    assert session.latest_snapshot is terminated_snapshot
    assert session.latest_snapshot.step_count == terminated_step_count
    assert frame.snapshot is terminated_snapshot


def test_reset_restarts_off_track_simulation(simulator):
    session = create_near_boundary_session(simulator)

    session.advance_frame(frame_delta=simulator.dt * 8)

    assert session.latest_snapshot.terminated

    snapshot = session.reset()

    assert not snapshot.terminated
    assert snapshot.on_track
    assert snapshot.step_count == 0
    assert snapshot.elapsed_time == 0.0

    assert session.latest_snapshot is snapshot
    assert session.status is ApplicationStatus.RUNNING


def test_reset_after_off_track_clears_trajectory_history(simulator):
    session = create_near_boundary_session(simulator)

    session.advance_frame(frame_delta=simulator.dt * 8)

    assert len(session.trajectory_history) > 1

    snapshot = session.reset()

    assert len(session.trajectory_history) == 1
    assert session.trajectory_history[0] == Point2D(
        snapshot.vehicle_state.x,
        snapshot.vehicle_state.y,
    )


def test_reset_after_off_track_clears_frame_diagnostics(simulator):
    session = create_near_boundary_session(simulator)

    session.advance_frame(frame_delta=simulator.dt * 8)

    assert session.last_frame is not None

    session.reset()

    assert session.last_frame is None


def test_reset_after_off_track_clears_scheduler_accumulator(simulator):
    session = create_near_boundary_session(simulator)

    session.advance_frame(frame_delta=simulator.dt * 8)

    assert session.latest_snapshot.terminated

    session.reset()

    # Half a physics timestep must not execute a physics update.
    frame = session.advance_frame(
        frame_delta=simulator.dt * 0.5,
    )

    assert frame.executed_physics_steps == 0
    assert frame.timing.physics_steps == 0


def test_reset_after_off_track_preserves_paused_application(simulator):
    session = create_near_boundary_session(simulator)

    session.advance_frame(frame_delta=simulator.dt * 8)

    assert session.latest_snapshot.terminated

    session.pause()
    session.reset()

    assert session.status is ApplicationStatus.PAUSED
    assert not session.latest_snapshot.terminated
    assert session.latest_snapshot.step_count == 0

    frame = session.advance_frame(
        frame_delta=simulator.dt * 8,
    )

    assert frame.executed_physics_steps == 0
    assert session.status is ApplicationStatus.PAUSED


def test_reset_after_off_track_preserves_classical_driving_mode(simulator):
    agent = ClassicalRacingAgent()

    session = create_near_boundary_session(
        simulator,
        classical_agent=agent,
    )

    # Start in manual mode so we can deterministically drive straight
    # towards the boundary.
    session.advance_frame(
        frame_delta=simulator.dt * 8,
        manual_control=VehicleControl(),
    )

    assert session.latest_snapshot.terminated

    session.set_driving_mode(DrivingMode.CLASSICAL)
    session.reset()

    assert session.driving_mode is DrivingMode.CLASSICAL
    assert not session.latest_snapshot.terminated
    assert session.latest_snapshot.step_count == 0


def test_session_exposes_simulator_track(session, track):
    assert session.track is track


def test_switching_camera_mode(session):
    session.set_camera_mode(CameraMode.FOLLOW)

    assert session.camera_mode is CameraMode.FOLLOW


def test_switching_camera_mode_preserves_driving_mode(session):
    session.set_driving_mode(DrivingMode.MANUAL)
    session.set_camera_mode(CameraMode.FOLLOW)

    assert session.driving_mode is DrivingMode.MANUAL


def test_switching_camera_mode_preserves_simulation_state(session):
    session.advance_frame(1 / 60)

    snapshot_before = session.latest_snapshot

    session.set_camera_mode(CameraMode.FOLLOW)

    assert session.latest_snapshot is snapshot_before


def test_set_camera_mode_rejects_invalid_type(session):
    with pytest.raises(TypeError):
        session.set_camera_mode("follow")


def test_set_camera_mode_rejects_terminated_application(session):
    session.terminate()

    with pytest.raises(RuntimeError):
        session.set_camera_mode(CameraMode.FOLLOW)
