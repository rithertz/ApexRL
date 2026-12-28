"""Tests for the ApexRL classical racing agent."""

from math import atan2, isfinite

import pytest

from apexrl.agents import (
    ClassicalRacingAgent,
    PurePursuitConfig,
    SpeedControllerConfig,
)
from apexrl.track import create_oval_track
from apexrl.vehicle.dynamics import VehicleState
from apexrl.vehicle.vehicle_config import VehicleConfig


@pytest.fixture
def track():
    return create_oval_track()


@pytest.fixture
def initial_state(track):
    start = track.centerline[0]
    following = track.centerline[1]

    return VehicleState(
        x=start.x,
        y=start.y,
        heading=atan2(
            following.y - start.y,
            following.x - start.x,
        ),
        speed=0.0,
    )


@pytest.fixture
def agent():
    return ClassicalRacingAgent()


def test_agent_initializes_with_default_configuration(agent):
    assert isinstance(agent, ClassicalRacingAgent)


def test_agent_returns_vehicle_control(agent, track, initial_state):
    control = agent.compute_control(track, initial_state)

    assert -1.0 <= control.steering <= 1.0
    assert 0.0 <= control.throttle <= 1.0
    assert 0.0 <= control.brake <= 1.0


def test_agent_returns_finite_control_values(agent, track, initial_state):
    control = agent.compute_control(track, initial_state)

    assert isfinite(control.steering)
    assert isfinite(control.throttle)
    assert isfinite(control.brake)


def test_agent_accelerates_below_target_speed(track, initial_state):
    agent = ClassicalRacingAgent(
        speed_config=SpeedControllerConfig(target_speed=12.0),
    )

    control = agent.compute_control(track, initial_state)

    assert control.throttle > 0.0
    assert control.brake == 0.0


def test_agent_brakes_above_target_speed(track, initial_state):
    agent = ClassicalRacingAgent(
        speed_config=SpeedControllerConfig(target_speed=12.0),
    )

    state = VehicleState(
        x=initial_state.x,
        y=initial_state.y,
        heading=initial_state.heading,
        speed=18.0,
    )

    control = agent.compute_control(track, state)

    assert control.throttle == 0.0
    assert control.brake > 0.0


def test_agent_applies_no_throttle_or_brake_at_target_speed(
    track,
    initial_state,
):
    agent = ClassicalRacingAgent(
        speed_config=SpeedControllerConfig(target_speed=12.0),
    )

    state = VehicleState(
        x=initial_state.x,
        y=initial_state.y,
        heading=initial_state.heading,
        speed=12.0,
    )

    control = agent.compute_control(track, state)

    assert control.throttle == 0.0
    assert control.brake == 0.0


def test_agent_never_applies_throttle_and_brake_simultaneously(
    agent,
    track,
    initial_state,
):
    for speed in (0.0, 5.0, 12.0, 18.0, 25.0):
        state = VehicleState(
            x=initial_state.x,
            y=initial_state.y,
            heading=initial_state.heading,
            speed=speed,
        )

        control = agent.compute_control(track, state)

        assert not (control.throttle > 0.0 and control.brake > 0.0)


def test_agent_uses_custom_vehicle_configuration(track, initial_state):
    vehicle_config = VehicleConfig(
        max_speed=20.0,
        max_acceleration=4.0,
        max_braking=8.0,
    )

    agent = ClassicalRacingAgent(
        vehicle_config=vehicle_config,
        speed_config=SpeedControllerConfig(target_speed=15.0),
    )

    control = agent.compute_control(track, initial_state)

    assert control.throttle == pytest.approx(1.0)
    assert control.brake == 0.0


def test_agent_accepts_custom_steering_configuration(track, initial_state):
    agent = ClassicalRacingAgent(
        steering_config=PurePursuitConfig(lookahead_distance=12.0),
    )

    control = agent.compute_control(track, initial_state)

    assert -1.0 <= control.steering <= 1.0


def test_agent_rejects_invalid_vehicle_configuration():
    with pytest.raises(TypeError, match="vehicle_config"):
        ClassicalRacingAgent(vehicle_config="invalid")


def test_agent_rejects_invalid_track(agent, initial_state):
    with pytest.raises(TypeError, match="track"):
        agent.compute_control("invalid", initial_state)


def test_agent_rejects_invalid_vehicle_state(agent, track):
    with pytest.raises(TypeError, match="state"):
        agent.compute_control(track, "invalid")


def test_agent_rejects_speed_target_above_vehicle_limit():
    with pytest.raises(ValueError, match="max_speed"):
        ClassicalRacingAgent(
            vehicle_config=VehicleConfig(max_speed=15.0),
            speed_config=SpeedControllerConfig(target_speed=20.0),
        )
