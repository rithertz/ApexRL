"""Integration tests for racing episode termination."""

import numpy as np

from apexrl.agents import ClassicalRacingAgent
from apexrl.environment.config import RacingEnvConfig
from apexrl.environment.racing_env import RacingEnv
from apexrl.track import create_oval_track


def make_env() -> RacingEnv:
    """Create an environment with enough time to complete a lap."""
    return RacingEnv(
        track=create_oval_track(),
        env_config=RacingEnvConfig(
            action_repeat=4,
            episode_time_limit=60.0,
        ),
    )


def control_to_action(control) -> np.ndarray:
    """Convert a classical controller output into a Gymnasium action."""
    return np.array(
        [
            control.steering,
            control.throttle,
            control.brake,
        ],
        dtype=np.float32,
    )


def test_classical_agent_can_complete_a_lap_through_racing_env():
    """Verify that the Gymnasium wrapper preserves classical lap completion."""
    env = make_env()
    agent = ClassicalRacingAgent(vehicle_config=env.vehicle_config)

    observation, _ = env.reset()

    terminated = False
    truncated = False
    final_reward = 0.0
    final_info = {}

    max_decisions = 1000

    for _ in range(max_decisions):
        control = agent.compute_control(
            env.track,
            env.simulator.snapshot.vehicle_state,
        )

        action = control_to_action(control)

        observation, final_reward, terminated, truncated, final_info = env.step(action)

        if terminated or truncated:
            break

    assert terminated, (
        "Classical agent did not reach a terminal state. "
        f"Final progress: {final_info.get('net_progress')}"
    )
    assert not truncated
    assert final_info["lap_completed"] is True
    assert final_info["off_track"] is False

    assert final_info["net_progress"] >= env.track.length

    assert final_info["reward_terminal"] == env.env_config.lap_completion_bonus
    assert final_reward > 0.0

    assert env.observation_space.contains(observation)


def test_aggressive_steering_eventually_causes_off_track_termination():
    """Verify that leaving the drivable area terminates the episode."""
    env = make_env()
    env.reset()

    action = np.array(
        [1.0, 1.0, 0.0],
        dtype=np.float32,
    )

    terminated = False
    truncated = False
    final_reward = 0.0
    final_info = {}

    max_decisions = 300

    for _ in range(max_decisions):
        _, final_reward, terminated, truncated, final_info = env.step(action)

        if terminated or truncated:
            break

    assert terminated, "Aggressive steering did not terminate the episode."
    assert not truncated

    assert final_info["off_track"] is True
    assert final_info["lap_completed"] is False

    assert final_info["reward_terminal"] == env.env_config.off_track_penalty
    assert final_reward < 0.0


def test_off_track_termination_prevents_further_steps():
    """Verify that the environment rejects actions after leaving the track."""
    env = make_env()
    env.reset()

    action = np.array(
        [1.0, 1.0, 0.0],
        dtype=np.float32,
    )

    terminated = False

    for _ in range(300):
        _, _, terminated, truncated, _ = env.step(action)

        if terminated or truncated:
            break

    assert terminated

    try:
        env.step(action)
    except RuntimeError as exc:
        assert "reset" in str(exc).lower()
    else:
        raise AssertionError("Expected RuntimeError after episode termination.")
