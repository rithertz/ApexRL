"""Integration tests for the classical racing agent with RacingEnv."""

import numpy as np
import pytest

from apexrl.agents import ClassicalRacingAgent
from apexrl.environment.config import RacingEnvConfig
from apexrl.environment.racing_env import RacingEnv
from apexrl.track import create_oval_track


def test_classical_agent_completes_lap_through_gymnasium_environment():
    """Verify that the classical controller can complete a lap through RacingEnv."""
    env = RacingEnv(
        track=create_oval_track(),
        env_config=RacingEnvConfig(
            action_repeat=4,
            episode_time_limit=60.0,
        ),
    )

    agent = ClassicalRacingAgent(
        vehicle_config=env.vehicle_config,
    )

    observation, info = env.reset()

    assert env.observation_space.contains(observation)
    assert info["elapsed_time"] == 0.0

    terminated = False
    truncated = False

    while not (terminated or truncated):
        vehicle_state = env.simulator.snapshot.vehicle_state

        control = agent.compute_control(
            track=env.track,
            state=vehicle_state,
        )

        action = np.array(
            [
                control.steering,
                control.throttle,
                control.brake,
            ],
            dtype=np.float32,
        )

        observation, reward, terminated, truncated, info = env.step(action)

        assert env.observation_space.contains(observation)
        assert np.isfinite(reward)

    assert terminated
    assert not truncated

    assert info["lap_completed"]
    assert not info["off_track"]

    assert info["net_progress"] >= env.track.length
    assert info["elapsed_time"] > 0.0
    assert info["total_path_distance"] > 0.0
    assert info["average_speed"] > 0.0

    assert info["reward_terminal"] == env.env_config.lap_completion_bonus

    assert info["episode_return"] == pytest.approx(
        info["reward_progress_total"]
        + info["reward_shaping_total"]
        + info["reward_terminal_total"],
        abs=1e-9,
    )
