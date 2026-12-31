"""Gymnasium and Stable-Baselines3 validation tests for ApexRL."""

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env as gym_check_env
from stable_baselines3.common.env_checker import check_env as sb3_check_env

from apexrl.environment.config import RacingEnvConfig
from apexrl.environment.racing_env import RacingEnv
from apexrl.sensors.ray_sensor_config import RaySensorConfig
from apexrl.track import create_oval_track


def make_env(
    *,
    sensor_config: RaySensorConfig | None = None,
    action_repeat: int = 4,
) -> RacingEnv:
    """Create a standard test environment."""
    return RacingEnv(
        track=create_oval_track(),
        sensor_config=sensor_config,
        env_config=RacingEnvConfig(
            action_repeat=action_repeat,
            episode_time_limit=60.0,
        ),
    )


def test_gymnasium_environment_checker():
    """Verify compliance with the Gymnasium environment API."""
    env = make_env()

    gym_check_env(env, skip_render_check=True)


def test_stable_baselines3_environment_checker():
    """Verify compatibility with Stable-Baselines3."""
    env = make_env()

    sb3_check_env(env, warn=True)


def test_random_action_rollouts_produce_valid_observations_and_rewards():
    """Run random actions and validate every resulting transition."""
    env = make_env()

    rng = np.random.default_rng(seed=12345)

    episodes = 5
    decisions_per_episode = 150

    for episode in range(episodes):
        observation, info = env.reset(seed=episode)

        assert env.observation_space.contains(observation)
        assert np.all(np.isfinite(observation))

        for _ in range(decisions_per_episode):
            action = rng.uniform(
                low=env.action_space.low,
                high=env.action_space.high,
            ).astype(np.float32)

            observation, reward, terminated, truncated, info = env.step(action)

            assert env.observation_space.contains(observation)
            assert np.all(np.isfinite(observation))
            assert np.isfinite(reward)

            assert isinstance(terminated, bool)
            assert isinstance(truncated, bool)

            assert np.isfinite(info["elapsed_time"])
            assert np.isfinite(info["net_progress"])
            assert np.isfinite(info["average_speed"])
            assert np.isfinite(info["episode_return"])

            assert info["physics_ticks"] >= 1
            assert info["episode_steps"] >= 1

            if terminated or truncated:
                break


def test_custom_sensor_configuration_changes_observation_shape():
    """Verify that observation dimensions follow the configured ray count."""
    sensor_config = RaySensorConfig(
        ray_angles=(
            -np.pi / 2.0,
            -np.pi / 4.0,
            0.0,
            np.pi / 4.0,
            np.pi / 2.0,
        ),
        max_range=25.0,
    )

    env = make_env(sensor_config=sensor_config)

    observation, _ = env.reset()

    expected_size = 6 + len(sensor_config.ray_angles)

    assert observation.shape == (expected_size,)
    assert env.observation_space.shape == (expected_size,)
    assert env.observation_space.contains(observation)


def test_custom_sensor_configuration_supports_step():
    """Verify that custom sensor configurations work during simulation."""
    sensor_config = RaySensorConfig(
        ray_angles=(
            -np.pi / 2.0,
            -np.pi / 4.0,
            0.0,
            np.pi / 4.0,
            np.pi / 2.0,
        ),
        max_range=25.0,
    )

    env = make_env(sensor_config=sensor_config)

    env.reset()

    observation, reward, terminated, truncated, info = env.step(
        np.array([0.0, 0.5, 0.0], dtype=np.float32)
    )

    assert observation.shape == (11,)
    assert env.observation_space.contains(observation)
    assert np.isfinite(reward)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)


def test_reset_with_same_seed_produces_identical_initial_observation():
    """Verify reproducible initial observations."""
    env = make_env()

    first_observation, _ = env.reset(seed=2027)
    second_observation, _ = env.reset(seed=2027)

    np.testing.assert_array_equal(
        first_observation,
        second_observation,
    )


def test_same_seed_and_action_produce_identical_transition():
    """Verify deterministic transitions for the current fixed-track setup."""
    env = make_env()

    action = np.array(
        [0.25, 0.6, 0.0],
        dtype=np.float32,
    )

    env.reset(seed=2027)
    first_result = env.step(action)

    env.reset(seed=2027)
    second_result = env.step(action)

    first_observation, first_reward, first_terminated, first_truncated, _ = first_result
    second_observation, second_reward, second_terminated, second_truncated, _ = second_result

    np.testing.assert_array_equal(
        first_observation,
        second_observation,
    )

    assert first_reward == pytest.approx(second_reward)
    assert first_terminated == second_terminated
    assert first_truncated == second_truncated


def test_observation_space_contains_initial_and_stepped_observations():
    """Check observation bounds before and after multiple transitions."""
    env = make_env()
    observation, _ = env.reset()

    assert env.observation_space.contains(observation)

    action = np.array(
        [0.0, 0.5, 0.0],
        dtype=np.float32,
    )

    for _ in range(20):
        observation, _, terminated, truncated, _ = env.step(action)

        assert env.observation_space.contains(observation)

        if terminated or truncated:
            break


def test_reward_components_sum_to_episode_return():
    """Verify that cumulative reward diagnostics match the episode return."""
    env = make_env()
    env.reset()

    action = np.array(
        [0.0, 0.5, 0.0],
        dtype=np.float32,
    )

    for _ in range(10):
        _, _, terminated, truncated, info = env.step(action)

        expected_return = (
            info["reward_progress_total"]
            + info["reward_shaping_total"]
            + info["reward_terminal_total"]
        )

        assert info["episode_return"] == pytest.approx(expected_return)

        if terminated or truncated:
            break


def test_observation_values_remain_finite_during_random_rollout():
    """Explicitly guard against NaN and infinity entering observations."""
    env = make_env()
    rng = np.random.default_rng(seed=9876)

    observation, _ = env.reset()

    for _ in range(100):
        assert np.all(np.isfinite(observation))

        action = rng.uniform(
            low=env.action_space.low,
            high=env.action_space.high,
        ).astype(np.float32)

        observation, _, terminated, truncated, _ = env.step(action)

        if terminated or truncated:
            break

    assert np.all(np.isfinite(observation))
