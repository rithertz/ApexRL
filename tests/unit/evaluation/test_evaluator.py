"""Tests for policy evaluation utilities."""

import numpy as np
import pytest

from apexrl.agents import ClassicalRacingAgent
from apexrl.environment.config import RacingEnvConfig
from apexrl.environment.racing_env import RacingEnv
from apexrl.evaluation import evaluate_policy, make_classical_policy
from apexrl.track import create_oval_track


def make_env():
    return RacingEnv(
        track=create_oval_track(),
        env_config=RacingEnvConfig(
            action_repeat=1,
            episode_time_limit=0.05,
        ),
    )


def stationary_policy(observation):
    del observation
    return np.array([0.0, 0.0, 0.0], dtype=np.float32)


def test_evaluate_policy_runs_requested_number_of_episodes():
    env = make_env()

    summary = evaluate_policy(
        env,
        stationary_policy,
        episodes=3,
        base_seed=42,
    )

    assert summary.episode_count == 3
    assert [item.seed for item in summary.episodes] == [42, 43, 44]

    for item in summary.episodes:
        assert item.truncated
        assert not item.terminated
        assert not item.lap_completed
        assert item.physics_ticks > 0
        assert item.decisions == item.physics_ticks


def test_evaluation_records_episode_metrics():
    env = make_env()

    summary = evaluate_policy(
        env,
        stationary_policy,
        episodes=1,
        base_seed=123,
    )

    metrics = summary.episodes[0]

    assert metrics.episode_index == 0
    assert metrics.seed == 123
    assert metrics.elapsed_time == pytest.approx(0.05)
    assert metrics.total_path_distance >= 0.0
    assert metrics.average_speed >= 0.0
    assert np.isfinite(metrics.episode_return)


def test_evaluation_can_run_without_seed():
    summary = evaluate_policy(
        make_env(),
        stationary_policy,
        episodes=1,
        base_seed=None,
    )

    assert summary.episodes[0].seed is None


def test_evaluation_rejects_invalid_episode_count():
    env = make_env()

    for episodes in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="episodes"):
            evaluate_policy(env, stationary_policy, episodes=episodes)


def test_evaluation_rejects_invalid_seed():
    env = make_env()

    with pytest.raises(ValueError, match="base_seed"):
        evaluate_policy(env, stationary_policy, base_seed=-1)


def test_evaluation_rejects_non_callable_policy():
    with pytest.raises(TypeError, match="callable"):
        evaluate_policy(make_env(), None)


def test_classical_policy_adapter_returns_valid_action():
    env = make_env()
    env.reset()

    agent = ClassicalRacingAgent(vehicle_config=env.vehicle_config)
    policy = make_classical_policy(env, agent)

    action = policy(np.zeros(env.observation_space.shape, dtype=np.float32))

    assert action.shape == (3,)
    assert action.dtype == np.float32
    assert env.action_space.contains(action)


def test_classical_policy_can_be_evaluated():
    env = make_env()
    agent = ClassicalRacingAgent(vehicle_config=env.vehicle_config)
    policy = make_classical_policy(env, agent)

    summary = evaluate_policy(
        env,
        policy,
        episodes=2,
        base_seed=100,
    )

    assert summary.episode_count == 2

    for metrics in summary.episodes:
        assert metrics.physics_ticks > 0
        assert metrics.decisions > 0
        assert np.isfinite(metrics.episode_return)
