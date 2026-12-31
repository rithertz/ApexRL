"""Lifecycle and action-handling tests for ApexRL RacingEnv."""

from dataclasses import replace

import numpy as np
import pytest

from apexrl.environment.config import RacingEnvConfig
from apexrl.environment.racing_env import RacingEnv
from apexrl.models.simulation import TerminationReason
from apexrl.track import create_oval_track


def make_env(
    *,
    action_repeat: int = 4,
    episode_time_limit: float = 60.0,
) -> RacingEnv:
    """Create a RacingEnv with a standard oval track."""
    return RacingEnv(
        track=create_oval_track(),
        env_config=RacingEnvConfig(
            action_repeat=action_repeat,
            episode_time_limit=episode_time_limit,
        ),
    )


def test_environment_initializes_action_and_observation_spaces():
    env = make_env()

    assert env.action_space.shape == (3,)
    assert env.action_space.dtype == np.float32

    assert env.observation_space.shape == (6 + len(env.sensor_config.ray_angles),)
    assert env.observation_space.dtype == np.float32


def test_reset_returns_valid_observation_and_info():
    env = make_env()

    observation, info = env.reset()

    assert isinstance(observation, np.ndarray)
    assert observation.dtype == np.float32
    assert env.observation_space.contains(observation)

    assert isinstance(info, dict)
    assert info["elapsed_time"] == 0.0
    assert info["episode_steps"] == 0
    assert info["physics_ticks"] == 0
    assert info["episode_return"] == 0.0
    assert info["lap_time"] is None
    assert info["off_track_events"] == 0
    assert info["progress_delta"] == 0.0
    assert info["physics_steps"] == 0
    assert info["terminated"] is False
    assert info["truncated"] is False
    assert info["termination_reason"] is None


def test_step_info_exposes_transition_and_episode_telemetry():
    env = make_env(action_repeat=4)
    env.reset()

    _, _, terminated, truncated, info = env.step(
        np.array([0.0, 0.5, 0.0], dtype=np.float32)
    )

    assert info["physics_steps"] == 4
    assert info["progress_delta"] == pytest.approx(
        info["net_progress"]
    )
    assert info["terminated"] is terminated
    assert info["truncated"] is truncated
    assert info["termination_reason"] is None
    assert info["lap_time"] is None
    assert info["off_track_events"] == 0


def test_reset_is_deterministic_for_same_seed():
    env = make_env()

    first_observation, _ = env.reset(seed=123)

    env.step(np.array([0.0, 0.5, 0.0], dtype=np.float32))

    second_observation, _ = env.reset(seed=123)

    np.testing.assert_array_equal(
        first_observation,
        second_observation,
    )


def test_step_requires_reset_first():
    env = make_env()

    action = np.array([0.0, 0.5, 0.0], dtype=np.float32)

    with pytest.raises(RuntimeError, match="reset"):
        env.step(action)


def test_step_returns_valid_gymnasium_values():
    env = make_env()
    env.reset()

    result = env.step(np.array([0.0, 0.5, 0.0], dtype=np.float32))

    assert len(result) == 5

    observation, reward, terminated, truncated, info = result

    assert isinstance(observation, np.ndarray)
    assert env.observation_space.contains(observation)

    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert isinstance(info, dict)


def test_action_repeat_executes_configured_physics_ticks():
    action_repeat = 4
    env = make_env(action_repeat=action_repeat)

    env.reset()

    _, _, terminated, truncated, info = env.step(np.array([0.0, 0.5, 0.0], dtype=np.float32))

    assert not terminated
    assert not truncated

    assert info["physics_ticks"] == action_repeat
    assert info["episode_steps"] == 1

    assert info["elapsed_time"] == pytest.approx(action_repeat * env.simulator.dt)


def test_action_repeat_of_one_executes_one_physics_tick():
    env = make_env(action_repeat=1)

    env.reset()

    _, _, _, _, info = env.step(np.array([0.0, 0.5, 0.0], dtype=np.float32))

    assert info["physics_ticks"] == 1
    assert info["episode_steps"] == 1


@pytest.mark.parametrize(
    "action",
    [
        np.array([0.0, 0.5], dtype=np.float32),
        np.array([0.0, 0.5, 0.0, 0.0], dtype=np.float32),
        np.array([[0.0, 0.5, 0.0]], dtype=np.float32),
    ],
)
def test_invalid_action_shape_raises_value_error(action):
    env = make_env()
    env.reset()

    with pytest.raises(ValueError, match="shape"):
        env.step(action)


@pytest.mark.parametrize(
    "action",
    [
        np.array([np.nan, 0.5, 0.0], dtype=np.float32),
        np.array([0.0, np.inf, 0.0], dtype=np.float32),
        np.array([0.0, 0.5, -np.inf], dtype=np.float32),
    ],
)
def test_non_finite_action_raises_value_error(action):
    env = make_env()
    env.reset()

    with pytest.raises(ValueError, match="finite"):
        env.step(action)


def test_non_numeric_action_raises_value_error():
    env = make_env()
    env.reset()

    with pytest.raises(ValueError):
        env.step(["invalid", 0.5, 0.0])


def test_out_of_range_action_is_clipped():
    env = make_env()
    env.reset()

    action = np.array([2.0, 1.5, -1.0], dtype=np.float32)

    _, _, terminated, truncated, info = env.step(action)

    assert not terminated
    assert not truncated
    assert info["action_clipped"] is True


def test_in_range_action_is_not_reported_as_clipped():
    env = make_env()
    env.reset()

    action = np.array([0.5, 0.75, 0.0], dtype=np.float32)

    _, _, _, _, info = env.step(action)

    assert info["action_clipped"] is False


def test_episode_time_limit_causes_truncation():
    env = make_env(
        action_repeat=4,
        episode_time_limit=0.01,
    )

    env.reset()

    _, _, terminated, truncated, info = env.step(np.array([0.0, 0.5, 0.0], dtype=np.float32))

    assert terminated is False
    assert truncated is True
    assert info["elapsed_time"] >= 0.01


def test_episode_cannot_be_stepped_after_truncation():
    env = make_env(
        action_repeat=4,
        episode_time_limit=0.01,
    )

    env.reset()

    action = np.array([0.0, 0.5, 0.0], dtype=np.float32)

    _, _, _, truncated, _ = env.step(action)

    assert truncated is True

    with pytest.raises(RuntimeError, match="reset"):
        env.step(action)


def test_reset_after_truncation_starts_new_episode():
    env = make_env(
        action_repeat=4,
        episode_time_limit=0.01,
    )

    env.reset()

    action = np.array([0.0, 0.5, 0.0], dtype=np.float32)

    env.step(action)

    observation, info = env.reset()

    assert env.observation_space.contains(observation)
    assert info["elapsed_time"] == 0.0
    assert info["episode_steps"] == 0
    assert info["physics_ticks"] == 0
    assert info["episode_return"] == 0.0

    _, _, terminated, truncated, next_info = env.step(action)

    assert not terminated
    assert truncated

    # The time limit is reached after the first physics tick.
    assert next_info["episode_steps"] == 1
    assert next_info["physics_ticks"] == 1
    assert next_info["elapsed_time"] == pytest.approx(env.simulator.dt)


def test_empty_reset_options_are_supported():
    env = make_env()

    observation, info = env.reset(options={})

    assert env.observation_space.contains(observation)
    assert info["elapsed_time"] == 0.0


def test_non_empty_reset_options_raise_value_error():
    env = make_env()

    with pytest.raises(ValueError, match="options"):
        env.reset(options={"some_option": True})


def test_action_repeat_stops_when_time_limit_is_reached():
    env = make_env(
        action_repeat=4,
        episode_time_limit=0.01,
    )
    env.reset()

    _, _, terminated, truncated, info = env.step(np.array([0.0, 0.5, 0.0], dtype=np.float32))

    assert not terminated
    assert truncated
    assert info["physics_ticks"] == 1
    assert info["episode_steps"] == 1
    assert info["elapsed_time"] == pytest.approx(env.simulator.dt)


def test_action_repeat_stops_immediately_on_off_track(monkeypatch):
    env = make_env(action_repeat=4)
    env.reset()

    simulator_class = type(env.simulator)
    original_step = simulator_class.step
    calls = 0

    def force_off_track(simulator, control):
        nonlocal calls
        calls += 1
        snapshot = original_step(simulator, control)

        if calls == 1:
            return replace(
                snapshot,
                on_track=False,
                terminated=True,
                termination_reason=TerminationReason.OFF_TRACK,
            )

        return snapshot

    monkeypatch.setattr(simulator_class, "step", force_off_track)

    _, _, terminated, truncated, info = env.step(np.array([0.0, 0.5, 0.0], dtype=np.float32))

    assert terminated
    assert not truncated
    assert info["off_track"]
    assert calls == 1
    assert info["physics_ticks"] == 1


def test_action_repeat_stops_immediately_on_lap_completion(monkeypatch):
    env = make_env(action_repeat=4)
    env.reset()

    simulator_class = type(env.simulator)
    original_step = simulator_class.step
    calls = 0

    def force_lap_completion(simulator, control):
        nonlocal calls
        calls += 1
        snapshot = original_step(simulator, control)

        if calls == 1:
            completed_progress = replace(
                snapshot.progress_state,
                total_progress=env._initial_progress + env.track.length,
            )
            return replace(
                snapshot,
                progress_state=completed_progress,
            )

        return snapshot

    monkeypatch.setattr(simulator_class, "step", force_lap_completion)

    _, _, terminated, truncated, info = env.step(np.array([0.0, 0.5, 0.0], dtype=np.float32))

    assert terminated
    assert not truncated
    assert info["lap_completed"]
    assert calls == 1
    assert info["physics_ticks"] == 1
    assert info["reward_terminal"] == pytest.approx(env.env_config.lap_completion_bonus)


def test_episode_accounting_matches_physics_execution():
    env = make_env(action_repeat=4)
    env.reset()

    previous_state = env.simulator.snapshot.vehicle_state

    _, reward, terminated, truncated, info = env.step(np.array([0.0, 0.5, 0.0], dtype=np.float32))

    current_state = env.simulator.snapshot.vehicle_state

    expected_distance = np.hypot(
        current_state.x - previous_state.x,
        current_state.y - previous_state.y,
    )

    assert not terminated
    assert not truncated

    assert info["physics_ticks"] == 4
    assert info["episode_steps"] == 1
    assert info["elapsed_time"] == pytest.approx(4 * env.simulator.dt)

    assert info["total_path_distance"] == pytest.approx(expected_distance)
    assert info["average_speed"] == pytest.approx(expected_distance / info["elapsed_time"])

    assert info["episode_return"] == pytest.approx(reward)

    assert info["episode_return"] == pytest.approx(
        info["reward_progress_total"] + info["reward_shaping_total"] + info["reward_terminal_total"]
    )
