"""Tests for Gymnasium racing environment configuration."""

from dataclasses import FrozenInstanceError

import pytest

from apexrl.environment.config import RacingEnvConfig


def test_default_configuration():
    config = RacingEnvConfig()

    assert config.action_repeat == 4
    assert config.episode_time_limit == 60.0
    assert config.progress_reward_weight == 2.0
    assert config.shaping_reward_weight == 0.2
    assert config.lap_completion_bonus == 5.0
    assert config.off_track_penalty == -5.0
    assert config.gamma_decision == 0.99


def test_custom_configuration():
    config = RacingEnvConfig(
        action_repeat=2,
        episode_time_limit=30.0,
        progress_reward_weight=1.5,
        shaping_reward_weight=0.1,
        lap_completion_bonus=10.0,
        off_track_penalty=-3.0,
        gamma_decision=0.95,
    )

    assert config.action_repeat == 2
    assert config.episode_time_limit == 30.0
    assert config.progress_reward_weight == 1.5
    assert config.shaping_reward_weight == 0.1
    assert config.lap_completion_bonus == 10.0
    assert config.off_track_penalty == -3.0
    assert config.gamma_decision == 0.95


@pytest.mark.parametrize(
    "action_repeat",
    [0, -1, 1.5, True, "4"],
)
def test_rejects_invalid_action_repeat(action_repeat):
    with pytest.raises(ValueError, match="action_repeat"):
        RacingEnvConfig(action_repeat=action_repeat)


@pytest.mark.parametrize(
    "time_limit",
    [0.0, -1.0, float("inf"), float("nan"), True, "60"],
)
def test_rejects_invalid_episode_time_limit(time_limit):
    with pytest.raises(ValueError, match="episode_time_limit"):
        RacingEnvConfig(episode_time_limit=time_limit)


@pytest.mark.parametrize(
    "weight",
    [-0.1, float("inf"), float("nan"), True, "2.0"],
)
@pytest.mark.parametrize(
    "field",
    ["progress_reward_weight", "shaping_reward_weight"],
)
def test_rejects_invalid_reward_weights(field, weight):
    with pytest.raises(ValueError, match=field):
        RacingEnvConfig(**{field: weight})


@pytest.mark.parametrize(
    "bonus",
    [-1.0, float("inf"), float("nan"), True],
)
def test_rejects_invalid_lap_completion_bonus(bonus):
    with pytest.raises(ValueError, match="lap_completion_bonus"):
        RacingEnvConfig(lap_completion_bonus=bonus)


@pytest.mark.parametrize(
    "penalty",
    [0.1, float("inf"), float("nan"), True, "−5"],
)
def test_rejects_invalid_off_track_penalty(penalty):
    with pytest.raises(ValueError, match="off_track_penalty"):
        RacingEnvConfig(off_track_penalty=penalty)


@pytest.mark.parametrize(
    "gamma",
    [-0.01, 1.01, float("inf"), float("nan"), True, "0.99"],
)
def test_rejects_invalid_discount_factor(gamma):
    with pytest.raises(ValueError, match="gamma_decision"):
        RacingEnvConfig(gamma_decision=gamma)


@pytest.mark.parametrize("gamma", [0.0, 0.5, 0.99, 1.0])
def test_accepts_valid_discount_factor(gamma):
    config = RacingEnvConfig(gamma_decision=gamma)

    assert config.gamma_decision == gamma


def test_configuration_is_immutable():
    config = RacingEnvConfig()

    with pytest.raises(FrozenInstanceError):
        config.action_repeat = 8
