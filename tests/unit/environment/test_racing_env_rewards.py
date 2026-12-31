"""Tests for ApexRL reward calculations."""

import math

import pytest

from apexrl.environment.config import RacingEnvConfig
from apexrl.environment.rewards import (
    calculate_alignment_potential,
    calculate_potential_shaping,
    calculate_progress_reward,
    calculate_terminal_reward,
)


@pytest.mark.parametrize(
    ("progress_delta", "expected"),
    [
        (10.0, 0.5),
        (-10.0, -0.5),
        (0.0, 0.0),
        (1000.0, 1.0),
        (-1000.0, -1.0),
    ],
)
def test_progress_reward(progress_delta, expected):
    result = calculate_progress_reward(
        progress_delta=progress_delta,
        duration=1.0,
        max_speed=20.0,
    )

    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    ("duration", "max_speed"),
    [
        (0.0, 20.0),
        (-1.0, 20.0),
        (1.0, 0.0),
        (1.0, -20.0),
    ],
)
def test_progress_reward_rejects_non_positive_scaling(
    duration,
    max_speed,
):
    with pytest.raises(ValueError):
        calculate_progress_reward(1.0, duration, max_speed)


@pytest.mark.parametrize(
    ("progress_delta", "duration", "max_speed"),
    [
        (math.nan, 1.0, 20.0),
        (1.0, math.inf, 20.0),
        (1.0, 1.0, math.nan),
    ],
)
def test_progress_reward_rejects_non_finite_inputs(
    progress_delta,
    duration,
    max_speed,
):
    with pytest.raises(ValueError):
        calculate_progress_reward(progress_delta, duration, max_speed)


@pytest.mark.parametrize(
    ("lateral_offset", "vehicle_heading", "expected"),
    [
        (0.0, 0.0, 0.0),
        (2.5, 0.0, -0.125),
        (-2.5, 0.0, -0.125),
        (0.0, math.pi / 2.0, -0.5),
        (0.0, math.pi, -1.0),
        (100.0, 0.0, -0.5),
    ],
)
def test_alignment_potential(
    lateral_offset,
    vehicle_heading,
    expected,
):
    result = calculate_alignment_potential(
        lateral_offset=lateral_offset,
        vehicle_heading=vehicle_heading,
        track_heading=0.0,
        track_width=20.0,
    )

    assert result == pytest.approx(expected)


def test_alignment_potential_wraps_heading_difference():
    result = calculate_alignment_potential(
        lateral_offset=0.0,
        vehicle_heading=2.0 * math.pi + 0.25,
        track_heading=0.25,
        track_width=10.0,
    )

    assert result == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("track_width",),
    [
        (0.0,),
        (-10.0,),
        (math.inf,),
        (math.nan,),
    ],
)
def test_alignment_potential_rejects_invalid_track_width(track_width):
    with pytest.raises(ValueError):
        calculate_alignment_potential(
            lateral_offset=0.0,
            vehicle_heading=0.0,
            track_heading=0.0,
            track_width=track_width,
        )


def test_potential_shaping_rewards_improved_alignment():
    result = calculate_potential_shaping(
        previous_potential=-0.5,
        next_potential=-0.2,
        gamma_decision=0.99,
    )

    assert result == pytest.approx(0.302)


def test_potential_shaping_penalizes_worsened_alignment():
    result = calculate_potential_shaping(
        previous_potential=-0.2,
        next_potential=-0.5,
        gamma_decision=0.99,
    )

    assert result == pytest.approx(-0.295)


def test_terminal_shaping_uses_zero_next_potential():
    result = calculate_potential_shaping(
        previous_potential=-0.4,
        next_potential=-0.1,
        gamma_decision=0.99,
        terminal=True,
    )

    assert result == pytest.approx(0.4)


def test_truncated_transition_keeps_actual_next_potential():
    result = calculate_potential_shaping(
        previous_potential=-0.4,
        next_potential=-0.1,
        gamma_decision=0.99,
        terminal=False,
    )

    assert result == pytest.approx(0.301)


@pytest.mark.parametrize("gamma", [-0.01, 1.01, math.nan])
def test_potential_shaping_rejects_invalid_gamma(gamma):
    with pytest.raises(ValueError):
        calculate_potential_shaping(-0.2, -0.1, gamma)


def test_terminal_reward_for_success():
    config = RacingEnvConfig()

    assert calculate_terminal_reward(
        lap_completed=True,
        off_track=False,
        config=config,
    ) == pytest.approx(config.lap_completion_bonus)


def test_terminal_reward_for_off_track():
    config = RacingEnvConfig()

    assert calculate_terminal_reward(
        lap_completed=False,
        off_track=True,
        config=config,
    ) == pytest.approx(config.off_track_penalty)


def test_terminal_reward_for_non_terminal_transition():
    config = RacingEnvConfig()

    assert (
        calculate_terminal_reward(
            lap_completed=False,
            off_track=False,
            config=config,
        )
        == 0.0
    )


def test_terminal_reward_rejects_conflicting_outcomes():
    config = RacingEnvConfig()

    with pytest.raises(ValueError):
        calculate_terminal_reward(
            lap_completed=True,
            off_track=True,
            config=config,
        )
