"""Tests for deterministic fixed-step scheduling."""

import pytest

from apexrl.application.config import TimingConfig
from apexrl.application.timing import FixedStepScheduler


def make_scheduler(
    *,
    physics_dt: float = 0.1,
    max_frame_delta: float = 1.0,
    max_catch_up_steps: int = 8,
) -> FixedStepScheduler:
    """Create a scheduler with convenient test defaults."""
    return FixedStepScheduler(
        physics_dt=physics_dt,
        config=TimingConfig(
            max_frame_delta=max_frame_delta,
            max_catch_up_steps=max_catch_up_steps,
        ),
    )


def test_scheduler_starts_with_empty_accumulator() -> None:
    scheduler = make_scheduler()

    assert scheduler.physics_dt == 0.1
    assert scheduler.accumulator == 0.0


def test_normal_frame_progression() -> None:
    scheduler = make_scheduler()

    first = scheduler.advance(0.04)

    assert first.physics_steps == 0
    assert first.scheduled_simulation_time == 0.0
    assert first.remaining_accumulator == pytest.approx(0.04)
    assert first.interpolation_alpha == pytest.approx(0.4)

    second = scheduler.advance(0.06)

    assert second.physics_steps == 1
    assert second.scheduled_simulation_time == pytest.approx(0.1)
    assert second.remaining_accumulator == pytest.approx(0.0)
    assert second.interpolation_alpha == pytest.approx(0.0)


def test_multiple_physics_updates_can_be_scheduled_in_one_frame() -> None:
    scheduler = make_scheduler()

    result = scheduler.advance(0.35)

    assert result.physics_steps == 3
    assert result.scheduled_simulation_time == pytest.approx(0.3)
    assert result.dropped_physics_steps == 0
    assert result.remaining_accumulator == pytest.approx(0.05)
    assert result.interpolation_alpha == pytest.approx(0.5)


def test_long_frame_delta_is_clamped_and_reported() -> None:
    scheduler = make_scheduler(
        physics_dt=0.1,
        max_frame_delta=0.25,
        max_catch_up_steps=8,
    )

    result = scheduler.advance(2.0)

    assert result.wall_delta == 2.0
    assert result.accepted_wall_time == pytest.approx(0.25)
    assert result.discarded_wall_time == pytest.approx(1.75)

    assert result.physics_steps == 2
    assert result.scheduled_simulation_time == pytest.approx(0.2)
    assert result.dropped_physics_steps == 0
    assert result.remaining_accumulator == pytest.approx(0.05)


def test_catch_up_limit_drops_excess_steps_explicitly() -> None:
    scheduler = make_scheduler(
        physics_dt=0.1,
        max_frame_delta=1.0,
        max_catch_up_steps=3,
    )

    result = scheduler.advance(1.0)

    assert result.accepted_wall_time == pytest.approx(1.0)

    assert result.physics_steps == 3
    assert result.scheduled_simulation_time == pytest.approx(0.3)

    assert result.dropped_physics_steps == 7
    assert result.dropped_simulation_time == pytest.approx(0.7)

    assert result.remaining_accumulator == pytest.approx(0.0)
    assert result.interpolation_alpha == pytest.approx(0.0)


def test_fractional_remainder_is_preserved_after_catch_up_limit() -> None:
    scheduler = make_scheduler(
        physics_dt=0.1,
        max_frame_delta=1.05,
        max_catch_up_steps=3,
    )

    result = scheduler.advance(1.05)

    assert result.physics_steps == 3
    assert result.dropped_physics_steps == 7
    assert result.remaining_accumulator == pytest.approx(0.05)
    assert result.interpolation_alpha == pytest.approx(0.5)


def test_paused_frame_clears_accumulator_and_schedules_no_steps() -> None:
    scheduler = make_scheduler()

    scheduler.advance(0.05)
    assert scheduler.accumulator == pytest.approx(0.05)

    result = scheduler.advance(2.0, paused=True)

    assert result.paused is True
    assert result.physics_steps == 0
    assert result.scheduled_simulation_time == 0.0
    assert result.accepted_wall_time == 0.0
    assert result.discarded_wall_time == 2.0
    assert result.remaining_accumulator == 0.0
    assert scheduler.accumulator == 0.0


def test_resume_does_not_reuse_time_accumulated_before_pause() -> None:
    scheduler = make_scheduler()

    scheduler.advance(0.05)
    scheduler.advance(1.0, paused=True)

    first_resumed_frame = scheduler.advance(0.05)

    assert first_resumed_frame.physics_steps == 0
    assert first_resumed_frame.remaining_accumulator == pytest.approx(0.05)

    second_resumed_frame = scheduler.advance(0.05)

    assert second_resumed_frame.physics_steps == 1
    assert second_resumed_frame.remaining_accumulator == pytest.approx(0.0)


def test_reset_accumulator_discards_fractional_time() -> None:
    scheduler = make_scheduler()

    scheduler.advance(0.06)
    assert scheduler.accumulator == pytest.approx(0.06)

    scheduler.reset_accumulator()

    assert scheduler.accumulator == 0.0

    result = scheduler.advance(0.05)

    assert result.physics_steps == 0
    assert result.remaining_accumulator == pytest.approx(0.05)


@pytest.mark.parametrize(
    "physics_dt",
    [0.0, -0.1, float("inf"), float("-inf"), float("nan"), True],
)
def test_scheduler_rejects_invalid_physics_timestep(
    physics_dt: object,
) -> None:
    with pytest.raises(ValueError):
        FixedStepScheduler(physics_dt)  # type: ignore[arg-type]


def test_scheduler_rejects_invalid_config_type() -> None:
    with pytest.raises(TypeError):
        FixedStepScheduler(
            physics_dt=0.1,
            config="invalid",  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "frame_delta",
    [
        -0.1,
        float("inf"),
        float("-inf"),
        float("nan"),
        True,
        "0.1",
        None,
    ],
)
def test_scheduler_rejects_invalid_frame_delta(
    frame_delta: object,
) -> None:
    scheduler = make_scheduler()

    with pytest.raises(ValueError):
        scheduler.advance(frame_delta)  # type: ignore[arg-type]


def test_scheduler_rejects_non_boolean_paused_argument() -> None:
    scheduler = make_scheduler()

    with pytest.raises(TypeError):
        scheduler.advance(0.1, paused=1)  # type: ignore[arg-type]


def test_zero_frame_delta_is_valid() -> None:
    scheduler = make_scheduler()

    result = scheduler.advance(0.0)

    assert result.physics_steps == 0
    assert result.accepted_wall_time == 0.0
    assert result.discarded_wall_time == 0.0
    assert result.remaining_accumulator == 0.0
