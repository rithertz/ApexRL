"""Tests for ApexRL evaluation metrics."""

import pytest

from apexrl.evaluation.metrics import EpisodeMetrics, EvaluationSummary


def make_episode(
    *,
    episode_index=0,
    episode_return=10.0,
    elapsed_time=20.0,
    average_speed=11.0,
    net_progress=220.0,
    lap_completed=True,
    off_track=False,
    terminated=True,
    truncated=False,
):
    return EpisodeMetrics(
        episode_index=episode_index,
        seed=1000 + episode_index,
        episode_return=episode_return,
        elapsed_time=elapsed_time,
        physics_ticks=1200,
        decisions=300,
        net_progress=net_progress,
        total_path_distance=220.0,
        average_speed=average_speed,
        lap_completed=lap_completed,
        off_track=off_track,
        terminated=terminated,
        truncated=truncated,
    )


def test_episode_metrics_accept_valid_data():
    metrics = make_episode()

    assert metrics.episode_index == 0
    assert metrics.lap_completed
    assert metrics.elapsed_time == 20.0


@pytest.mark.parametrize(
    "field,value",
    [
        ("episode_return", float("nan")),
        ("elapsed_time", float("inf")),
        ("average_speed", float("-inf")),
        ("total_path_distance", -1.0),
        ("physics_ticks", -1),
        ("decisions", -1),
    ],
)
def test_episode_metrics_reject_invalid_values(field, value):
    values = {
        "episode_index": 0,
        "seed": 1000,
        "episode_return": 10.0,
        "elapsed_time": 20.0,
        "physics_ticks": 1200,
        "decisions": 300,
        "net_progress": 220.0,
        "total_path_distance": 220.0,
        "average_speed": 11.0,
        "lap_completed": True,
        "off_track": False,
        "terminated": True,
        "truncated": False,
    }
    values[field] = value

    with pytest.raises(ValueError):
        EpisodeMetrics(**values)


def test_episode_cannot_be_terminated_and_truncated():
    with pytest.raises(ValueError, match="both"):
        make_episode(terminated=True, truncated=True)


def test_completed_lap_must_be_terminated():
    with pytest.raises(ValueError, match="terminated"):
        make_episode(terminated=False, lap_completed=True)


def test_off_track_episode_must_be_terminated():
    with pytest.raises(ValueError, match="terminated"):
        make_episode(
            lap_completed=False,
            off_track=True,
            terminated=False,
        )


def test_evaluation_summary_calculates_statistics():
    summary = EvaluationSummary(
        episodes=(
            make_episode(
                episode_index=0,
                episode_return=10.0,
                elapsed_time=20.0,
                average_speed=11.0,
                lap_completed=True,
            ),
            make_episode(
                episode_index=1,
                episode_return=6.0,
                elapsed_time=15.0,
                average_speed=8.0,
                lap_completed=False,
                off_track=True,
                terminated=True,
            ),
            make_episode(
                episode_index=2,
                episode_return=8.0,
                elapsed_time=30.0,
                average_speed=9.0,
                lap_completed=False,
                off_track=False,
                terminated=False,
                truncated=True,
            ),
        )
    )

    assert summary.episode_count == 3
    assert summary.success_rate == pytest.approx(1 / 3)
    assert summary.off_track_rate == pytest.approx(1 / 3)

    assert summary.mean_return == pytest.approx(8.0)
    assert summary.std_return == pytest.approx((8.0 / 3.0) ** 0.5)

    assert summary.mean_elapsed_time == pytest.approx(65.0 / 3.0)
    assert summary.mean_average_speed == pytest.approx(28.0 / 3.0)
    assert summary.mean_net_progress == pytest.approx(220.0)
    assert summary.mean_lap_time == pytest.approx(20.0)


def test_mean_lap_time_is_none_without_successful_laps():
    summary = EvaluationSummary(
        episodes=(
            make_episode(
                lap_completed=False,
                off_track=True,
                terminated=True,
            ),
        )
    )

    assert summary.success_rate == 0.0
    assert summary.mean_lap_time is None


def test_summary_rejects_empty_episode_collection():
    with pytest.raises(ValueError, match="non-empty"):
        EvaluationSummary(episodes=())


def test_summary_rejects_non_episode_items():
    with pytest.raises(TypeError, match="EpisodeMetrics"):
        EvaluationSummary(episodes=(object(),))
