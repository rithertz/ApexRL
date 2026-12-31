"""Tests for the classical evaluation command-line interface."""

import pytest

from apexrl.evaluation.classical_cli import (
    build_parser,
    main,
    print_report,
)
from apexrl.evaluation.metrics import EpisodeMetrics, EvaluationSummary


def make_episode(
    *,
    episode_index: int = 0,
    seed: int = 1000,
    lap_completed: bool = True,
    off_track: bool = False,
) -> EpisodeMetrics:
    """Build a representative episode result for report tests."""
    return EpisodeMetrics(
        episode_index=episode_index,
        seed=seed,
        episode_return=12.5,
        elapsed_time=20.0,
        physics_ticks=1200,
        decisions=300,
        net_progress=224.0,
        total_path_distance=225.0,
        average_speed=11.25,
        lap_completed=lap_completed,
        off_track=off_track,
        terminated=lap_completed or off_track,
        truncated=False,
        termination_reason=(
            "lap_completed" if lap_completed else "off_track" if off_track else None
        ),
    )


def test_parser_uses_default_arguments():
    args = build_parser().parse_args([])

    assert args.episodes == 5
    assert args.seed == 1000


def test_parser_accepts_custom_arguments():
    args = build_parser().parse_args(["--episodes", "10", "--seed", "42"])

    assert args.episodes == 10
    assert args.seed == 42


@pytest.mark.parametrize("value", ["0", "-1", "abc", "1.5"])
def test_parser_rejects_invalid_episode_count(value):
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--episodes", value])


@pytest.mark.parametrize("value", ["-1", "abc", "1.5"])
def test_parser_rejects_invalid_seed(value):
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--seed", value])


def test_print_report_includes_episode_and_aggregate_metrics(capsys):
    summary = EvaluationSummary(
        episodes=(
            make_episode(episode_index=0, seed=1000),
            make_episode(episode_index=1, seed=1001),
        )
    )

    print_report(summary)
    output = capsys.readouterr().out

    assert "Episode 01" in output
    assert "Episode 02" in output
    assert "Success rate:" in output
    assert "Off-track rate:" in output
    assert "Mean return:" in output
    assert "Mean lap time:" in output
    assert "100.0%" in output


def test_print_report_handles_no_successful_laps(capsys):
    summary = EvaluationSummary(
        episodes=(
            make_episode(
                episode_index=0,
                seed=1000,
                lap_completed=False,
                off_track=True,
            ),
        )
    )

    print_report(summary)
    output = capsys.readouterr().out

    assert "OFF TRACK" in output
    assert "Mean lap time:        N/A (no successful laps)" in output


def test_main_passes_arguments_to_evaluator(monkeypatch, capsys):
    captured = {}

    def fake_make_policy(env, agent):
        captured["env"] = env
        captured["agent"] = agent
        return lambda observation: observation

    def fake_evaluate_policy(*, env, policy, episodes, base_seed):
        captured["policy"] = policy
        captured["episodes"] = episodes
        captured["base_seed"] = base_seed
        return EvaluationSummary(episodes=(make_episode(episode_index=0, seed=base_seed),))

    monkeypatch.setattr(
        "apexrl.evaluation.classical_cli.make_classical_policy",
        fake_make_policy,
    )
    monkeypatch.setattr(
        "apexrl.evaluation.classical_cli.evaluate_policy",
        fake_evaluate_policy,
    )

    result = main(["--episodes", "3", "--seed", "25"])

    assert result == 0
    assert captured["episodes"] == 3
    assert captured["base_seed"] == 25
    assert captured["env"] is not None
    assert captured["agent"] is not None
    assert captured["policy"] is not None

    output = capsys.readouterr().out
    assert "ApexRL - Classical Agent Evaluation" in output
    assert "Success rate:" in output
