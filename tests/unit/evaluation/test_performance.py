"""Tests for the ApexRL headless performance profiler."""

import json
import tracemalloc

import pytest

from apexrl.evaluation.performance import (
    BenchmarkResult,
    print_benchmark_report,
    profile_classical_environment,
)
from apexrl.evaluation.profile_cli import build_parser


def make_result(**overrides):
    values = {
        "seed": 1000,
        "warmup_episodes": 1,
        "measured_episodes": 2,
        "track": "ApexRL Oval",
        "track_length": 224.06,
        "track_width": 20.0,
        "physics_frequency": 60.0,
        "simulation_timestep": 1 / 60,
        "action_repeat": 4,
        "decision_frequency": 15.0,
        "policy": "ClassicalRacingAgent",
        "python_version": "3.12.10",
        "package_versions": {"numpy": "2.5.5"},
        "total_decisions": 100,
        "total_physics_ticks": 397,
        "total_simulated_time": 6.6167,
        "total_wall_time": 2.0,
        "reset_time": 0.01,
        "policy_time": 0.1,
        "environment_step_time": 1.8,
        "peak_traced_python_memory_bytes": None,
        "lap_completions": 1,
        "off_track_episodes": 0,
        "truncated_episodes": 1,
        "episodes": (),
    }
    values.update(overrides)
    return BenchmarkResult(**values)


def test_benchmark_rates_use_actual_totals():
    result = make_result()

    assert result.decisions_per_second == 50.0
    assert result.physics_ticks_per_second == 198.5
    assert result.simulated_seconds_per_wall_second == pytest.approx(3.30835)
    assert result.average_episode_wall_time == 1.0
    assert result.average_decision_wall_time == 0.02


def test_zero_denominators_return_zero():
    result = make_result(
        total_wall_time=0.0,
        total_decisions=0,
        total_simulated_time=0.0,
        measured_episodes=0,
    )

    assert result.decisions_per_second == 0.0
    assert result.physics_ticks_per_second == 0.0
    assert result.simulated_seconds_per_wall_second == 0.0
    assert result.average_episode_wall_time == 0.0
    assert result.average_decision_wall_time == 0.0


def test_rates_include_truncated_episodes_in_denominator():
    result = make_result(
        measured_episodes=2,
        lap_completions=1,
        off_track_episodes=0,
        truncated_episodes=1,
    )

    assert result.lap_completion_rate == 0.5
    assert result.off_track_rate == 0.0
    assert result.truncated_episodes == 1


def test_json_export_contains_configuration_and_measurements(tmp_path):
    result = make_result()
    path = tmp_path / "nested" / "benchmark.json"

    result.save_json(path)

    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["seed"] == 1000
    assert data["action_repeat"] == 4
    assert data["total_physics_ticks"] == 397
    assert data["decisions_per_second"] == 50.0
    assert data["peak_traced_python_memory_bytes"] is None
    assert "tracemalloc disabled" in data["memory_measurement"]


def test_json_export_preserves_memory_measurement(tmp_path):
    result = make_result(peak_traced_python_memory_bytes=2048)
    path = tmp_path / "memory.json"

    result.save_json(path)

    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["peak_traced_python_memory_bytes"] == 2048
    assert "not process RAM" in data["memory_measurement"]


def test_report_identifies_unmeasured_memory(capsys):
    print_benchmark_report(make_result())

    output = capsys.readouterr().out

    assert "Total decisions:" in output
    assert "Total physics ticks:" in output
    assert "Decisions/second:" in output
    assert "Truncated episodes:     1" in output
    assert "Not measured" in output
    assert "tracemalloc was disabled" in output


def test_report_identifies_traced_memory(capsys):
    print_benchmark_report(make_result(peak_traced_python_memory_bytes=1024 * 1024))

    output = capsys.readouterr().out

    assert "1.00 MiB" in output
    assert "not total process RAM" in output


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"warmup_episodes": -1}, "warmup_episodes"),
        ({"episodes": 0}, "episodes"),
        ({"episodes": -1}, "episodes"),
        ({"seed": -1}, "seed"),
        ({"episodes": True}, "episodes"),
        ({"warmup_episodes": 1.5}, "warmup_episodes"),
        ({"measure_memory": 1}, "measure_memory"),
    ],
)
def test_profiler_rejects_invalid_arguments(kwargs, message):
    with pytest.raises(ValueError, match=message):
        profile_classical_environment(**kwargs)


def test_zero_warmup_is_supported():
    result = profile_classical_environment(
        warmup_episodes=0,
        episodes=1,
        seed=10,
    )

    assert result.warmup_episodes == 0
    assert result.measured_episodes == 1


def test_throughput_mode_does_not_start_tracemalloc(monkeypatch):

    original_start = tracemalloc.start

    def unexpected_start(*args, **kwargs):
        pytest.fail("tracemalloc.start() should not be called in throughput mode")

    monkeypatch.setattr(tracemalloc, "start", unexpected_start)

    result = profile_classical_environment(
        warmup_episodes=0,
        episodes=1,
        seed=123,
        measure_memory=False,
    )

    assert result.peak_traced_python_memory_bytes is None
    assert not tracemalloc.is_tracing()

    monkeypatch.setattr(tracemalloc, "start", original_start)


def test_memory_mode_reports_peak_traced_memory():
    result = profile_classical_environment(
        warmup_episodes=0,
        episodes=1,
        seed=123,
        measure_memory=True,
    )

    assert result.peak_traced_python_memory_bytes is not None
    assert result.peak_traced_python_memory_bytes >= 0
    assert not tracemalloc.is_tracing()


def test_memory_mode_rejects_existing_tracemalloc_session():
    tracemalloc.start()

    try:
        with pytest.raises(RuntimeError, match="already active"):
            profile_classical_environment(
                warmup_episodes=0,
                episodes=1,
                measure_memory=True,
            )

        assert tracemalloc.is_tracing()
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize(
    ("measure_memory", "warmup_episodes"),
    [
        (False, 0),
        (False, 1),
        (True, 0),
        (True, 1),
    ],
)
def test_profiler_cleanup_when_evaluation_raises(
    monkeypatch,
    measure_memory,
    warmup_episodes,
):
    from apexrl.evaluation import performance

    closed = []

    class FakeEnv:
        class Simulator:
            dt = 1 / 60

        simulator = Simulator()

        class EnvConfig:
            action_repeat = 4

        env_config = EnvConfig()

        def close(self):
            closed.append(True)

    fake_env = FakeEnv()

    monkeypatch.setattr(
        performance,
        "create_oval_track",
        lambda: type("FakeTrack", (), {"length": 200.0, "width": 20.0})(),
    )
    monkeypatch.setattr(performance, "RacingEnv", lambda **kwargs: fake_env)
    monkeypatch.setattr(
        performance,
        "ClassicalRacingAgent",
        lambda **kwargs: object(),
    )
    monkeypatch.setattr(
        performance,
        "make_classical_policy",
        lambda *args: lambda obs: obs,
    )

    def fail_evaluation(**kwargs):
        raise RuntimeError("injected evaluation failure")

    monkeypatch.setattr(performance, "evaluate_policy", fail_evaluation)

    with pytest.raises(RuntimeError, match="injected"):
        performance.profile_classical_environment(
            warmup_episodes=warmup_episodes,
            episodes=1,
            measure_memory=measure_memory,
        )

    assert closed == [True]
    assert not tracemalloc.is_tracing()


def test_profile_counts_actual_episode_work():
    """Integration check: totals are summed from actual episode metrics."""
    result = profile_classical_environment(
        warmup_episodes=0,
        episodes=1,
        seed=123,
    )

    assert result.total_decisions == sum(episode.decisions for episode in result.episodes)
    assert result.total_physics_ticks == sum(episode.physics_ticks for episode in result.episodes)
    assert result.total_simulated_time == pytest.approx(
        sum(episode.elapsed_time for episode in result.episodes)
    )
    assert result.total_decisions > 0
    assert result.total_physics_ticks > 0


def test_cli_memory_flag():
    args = build_parser().parse_args(["--memory"])
    assert args.memory is True


def test_cli_memory_flag_defaults_to_false():
    args = build_parser().parse_args([])
    assert args.memory is False


@pytest.mark.parametrize(
    "arguments",
    [
        ["--episodes", "0"],
        ["--warmup", "-1"],
        ["--seed", "-1"],
        ["--episodes", "invalid"],
    ],
)
def test_cli_rejects_invalid_arguments(arguments):
    with pytest.raises(SystemExit):
        build_parser().parse_args(arguments)
