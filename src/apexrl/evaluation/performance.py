"""Headless performance profiling for ApexRL evaluation environments."""

from __future__ import annotations

import json
import sys
import tracemalloc
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter

from apexrl.agents import ClassicalRacingAgent
from apexrl.environment.racing_env import RacingEnv
from apexrl.evaluation.evaluator import evaluate_policy, make_classical_policy
from apexrl.evaluation.metrics import EpisodeMetrics
from apexrl.track import create_oval_track
from apexrl.vehicle.vehicle_config import VehicleConfig


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    """Configuration and measurements from one benchmark run."""

    seed: int
    warmup_episodes: int
    measured_episodes: int
    track: str
    track_length: float
    track_width: float
    physics_frequency: float
    simulation_timestep: float
    action_repeat: int
    decision_frequency: float
    policy: str
    python_version: str
    package_versions: dict[str, str]
    total_decisions: int
    total_physics_ticks: int
    total_simulated_time: float
    total_wall_time: float
    reset_time: float
    policy_time: float
    environment_step_time: float
    peak_traced_python_memory_bytes: int | None
    lap_completions: int
    off_track_episodes: int
    truncated_episodes: int
    episodes: tuple[EpisodeMetrics, ...]

    @property
    def decisions_per_second(self) -> float:
        return self._rate(self.total_decisions, self.total_wall_time)

    @property
    def physics_ticks_per_second(self) -> float:
        return self._rate(self.total_physics_ticks, self.total_wall_time)

    @property
    def simulated_seconds_per_wall_second(self) -> float:
        return self._rate(self.total_simulated_time, self.total_wall_time)

    @property
    def average_episode_wall_time(self) -> float:
        return self._rate(self.total_wall_time, self.measured_episodes)

    @property
    def average_decision_wall_time(self) -> float:
        return self._rate(self.total_wall_time, self.total_decisions)

    @property
    def lap_completion_rate(self) -> float:
        return self._rate(self.lap_completions, self.measured_episodes)

    @property
    def off_track_rate(self) -> float:
        return self._rate(self.off_track_episodes, self.measured_episodes)

    @staticmethod
    def _rate(numerator: float, denominator: float) -> float:
        return numerator / denominator if denominator > 0 else 0.0

    def to_dict(self) -> dict:
        """Return JSON-compatible benchmark data."""
        result = asdict(self)
        result.update(
            {
                "decisions_per_second": self.decisions_per_second,
                "physics_ticks_per_second": self.physics_ticks_per_second,
                "simulated_seconds_per_wall_second": (self.simulated_seconds_per_wall_second),
                "average_episode_wall_time": self.average_episode_wall_time,
                "average_decision_wall_time": self.average_decision_wall_time,
                "lap_completion_rate": self.lap_completion_rate,
                "off_track_rate": self.off_track_rate,
                "memory_measurement": (
                    "peak traced Python memory; not process RAM"
                    if self.peak_traced_python_memory_bytes is not None
                    else "not measured; tracemalloc disabled"
                ),
                "measurement_scope": (
                    "Includes environment resets, policy inference and environment "
                    "steps. Excludes environment construction, warm-up and reporting."
                ),
            }
        )
        return result

    def save_json(self, path: str | Path) -> None:
        """Write the benchmark result to a JSON file."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.to_dict(), indent=2),
            encoding="utf-8",
        )


def _package_version(package: str) -> str:
    try:
        return version(package)
    except PackageNotFoundError:
        return "not-installed"


def profile_classical_environment(
    *,
    warmup_episodes: int = 1,
    episodes: int = 5,
    seed: int = 1000,
    measure_memory: bool = False,
) -> BenchmarkResult:
    """Profile headless environment throughput using the classical policy.

    Memory tracing is disabled by default to avoid its instrumentation
    overhead during throughput measurements.
    """
    for name, value, minimum in (
        ("warmup_episodes", warmup_episodes, 0),
        ("episodes", episodes, 1),
        ("seed", seed, 0),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            qualifier = "non-negative" if minimum == 0 else "positive"
            raise ValueError(f"{name} must be a {qualifier} integer.")

    if not isinstance(measure_memory, bool):
        raise ValueError("measure_memory must be a boolean.")

    if measure_memory and tracemalloc.is_tracing():
        raise RuntimeError(
            "Cannot start benchmark memory measurement while tracemalloc is already active."
        )

    track = create_oval_track()
    vehicle_config = VehicleConfig()
    env = RacingEnv(track=track, vehicle_config=vehicle_config)
    agent = ClassicalRacingAgent(vehicle_config=vehicle_config)
    policy = make_classical_policy(env, agent)

    timing = {"reset": 0.0, "policy": 0.0, "step": 0.0}

    def collect_timing(phase: str, elapsed: float) -> None:
        timing[phase] += elapsed

    memory_started = False

    try:
        # Warm-up is excluded from measured timing and memory.
        if warmup_episodes:
            evaluate_policy(
                env=env,
                policy=policy,
                episodes=warmup_episodes,
                base_seed=seed,
            )

        timing = {"reset": 0.0, "policy": 0.0, "step": 0.0}

        if measure_memory:
            tracemalloc.start()
            memory_started = True
            tracemalloc.reset_peak()

        wall_started = perf_counter()
        summary = evaluate_policy(
            env=env,
            policy=policy,
            episodes=episodes,
            base_seed=seed + warmup_episodes,
            timing_callback=collect_timing,
        )
        total_wall_time = perf_counter() - wall_started

        peak_memory = None
        if measure_memory:
            _, peak_memory = tracemalloc.get_traced_memory()

        total_decisions = sum(item.decisions for item in summary.episodes)
        total_physics_ticks = sum(item.physics_ticks for item in summary.episodes)
        total_simulated_time = sum(item.elapsed_time for item in summary.episodes)

        dt = env.simulator.dt
        action_repeat = env.env_config.action_repeat
        physics_frequency = 1.0 / dt

        return BenchmarkResult(
            seed=seed,
            warmup_episodes=warmup_episodes,
            measured_episodes=episodes,
            track="ApexRL Oval",
            track_length=track.length,
            track_width=track.width,
            physics_frequency=physics_frequency,
            simulation_timestep=dt,
            action_repeat=action_repeat,
            decision_frequency=physics_frequency / action_repeat,
            policy="ClassicalRacingAgent (Pure Pursuit + speed controller)",
            python_version=sys.version.split()[0],
            package_versions={
                "numpy": _package_version("numpy"),
                "gymnasium": _package_version("gymnasium"),
                "stable-baselines3": _package_version("stable-baselines3"),
                "torch": _package_version("torch"),
                "pygame-ce": _package_version("pygame-ce"),
                "apexrl": _package_version("apexrl"),
            },
            total_decisions=total_decisions,
            total_physics_ticks=total_physics_ticks,
            total_simulated_time=total_simulated_time,
            total_wall_time=total_wall_time,
            reset_time=timing["reset"],
            policy_time=timing["policy"],
            environment_step_time=timing["step"],
            peak_traced_python_memory_bytes=peak_memory,
            lap_completions=sum(item.lap_completed for item in summary.episodes),
            off_track_episodes=sum(item.off_track for item in summary.episodes),
            truncated_episodes=sum(item.truncated for item in summary.episodes),
            episodes=summary.episodes,
        )
    finally:
        if memory_started and tracemalloc.is_tracing():
            tracemalloc.stop()
        env.close()


def print_benchmark_report(result: BenchmarkResult) -> None:
    """Print a readable benchmark report."""
    print("=" * 72)
    print("ApexRL - Headless Environment Performance Benchmark")
    print("=" * 72)

    print("Configuration")
    print(f"  Policy:                 {result.policy}")
    print(f"  Track:                  {result.track}")
    print(f"  Track length:           {result.track_length:.2f} m")
    print(f"  Track width:            {result.track_width:.2f} m")
    print(f"  Seed:                   {result.seed}")
    print(f"  Warm-up episodes:       {result.warmup_episodes}")
    print(f"  Measured episodes:      {result.measured_episodes}")
    print(f"  Python:                 {result.python_version}")
    print(f"  Physics frequency:      {result.physics_frequency:.2f} Hz")
    print(f"  Simulation timestep:    {result.simulation_timestep:.6f} s")
    print(f"  Action repeat:          {result.action_repeat}")
    print(f"  Decision frequency:     {result.decision_frequency:.2f} Hz")

    print("-" * 72)
    print("Measurements")
    print(f"  Total decisions:        {result.total_decisions}")
    print(f"  Total physics ticks:    {result.total_physics_ticks}")
    print(f"  Total simulated time:   {result.total_simulated_time:.2f} s")
    print(f"  Total wall-clock time:  {result.total_wall_time:.4f} s")
    print(f"  Decisions/second:       {result.decisions_per_second:.2f}")
    print(f"  Physics ticks/second:   {result.physics_ticks_per_second:.2f}")
    print(f"  Simulation speed:       {result.simulated_seconds_per_wall_second:.2f}x")
    print(f"  Average episode time:   {result.average_episode_wall_time:.4f} s")
    print(f"  Average decision time:  {result.average_decision_wall_time * 1000:.4f} ms")

    if result.peak_traced_python_memory_bytes is None:
        print("  Peak traced Python memory: Not measured")
        print("  Memory measurement:        tracemalloc was disabled")
    else:
        print(
            "  Peak traced Python memory: "
            f"{result.peak_traced_python_memory_bytes / (1024 * 1024):.2f} MiB"
        )

    print("-" * 72)
    print("Timing breakdown")
    print(f"  Environment resets:    {result.reset_time:.4f} s")
    print(f"  Policy computation:     {result.policy_time:.4f} s")
    print(f"  Environment steps:      {result.environment_step_time:.4f} s")

    print("-" * 72)
    print("Episode outcomes")
    print(f"  Lap completions:        {result.lap_completions} ({result.lap_completion_rate:.1%})")
    print(f"  Off-track episodes:     {result.off_track_episodes} ({result.off_track_rate:.1%})")
    print(f"  Truncated episodes:     {result.truncated_episodes}")

    print("-" * 72)
    if result.peak_traced_python_memory_bytes is None:
        print("Memory tracing was disabled for this throughput measurement.")
    else:
        print("Memory is peak traced Python memory, not total process RAM.")

    print("=" * 72)
