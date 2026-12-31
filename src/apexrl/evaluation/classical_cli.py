"""Evaluate the classical racing agent over multiple episodes."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from apexrl.agents import ClassicalRacingAgent
from apexrl.environment.racing_env import RacingEnv
from apexrl.evaluation.evaluator import evaluate_policy, make_classical_policy
from apexrl.track import create_oval_track
from apexrl.vehicle.vehicle_config import VehicleConfig


def _positive_int(value: str) -> int:
    """Parse a strictly positive integer for CLI arguments."""
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error

    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")

    return parsed


def _non_negative_int(value: str) -> int:
    """Parse a non-negative integer for CLI arguments."""
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error

    if parsed < 0:
        raise argparse.ArgumentTypeError("must be zero or greater")

    return parsed


def build_parser() -> argparse.ArgumentParser:
    """Build the classical evaluation command-line parser."""
    parser = argparse.ArgumentParser(description="Evaluate the ApexRL classical racing baseline.")
    parser.add_argument(
        "--episodes",
        type=_positive_int,
        default=5,
        help="number of evaluation episodes (default: 5)",
    )
    parser.add_argument(
        "--seed",
        type=_non_negative_int,
        default=1000,
        help="base seed for episode resets (default: 1000)",
    )
    return parser


def print_report(summary) -> None:
    """Print per-episode metrics and aggregate evaluation results."""
    print("=" * 64)
    print("ApexRL - Classical Agent Evaluation")
    print("=" * 64)

    for episode in summary.episodes:
        if episode.lap_completed:
            result = "LAP COMPLETED"
        elif episode.off_track:
            result = "OFF TRACK"
        elif episode.truncated:
            result = "TIME LIMIT"
        else:
            result = "TERMINATED"

        print(f"Episode {episode.episode_index + 1:02d} | Seed: {episode.seed} | Result: {result}")
        print(
            f"  Return: {episode.episode_return:.3f} | "
            f"Time: {episode.elapsed_time:.2f} s | "
            f"Progress: {episode.net_progress:.2f} m"
        )
        print(
            f"  Average speed: {episode.average_speed:.2f} m/s | "
            f"Decisions: {episode.decisions} | "
            f"Physics ticks: {episode.physics_ticks}"
        )
        if episode.termination_reason is not None:
            print(f"  Termination reason: {episode.termination_reason}")

    print("-" * 64)
    print("Aggregate results")
    print("-" * 64)
    print(f"Episodes:             {summary.episode_count}")
    print(f"Success rate:         {summary.success_rate:.1%}")
    print(f"Off-track rate:       {summary.off_track_rate:.1%}")
    print(f"Mean return:          {summary.mean_return:.3f}")
    print(f"Return std. dev.:     {summary.std_return:.3f}")
    print(f"Mean elapsed time:    {summary.mean_elapsed_time:.2f} s")
    print(f"Mean average speed:   {summary.mean_average_speed:.2f} m/s")
    print(f"Mean net progress:    {summary.mean_net_progress:.2f} m")

    if summary.mean_lap_time is None:
        print("Mean lap time:        N/A (no successful laps)")
    else:
        print(f"Mean lap time:        {summary.mean_lap_time:.2f} s")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the classical-agent evaluation."""
    args = build_parser().parse_args(argv)

    track = create_oval_track()
    vehicle_config = VehicleConfig()

    env = RacingEnv(
        track=track,
        vehicle_config=vehicle_config,
    )
    agent = ClassicalRacingAgent(
        vehicle_config=vehicle_config,
    )

    try:
        policy = make_classical_policy(env, agent)
        summary = evaluate_policy(
            env=env,
            policy=policy,
            episodes=args.episodes,
            base_seed=args.seed,
        )
        print_report(summary)
    finally:
        env.close()

    return 0
