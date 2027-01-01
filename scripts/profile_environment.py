"""Run the ApexRL headless performance benchmark."""

from __future__ import annotations

import argparse

from apexrl.evaluation.performance import (
    print_benchmark_report,
    profile_classical_environment,
)


def non_negative_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error

    if parsed < 0:
        raise argparse.ArgumentTypeError("must be zero or greater")

    return parsed


def positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error

    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")

    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Profile the ApexRL headless racing environment.")
    parser.add_argument("--seed", type=non_negative_int, default=1000)
    parser.add_argument("--warmup", type=non_negative_int, default=1)
    parser.add_argument("--episodes", type=positive_int, default=5)
    parser.add_argument(
        "--json",
        dest="json_path",
        default=None,
        help="optional path for exporting benchmark results as JSON",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    result = profile_classical_environment(
        warmup_episodes=args.warmup,
        episodes=args.episodes,
        seed=args.seed,
    )

    print_benchmark_report(result)

    if args.json_path:
        result.save_json(args.json_path)
        print(f"\nJSON benchmark saved to: {args.json_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
