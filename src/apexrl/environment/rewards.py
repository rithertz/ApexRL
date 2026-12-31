"""Pure reward calculations for the ApexRL racing environment."""

from __future__ import annotations

import math

from apexrl.environment.config import RacingEnvConfig


def _validate_finite_number(name: str, value: float) -> None:
    """Validate that a value is a finite real number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number.")

    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")


def calculate_progress_reward(
    progress_delta: float,
    duration: float,
    max_speed: float,
) -> float:
    """Calculate normalized signed progress over an agent decision."""
    _validate_finite_number("progress_delta", progress_delta)
    _validate_finite_number("duration", duration)
    _validate_finite_number("max_speed", max_speed)

    if duration <= 0.0:
        raise ValueError("duration must be positive.")

    if max_speed <= 0.0:
        raise ValueError("max_speed must be positive.")

    normalized_progress = progress_delta / (max_speed * duration)
    return float(max(-1.0, min(1.0, normalized_progress)))


def calculate_alignment_potential(
    lateral_offset: float,
    vehicle_heading: float,
    track_heading: float,
    track_width: float,
) -> float:
    """Calculate the alignment potential from lateral and heading errors."""
    _validate_finite_number("lateral_offset", lateral_offset)
    _validate_finite_number("vehicle_heading", vehicle_heading)
    _validate_finite_number("track_heading", track_heading)
    _validate_finite_number("track_width", track_width)

    if track_width <= 0.0:
        raise ValueError("track_width must be positive.")

    normalized_lateral_error = max(
        -1.0,
        min(1.0, lateral_offset / (track_width / 2.0)),
    )

    heading_error = math.atan2(
        math.sin(vehicle_heading - track_heading),
        math.cos(vehicle_heading - track_heading),
    )

    potential = -0.5 * abs(normalized_lateral_error) - 0.5 * (1.0 - math.cos(heading_error))

    return float(potential)


def calculate_potential_shaping(
    previous_potential: float,
    next_potential: float,
    gamma_decision: float,
    *,
    terminal: bool = False,
) -> float:
    """Calculate potential-based shaping for one agent decision.

    For a true terminal transition, the next-state potential is treated
    as zero. Time-limit truncations must pass terminal=False so that
    the actual next-state potential is retained.
    """
    _validate_finite_number("previous_potential", previous_potential)
    _validate_finite_number("next_potential", next_potential)
    _validate_finite_number("gamma_decision", gamma_decision)

    if not 0.0 <= gamma_decision <= 1.0:
        raise ValueError("gamma_decision must be between 0 and 1.")

    if not isinstance(terminal, bool):
        raise TypeError("terminal must be a boolean.")

    effective_next_potential = 0.0 if terminal else next_potential

    return float(gamma_decision * effective_next_potential - previous_potential)


def calculate_terminal_reward(
    lap_completed: bool,
    off_track: bool,
    config: RacingEnvConfig,
) -> float:
    """Return the terminal reward for a completed or failed episode."""
    if not isinstance(lap_completed, bool):
        raise TypeError("lap_completed must be a boolean.")

    if not isinstance(off_track, bool):
        raise TypeError("off_track must be a boolean.")

    if lap_completed and off_track:
        raise ValueError("lap_completed and off_track cannot both be True.")

    if lap_completed:
        return float(config.lap_completion_bonus)

    if off_track:
        return float(config.off_track_penalty)

    return 0.0
