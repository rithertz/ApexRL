"""Policy evaluation utilities for the ApexRL Gymnasium environment."""

from collections.abc import Callable

import numpy as np

from apexrl.agents.classical_racing_agent import ClassicalRacingAgent
from apexrl.environment.racing_env import RacingEnv
from apexrl.evaluation.metrics import EpisodeMetrics, EvaluationSummary
from apexrl.vehicle.dynamics import VehicleControl

Policy = Callable[[np.ndarray], np.ndarray]


def make_classical_policy(
    env: RacingEnv,
    agent: ClassicalRacingAgent,
) -> Policy:
    """Adapt a ClassicalRacingAgent to the evaluation policy interface."""

    if not isinstance(env, RacingEnv):
        raise TypeError("env must be a RacingEnv instance.")

    if not isinstance(agent, ClassicalRacingAgent):
        raise TypeError("agent must be a ClassicalRacingAgent instance.")

    def policy(observation: np.ndarray) -> np.ndarray:
        del observation  # The classical controller uses the simulator state directly.

        control: VehicleControl = agent.compute_control(
            track=env.track,
            state=env.simulator.snapshot.vehicle_state,
        )

        return np.array(
            [control.steering, control.throttle, control.brake],
            dtype=np.float32,
        )

    return policy


def evaluate_policy(
    env: RacingEnv,
    policy: Policy,
    *,
    episodes: int = 5,
    base_seed: int | None = 1000,
) -> EvaluationSummary:
    """Evaluate a policy over multiple independently reset episodes.

    When base_seed is provided, episode seeds are base_seed, base_seed + 1, etc.
    The same sequence can therefore be reused when comparing policies.
    """
    if not isinstance(env, RacingEnv):
        raise TypeError("env must be a RacingEnv instance.")

    if not callable(policy):
        raise TypeError("policy must be callable.")

    if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes <= 0:
        raise ValueError("episodes must be a positive integer.")

    if base_seed is not None and (
        isinstance(base_seed, bool) or not isinstance(base_seed, int) or base_seed < 0
    ):
        raise ValueError("base_seed must be a non-negative integer or None.")

    results = []

    for episode_index in range(episodes):
        seed = None if base_seed is None else base_seed + episode_index

        observation, _ = env.reset(seed=seed)
        terminated = False
        truncated = False

        while not (terminated or truncated):
            action = policy(observation)

            observation, _, terminated, truncated, info = env.step(action)

        snapshot = env.simulator.snapshot
        reason = snapshot.termination_reason

        results.append(
            EpisodeMetrics(
                episode_index=episode_index,
                seed=seed,
                episode_return=info["episode_return"],
                elapsed_time=info["elapsed_time"],
                physics_ticks=info["physics_ticks"],
                decisions=info["episode_steps"],
                net_progress=info["net_progress"],
                total_path_distance=info["total_path_distance"],
                average_speed=info["average_speed"],
                lap_completed=info["lap_completed"],
                off_track=info["off_track"],
                terminated=terminated,
                truncated=truncated,
                termination_reason=reason.value if reason is not None else None,
            )
        )

    return EvaluationSummary(episodes=tuple(results))
