"""Gymnasium environment for the ApexRL racing simulator."""

from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from apexrl.core.simulator import RacingSimulator
from apexrl.environment.config import RacingEnvConfig
from apexrl.environment.observations import build_observation
from apexrl.environment.rewards import (
    calculate_alignment_potential,
    calculate_potential_shaping,
    calculate_progress_reward,
    calculate_terminal_reward,
)
from apexrl.sensors.ray_sensor_config import RaySensorConfig
from apexrl.track.progress_config import ProgressConfig
from apexrl.track.track import Track
from apexrl.vehicle.dynamics import VehicleControl
from apexrl.vehicle.vehicle_config import VehicleConfig


class RacingEnv(gym.Env[np.ndarray, np.ndarray]):
    """Continuous-control autonomous racing environment."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        track: Track,
        vehicle_config: VehicleConfig | None = None,
        sensor_config: RaySensorConfig | None = None,
        progress_config: ProgressConfig | None = None,
        env_config: RacingEnvConfig | None = None,
    ) -> None:
        super().__init__()

        self.track = track
        self.vehicle_config = vehicle_config or VehicleConfig()
        self.sensor_config = sensor_config or RaySensorConfig()
        self.progress_config = progress_config or ProgressConfig()
        self.env_config = env_config or RacingEnvConfig()

        self.simulator = RacingSimulator(
            track=self.track,
            vehicle_config=self.vehicle_config,
            sensor_config=self.sensor_config,
            progress_config=self.progress_config,
        )

        # Action: [steering, throttle, brake].
        self.action_space = spaces.Box(
            low=np.array([-1.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        # Observation: 6 vehicle/progress values + one value per ray.
        observation_size = 6 + len(self.sensor_config.ray_angles)

        observation_low = np.array(
            [0.0, -1.0, -1.0, -1.0, -1.0, -1.0] + [0.0] * len(self.sensor_config.ray_angles),
            dtype=np.float32,
        )
        observation_high = np.ones(observation_size, dtype=np.float32)

        self.observation_space = spaces.Box(
            low=observation_low,
            high=observation_high,
            dtype=np.float32,
        )

        self._has_reset = False
        self._episode_done = False

        self._initial_progress = 0.0
        self._episode_return = 0.0
        self._episode_steps = 0
        self._physics_ticks = 0
        self._total_path_distance = 0.0

        self._reward_progress_total = 0.0
        self._reward_shaping_total = 0.0
        self._reward_terminal_total = 0.0

        self._snapshot = None

    def _build_observation(self, snapshot) -> np.ndarray:
        """Build and validate an observation from a simulator snapshot."""
        observation = build_observation(
            snapshot=snapshot,
            track=self.track,
            vehicle_config=self.vehicle_config,
            sensor_config=self.sensor_config,
        )

        if not self.observation_space.contains(observation):
            raise RuntimeError("Generated observation is outside the observation space.")

        return observation

    def _calculate_potential(self, snapshot) -> float:
        """Calculate the alignment potential for a simulator snapshot."""
        projection = snapshot.progress_state.projection

        return calculate_alignment_potential(
            lateral_offset=projection.lateral_offset,
            vehicle_heading=snapshot.vehicle_state.heading,
            track_heading=projection.heading,
            track_width=self.track.width,
        )

    def _convert_action(
        self,
        action: np.ndarray,
    ) -> tuple[VehicleControl, bool]:
        """Validate, clip and convert a Gymnasium action."""
        try:
            action_array = np.asarray(action, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError("Action must contain three numeric values.") from exc

        if action_array.shape != (3,):
            raise ValueError(f"Action must have shape (3,), got {action_array.shape}.")

        if not np.all(np.isfinite(action_array)):
            raise ValueError("Action must contain only finite values.")

        clipped_action = np.clip(
            action_array,
            self.action_space.low,
            self.action_space.high,
        )

        action_clipped = not np.array_equal(action_array, clipped_action)

        control = VehicleControl(
            steering=float(clipped_action[0]),
            throttle=float(clipped_action[1]),
            brake=float(clipped_action[2]),
        )

        return control, action_clipped

    def _build_info(
        self,
        *,
        reward_progress_raw: float = 0.0,
        reward_shaping_raw: float = 0.0,
        reward_terminal: float = 0.0,
        action_clipped: bool = False,
        lap_completed: bool = False,
        off_track: bool = False,
        progress_delta: float = 0.0,
        physics_steps: int = 0,
        terminated: bool = False,
        truncated: bool = False,
    ) -> dict:
        """Build diagnostic and evaluation information."""
        snapshot = self._snapshot

        return {
            "elapsed_time": snapshot.elapsed_time,
            "episode_steps": self._episode_steps,
            "physics_ticks": self._physics_ticks,
            "net_progress": (snapshot.progress_state.total_progress - self._initial_progress),
            "progress_status": snapshot.progress_state.status.value,
            "average_speed": (
                self._total_path_distance / snapshot.elapsed_time
                if snapshot.elapsed_time > 0.0
                else 0.0
            ),
            "total_path_distance": self._total_path_distance,
            "lap_completed": lap_completed,
            "lap_time": snapshot.elapsed_time if lap_completed else None,
            "off_track": off_track,
            "off_track_events": int(off_track),
            "action_clipped": action_clipped,
            "progress_delta": progress_delta,
            "physics_steps": physics_steps,
            "terminated": terminated,
            "truncated": truncated,
            "termination_reason": (
                snapshot.termination_reason.value
                if snapshot.termination_reason is not None
                else "lap_completed"
                if lap_completed
                else "time_limit"
                if truncated
                else None
            ),
            "reward_progress_raw": reward_progress_raw,
            "reward_progress_weighted": (
                self.env_config.progress_reward_weight * reward_progress_raw
            ),
            "reward_shaping_raw": reward_shaping_raw,
            "reward_shaping_weighted": (self.env_config.shaping_reward_weight * reward_shaping_raw),
            "reward_terminal": reward_terminal,
            "episode_return": self._episode_return,
            "reward_progress_total": self._reward_progress_total,
            "reward_shaping_total": self._reward_shaping_total,
            "reward_terminal_total": self._reward_terminal_total,
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict]:
        """Reset the environment and return the initial observation."""
        super().reset(seed=seed)

        if options:
            raise ValueError("Non-empty reset options are not currently supported.")

        self._snapshot = self.simulator.reset()

        self._initial_progress = self._snapshot.progress_state.total_progress
        self._episode_return = 0.0
        self._episode_steps = 0
        self._physics_ticks = 0
        self._total_path_distance = 0.0

        self._reward_progress_total = 0.0
        self._reward_shaping_total = 0.0
        self._reward_terminal_total = 0.0

        self._has_reset = True
        self._episode_done = False

        observation = self._build_observation(self._snapshot)

        info = self._build_info()

        return observation, info

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Advance the environment by one agent decision."""
        if not self._has_reset:
            raise RuntimeError("Call reset() before step().")

        if self._episode_done:
            raise RuntimeError("Episode has ended. Call reset() before stepping again.")

        control, action_clipped = self._convert_action(action)

        previous_potential = self._calculate_potential(self._snapshot)

        progress_delta_total = 0.0
        executed_ticks = 0

        lap_completed = False
        off_track = False

        for _ in range(self.env_config.action_repeat):
            previous_state = self._snapshot.vehicle_state

            self._snapshot = self.simulator.step(control)
            executed_ticks += 1
            self._physics_ticks += 1

            current_state = self._snapshot.vehicle_state

            self._total_path_distance += math.hypot(
                current_state.x - previous_state.x,
                current_state.y - previous_state.y,
            )

            progress_delta_total += self._snapshot.progress_state.progress_delta

            off_track = not self._snapshot.on_track

            lap_completed = not off_track and (
                self._snapshot.progress_state.total_progress - self._initial_progress
                >= self.track.length
            )

            if off_track or lap_completed:
                break
            if self._snapshot.elapsed_time >= self.env_config.episode_time_limit:
                break

        self._episode_steps += 1

        actual_duration = executed_ticks * self.simulator.dt

        reward_progress_raw = calculate_progress_reward(
            progress_delta=progress_delta_total,
            duration=actual_duration,
            max_speed=self.vehicle_config.max_speed,
        )

        next_potential = self._calculate_potential(self._snapshot)

        terminated = lap_completed or off_track

        reward_shaping_raw = calculate_potential_shaping(
            previous_potential=previous_potential,
            next_potential=next_potential,
            gamma_decision=self.env_config.gamma_decision,
            terminal=terminated,
        )

        reward_terminal = calculate_terminal_reward(
            lap_completed=lap_completed,
            off_track=off_track,
            config=self.env_config,
        )

        reward = (
            self.env_config.progress_reward_weight * reward_progress_raw
            + self.env_config.shaping_reward_weight * reward_shaping_raw
            + reward_terminal
        )

        truncated = (
            not terminated and self._snapshot.elapsed_time >= self.env_config.episode_time_limit
        )

        self._episode_done = terminated or truncated

        self._reward_progress_total += self.env_config.progress_reward_weight * reward_progress_raw
        self._reward_shaping_total += self.env_config.shaping_reward_weight * reward_shaping_raw
        self._reward_terminal_total += reward_terminal
        self._episode_return += reward

        observation = self._build_observation(self._snapshot)

        info = self._build_info(
            reward_progress_raw=reward_progress_raw,
            reward_shaping_raw=reward_shaping_raw,
            reward_terminal=reward_terminal,
            action_clipped=action_clipped,
            lap_completed=lap_completed,
            off_track=off_track,
            progress_delta=progress_delta_total,
            physics_steps=executed_ticks,
            terminated=terminated,
            truncated=truncated,
        )

        return observation, float(reward), terminated, truncated, info
