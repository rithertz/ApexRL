"""Observation construction for the ApexRL Gymnasium environment."""

from math import cos, sin

import numpy as np
from numpy.typing import NDArray

from apexrl.models.simulation import SimulationSnapshot
from apexrl.sensors.ray_sensor_config import RaySensorConfig
from apexrl.track.track import Track
from apexrl.vehicle.vehicle_config import VehicleConfig


def build_observation(
    snapshot: SimulationSnapshot,
    track: Track,
    vehicle_config: VehicleConfig,
    sensor_config: RaySensorConfig,
) -> NDArray[np.float32]:
    """Build the normalized float32 observation for one simulator snapshot.

    Observation layout:
        0: normalized vehicle speed
        1: normalized steering angle
        2: normalized signed lateral offset
        3: cosine of heading error
        4: sine of heading error
        5: normalized progress velocity
        6+: normalized ray sensor distances
    """
    if not isinstance(snapshot, SimulationSnapshot):
        raise TypeError("snapshot must be a SimulationSnapshot instance.")

    if not isinstance(track, Track):
        raise TypeError("track must be a Track instance.")

    if not isinstance(vehicle_config, VehicleConfig):
        raise TypeError("vehicle_config must be a VehicleConfig instance.")

    if not isinstance(sensor_config, RaySensorConfig):
        raise TypeError("sensor_config must be a RaySensorConfig instance.")

    if len(snapshot.sensor_readings) != len(sensor_config.ray_angles):
        raise ValueError("Sensor reading count does not match sensor configuration.")

    vehicle = snapshot.vehicle_state
    progress = snapshot.progress_state
    projection = progress.projection

    speed = np.clip(
        vehicle.speed / vehicle_config.max_speed,
        0.0,
        1.0,
    )

    steering = np.clip(
        vehicle.steering_angle / vehicle_config.max_steering_angle,
        -1.0,
        1.0,
    )

    lateral_offset = np.clip(
        projection.lateral_offset / (track.width / 2.0),
        -1.0,
        1.0,
    )

    heading_error = vehicle.heading - projection.heading

    progress_scale = vehicle_config.max_speed * vehicle_config.dt

    progress_velocity = np.clip(
        progress.progress_delta / progress_scale,
        -1.0,
        1.0,
    )

    sensor_distances = [
        np.clip(
            reading.distance / sensor_config.max_range,
            0.0,
            1.0,
        )
        for reading in snapshot.sensor_readings
    ]

    observation = np.asarray(
        [
            speed,
            steering,
            lateral_offset,
            cos(heading_error),
            sin(heading_error),
            progress_velocity,
            *sensor_distances,
        ],
        dtype=np.float32,
    )

    if not np.all(np.isfinite(observation)):
        raise ValueError("Observation contains non-finite values.")

    return observation
