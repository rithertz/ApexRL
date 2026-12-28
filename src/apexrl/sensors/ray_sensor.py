"""Stateless ray-based range measurements for ApexRL vehicles."""

from math import cos, isfinite, sin

from apexrl.sensors.ray_intersection import intersect_ray_segment
from apexrl.sensors.ray_sensor_config import RaySensorConfig
from apexrl.sensors.ray_sensor_models import RangeReading, RayHit
from apexrl.track.geometry import Point2D
from apexrl.track.track import Track
from apexrl.vehicle.dynamics import VehicleState


class RaySensor:
    """Measure distances from a vehicle pose to the nearest track boundaries.

    The sensor is stateless. It consumes an immutable track and vehicle state
    and returns one immutable reading per configured relative ray angle.
    """

    __slots__ = ("_config",)

    def __init__(self, config: RaySensorConfig | None = None) -> None:
        if config is None:
            config = RaySensorConfig()
        if not isinstance(config, RaySensorConfig):
            raise TypeError("config must be a RaySensorConfig instance.")
        self._config = config

    @property
    def config(self) -> RaySensorConfig:
        """Return the immutable sensor configuration."""
        return self._config

    def measure(self, track: Track, vehicle_state: VehicleState) -> tuple[RangeReading, ...]:
        """Return ordered range readings for the supplied vehicle pose.

        Every configured ray is tested against every segment of both track
        boundaries. The nearest valid intersection wins. Equal-distance hits
        are resolved deterministically: left boundary first, then segment
        index. The closing segment of each boundary is always included.
        """
        if not isinstance(track, Track):
            raise TypeError("track must be a Track instance.")
        if not isinstance(vehicle_state, VehicleState):
            raise TypeError("vehicle_state must be a VehicleState instance.")

        if not track.left_boundary or not track.right_boundary:
            raise ValueError("Track boundaries must not be empty.")

        heading = vehicle_state.heading
        heading_cos = cos(heading)
        heading_sin = sin(heading)
        origin = Point2D(
            vehicle_state.x + self._config.origin_offset * heading_cos,
            vehicle_state.y + self._config.origin_offset * heading_sin,
        )

        readings: list[RangeReading] = []
        for relative_angle in self._config.ray_angles:
            world_angle = heading + relative_angle
            direction = Point2D(cos(world_angle), sin(world_angle))
            best: tuple[float, int, int, RayHit] | None = None

            for boundary_order, (boundary_name, boundary) in enumerate(
                (("left", track.left_boundary), ("right", track.right_boundary))
            ):
                for segment_index, segment_start in enumerate(boundary):
                    segment_end = boundary[(segment_index + 1) % len(boundary)]
                    intersection = intersect_ray_segment(
                        origin=origin,
                        direction=direction,
                        segment_start=segment_start,
                        segment_end=segment_end,
                        max_range=self._config.max_range,
                        tolerance=self._config.tolerance,
                    )
                    if intersection is None:
                        continue

                    hit = RayHit(
                        point=intersection.point,
                        boundary=boundary_name,
                        segment_index=segment_index,
                        distance=intersection.distance,
                    )
                    candidate = (
                        intersection.distance,
                        boundary_order,
                        segment_index,
                        hit,
                    )
                    if best is None:
                        best = candidate
                        continue

                    # Always preserve the geometrically nearest distance.
                    # Deterministic identity tie-breaking applies only when
                    # distances are exactly equal; tolerance must not let a
                    # farther boundary replace a nearer one.
                    if candidate[0] < best[0] or (
                        candidate[0] == best[0] and candidate[1:3] < best[1:3]
                    ):
                        best = candidate

            if best is None:
                readings.append(
                    RangeReading(
                        relative_angle=relative_angle,
                        origin=origin,
                        direction=direction,
                        distance=self._config.max_range,
                        hit=False,
                        hit_details=None,
                    )
                )
            else:
                hit = best[3]
                readings.append(
                    RangeReading(
                        relative_angle=relative_angle,
                        origin=origin,
                        direction=direction,
                        distance=hit.distance,
                        hit=True,
                        hit_details=hit,
                    )
                )

        if not all(isfinite(reading.distance) for reading in readings):
            raise ValueError("Sensor produced a non-finite range reading.")
        return tuple(readings)
