"""Classical racing agent combining steering and speed control."""

from apexrl.agents.pure_pursuit import (
    PurePursuitConfig,
    PurePursuitController,
)
from apexrl.agents.speed_controller import (
    SpeedController,
    SpeedControllerConfig,
)
from apexrl.track.track import Track
from apexrl.vehicle.dynamics import VehicleControl, VehicleState
from apexrl.vehicle.vehicle_config import VehicleConfig


class ClassicalRacingAgent:
    """Combine Pure Pursuit steering and proportional speed control."""

    __slots__ = ("_steering_controller", "_speed_controller")

    def __init__(
        self,
        vehicle_config: VehicleConfig | None = None,
        steering_config: PurePursuitConfig | None = None,
        speed_config: SpeedControllerConfig | None = None,
    ) -> None:
        """Initialize both controllers with a shared vehicle configuration."""

        if vehicle_config is None:
            vehicle_config = VehicleConfig()
        elif not isinstance(vehicle_config, VehicleConfig):
            raise TypeError("vehicle_config must be a VehicleConfig instance.")

        self._steering_controller = PurePursuitController(
            vehicle_config=vehicle_config,
            config=steering_config,
        )

        self._speed_controller = SpeedController(
            vehicle_config=vehicle_config,
            config=speed_config,
        )

    def compute_control(
        self,
        track: Track,
        state: VehicleState,
    ) -> VehicleControl:
        """Calculate a complete vehicle control command.

        Args:
            track: Current racing circuit.
            state: Current vehicle state.

        Returns:
            VehicleControl containing normalized steering, throttle and brake.
        """

        if not isinstance(track, Track):
            raise TypeError("track must be a Track instance.")

        if not isinstance(state, VehicleState):
            raise TypeError("state must be a VehicleState instance.")

        steering = self._steering_controller.compute_steering(track, state)

        throttle, brake = self._speed_controller.compute_control(
            state.speed,
        )

        return VehicleControl(
            steering=steering,
            throttle=throttle,
            brake=brake,
        )
