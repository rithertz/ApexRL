"""Stateful vehicle interface for ApexRL."""

from apexrl.vehicle.dynamics import (
    VehicleControl,
    VehicleState,
    step_dynamics,
)
from apexrl.vehicle.vehicle_config import VehicleConfig


class Vehicle:
    """A stateful vehicle driven by the kinematic bicycle model.

    The Vehicle class manages configuration and current state.
    Physics calculations are delegated to step_dynamics().
    """

    __slots__ = ("_config", "_state")

    def __init__(
        self,
        config: VehicleConfig | None = None,
        initial_state: VehicleState | None = None,
    ) -> None:
        """Create a vehicle with an optional configuration and initial state."""

        if config is None:
            config = VehicleConfig()

        if not isinstance(config, VehicleConfig):
            raise TypeError("config must be a VehicleConfig instance.")

        if initial_state is None:
            initial_state = VehicleState()

        if not isinstance(initial_state, VehicleState):
            raise TypeError("initial_state must be a VehicleState instance.")

        self._config = config
        self._validate_state(initial_state)
        self._state = initial_state

    @property
    def config(self) -> VehicleConfig:
        """Return the vehicle's immutable configuration."""
        return self._config

    @property
    def state(self) -> VehicleState:
        """Return the vehicle's current immutable state."""
        return self._state

    def update(self, control: VehicleControl) -> VehicleState:
        """Advance the vehicle by one fixed physics timestep.

        Args:
            control: Normalised steering, throttle and brake inputs.

        Returns:
            The newly calculated vehicle state.

        Raises:
            TypeError: If control is not a VehicleControl instance.
            ValueError: If the physics calculation rejects the state.
        """

        if not isinstance(control, VehicleControl):
            raise TypeError("control must be a VehicleControl instance.")

        # Calculate first. Do not change the current state if this fails.
        next_state = step_dynamics(
            state=self._state,
            control=control,
            config=self._config,
        )

        self._state = next_state
        return self._state

    def reset(
        self,
        initial_state: VehicleState | None = None,
    ) -> VehicleState:
        """Reset the vehicle to a supplied state or the default state.

        Args:
            initial_state: Optional state to initialise the vehicle with.
                If omitted, the vehicle is reset to rest at the origin.

        Returns:
            The new current vehicle state.
        """

        if initial_state is None:
            initial_state = VehicleState()

        if not isinstance(initial_state, VehicleState):
            raise TypeError("initial_state must be a VehicleState instance.")

        # Validate before assignment so a failed reset changes nothing.
        self._validate_state(initial_state)

        self._state = initial_state
        return self._state

    def _validate_state(self, state: VehicleState) -> None:
        """Validate state values against this vehicle's configuration."""

        if state.speed > self._config.max_speed:
            raise ValueError("Initial speed exceeds the configured maximum speed.")

        if abs(state.steering_angle) > self._config.max_steering_angle:
            raise ValueError("Initial steering angle exceeds the configured maximum.")
