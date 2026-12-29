"""Keyboard input translation for the ApexRL application."""

from typing import Protocol

import pygame

from apexrl.vehicle.dynamics import VehicleControl


class KeyboardState(Protocol):
    """Minimal interface required from a Pygame keyboard state."""

    def __getitem__(self, key: int, /) -> bool:
        """Return whether the specified key is currently pressed."""
        ...


class KeyboardInput:
    """Translate the current keyboard state into vehicle controls."""

    __slots__ = ()

    def get_control(self, keys: KeyboardState) -> VehicleControl:
        """Create a vehicle control command from the pressed keys.

        Args:
            keys: Current keyboard state, typically returned by
                pygame.key.get_pressed().

        Returns:
            Normalized steering, throttle and brake controls.
        """
        if not hasattr(keys, "__getitem__"):
            raise TypeError("keys must support integer-key indexing.")

        accelerate = keys[pygame.K_w] or keys[pygame.K_UP]
        brake = keys[pygame.K_s] or keys[pygame.K_DOWN]

        steer_left = keys[pygame.K_a] or keys[pygame.K_LEFT]
        steer_right = keys[pygame.K_d] or keys[pygame.K_RIGHT]

        if steer_left == steer_right:
            steering = 0.0
        elif steer_left:
            steering = 1.0
        else:
            steering = -1.0

        return VehicleControl(
            steering=steering,
            throttle=float(accelerate),
            brake=float(brake),
        )
