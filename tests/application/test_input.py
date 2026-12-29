"""Tests for keyboard input translation."""

import pygame
import pytest

from apexrl.application.input import KeyboardInput


@pytest.fixture
def keyboard() -> KeyboardInput:
    return KeyboardInput()


def make_keys(*pressed: int) -> dict[int, bool]:
    """Build a keyboard-state mapping with the specified keys pressed."""
    all_keys = (
        pygame.K_w,
        pygame.K_UP,
        pygame.K_s,
        pygame.K_DOWN,
        pygame.K_a,
        pygame.K_LEFT,
        pygame.K_d,
        pygame.K_RIGHT,
    )

    return {key: key in pressed for key in all_keys}


def test_no_keys_pressed_returns_neutral_control(keyboard):
    control = keyboard.get_control(make_keys())

    assert control.steering == 0.0
    assert control.throttle == 0.0
    assert control.brake == 0.0


@pytest.mark.parametrize(
    "key",
    [pygame.K_w, pygame.K_UP],
)
def test_acceleration_keys(keyboard, key):
    control = keyboard.get_control(make_keys(key))

    assert control.throttle == 1.0
    assert control.brake == 0.0


@pytest.mark.parametrize(
    "key",
    [pygame.K_s, pygame.K_DOWN],
)
def test_braking_keys(keyboard, key):
    control = keyboard.get_control(make_keys(key))

    assert control.brake == 1.0
    assert control.throttle == 0.0


@pytest.mark.parametrize(
    "key",
    [pygame.K_a, pygame.K_LEFT],
)
def test_left_steering_keys(keyboard, key):
    control = keyboard.get_control(make_keys(key))

    assert control.steering == 1.0


@pytest.mark.parametrize(
    "key",
    [pygame.K_d, pygame.K_RIGHT],
)
def test_right_steering_keys(keyboard, key):
    control = keyboard.get_control(make_keys(key))

    assert control.steering == -1.0


def test_opposite_steering_keys_cancel(keyboard):
    control = keyboard.get_control(make_keys(pygame.K_a, pygame.K_d))

    assert control.steering == 0.0


def test_acceleration_and_steering_can_be_combined(keyboard):
    control = keyboard.get_control(make_keys(pygame.K_w, pygame.K_a))

    assert control.throttle == 1.0
    assert control.steering == 1.0
    assert control.brake == 0.0


def test_acceleration_and_braking_can_be_combined(keyboard):
    control = keyboard.get_control(make_keys(pygame.K_w, pygame.K_s))

    assert control.throttle == 1.0
    assert control.brake == 1.0


def test_invalid_keyboard_state_is_rejected(keyboard):
    with pytest.raises(TypeError):
        keyboard.get_control(None)
