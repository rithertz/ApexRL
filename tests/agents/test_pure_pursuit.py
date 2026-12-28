"""Tests for the ApexRL Pure Pursuit controller."""

from math import atan2, isfinite, pi

import pytest

from apexrl.agents import (
    PurePursuitConfig,
    PurePursuitController,
)
from apexrl.track import create_oval_track
from apexrl.vehicle.dynamics import VehicleState


@pytest.fixture
def track():
    return create_oval_track()


@pytest.fixture
def controller():
    return PurePursuitController()


@pytest.fixture
def initial_state(track):
    start = track.centerline[0]
    following = track.centerline[1]

    heading = atan2(
        following.y - start.y,
        following.x - start.x,
    )

    return VehicleState(
        x=start.x,
        y=start.y,
        heading=heading,
    )


def test_controller_initializes_with_default_configuration():
    controller = PurePursuitController()

    assert controller.config.lookahead_distance == 8.0


def test_controller_accepts_custom_lookahead():
    controller = PurePursuitController(
        config=PurePursuitConfig(lookahead_distance=12.0),
    )

    assert controller.config.lookahead_distance == 12.0


def test_controller_returns_finite_steering(
    track,
    controller,
    initial_state,
):
    steering = controller.compute_steering(track, initial_state)

    assert isfinite(steering)


def test_controller_returns_normalized_steering(
    track,
    controller,
    initial_state,
):
    steering = controller.compute_steering(track, initial_state)

    assert -1.0 <= steering <= 1.0


def test_controller_steers_left_when_target_is_to_the_left(
    track,
    controller,
    initial_state,
):
    state = VehicleState(
        x=initial_state.x,
        y=initial_state.y,
        heading=initial_state.heading - 0.5,
    )

    steering = controller.compute_steering(track, state)

    assert steering > 0.0


def test_controller_steers_right_when_target_is_to_the_right(
    track,
    controller,
    initial_state,
):
    state = VehicleState(
        x=initial_state.x,
        y=initial_state.y,
        heading=initial_state.heading + 0.5,
    )

    steering = controller.compute_steering(track, state)

    assert steering < 0.0


def test_controller_saturates_steering_at_vehicle_limit(
    track,
    controller,
    initial_state,
):
    state = VehicleState(
        x=initial_state.x,
        y=initial_state.y,
        heading=initial_state.heading + pi / 2.0,
    )

    steering = controller.compute_steering(track, state)

    assert steering == pytest.approx(-1.0)


def test_controller_handles_lookahead_across_track_seam(track):
    controller = PurePursuitController()

    start = track.centerline[-1]
    following = track.centerline[0]

    state = VehicleState(
        x=start.x,
        y=start.y,
        heading=atan2(
            following.y - start.y,
            following.x - start.x,
        ),
    )

    steering = controller.compute_steering(track, state)

    assert isfinite(steering)
    assert -1.0 <= steering <= 1.0


def test_controller_rejects_lookahead_at_least_half_track_length(track):
    config = PurePursuitConfig(
        lookahead_distance=track.length / 2.0,
    )
    controller = PurePursuitController(config=config)

    with pytest.raises(ValueError, match="half the track length"):
        controller.compute_steering(
            track,
            VehicleState(),
        )


@pytest.mark.parametrize(
    "lookahead",
    [
        0.0,
        -1.0,
        float("inf"),
        float("-inf"),
        float("nan"),
        True,
        "8",
    ],
)
def test_config_rejects_invalid_lookahead(lookahead):
    with pytest.raises(ValueError):
        PurePursuitConfig(lookahead_distance=lookahead)


def test_controller_rejects_invalid_track(controller, initial_state):
    with pytest.raises(TypeError):
        controller.compute_steering("not a track", initial_state)


def test_controller_rejects_invalid_vehicle_state(track, controller):
    with pytest.raises(TypeError):
        controller.compute_steering(track, "not a vehicle state")


def test_controller_rejects_invalid_vehicle_configuration():
    with pytest.raises(TypeError):
        PurePursuitController(vehicle_config="invalid")


def test_controller_rejects_invalid_controller_configuration():
    with pytest.raises(TypeError):
        PurePursuitController(config="invalid")


def test_compute_lookahead_target_returns_point(
    track,
    controller,
    initial_state,
):
    from apexrl.track.geometry import Point2D

    target = controller.compute_lookahead_target(track, initial_state)

    assert isinstance(target, Point2D)


def test_compute_steering_uses_public_lookahead_target(
    track,
    controller,
    initial_state,
):
    from math import hypot, sin

    from apexrl.track.geometry import Point2D
    from apexrl.vehicle.dynamics import normalize_angle

    target = controller.compute_lookahead_target(track, initial_state)

    assert isinstance(target, Point2D)

    dx = target.x - initial_state.x
    dy = target.y - initial_state.y

    alpha = normalize_angle(atan2(dy, dx) - initial_state.heading)

    expected_angle = atan2(
        2.0 * 2.5 * sin(alpha),
        hypot(dx, dy),
    )

    expected_steering = expected_angle / (pi / 6.0)
    expected_steering = max(-1.0, min(expected_steering, 1.0))

    actual = controller.compute_steering(track, initial_state)

    assert actual == pytest.approx(expected_steering)


def test_compute_lookahead_target_rejects_invalid_track(controller):
    with pytest.raises(TypeError):
        controller.compute_lookahead_target("invalid", VehicleState())


def test_compute_lookahead_target_rejects_invalid_state(
    track,
    controller,
):
    with pytest.raises(TypeError):
        controller.compute_lookahead_target(track, "invalid")
