"""Tests for ApexRL camera transformations."""

from dataclasses import FrozenInstanceError

import pytest

from apexrl.track import Point2D, create_oval_track
from apexrl.visualization import Camera


@pytest.fixture
def camera():
    return Camera(
        viewport_x=0,
        viewport_y=0,
        viewport_width=200,
        viewport_height=100,
        min_x=-10.0,
        max_x=10.0,
        min_y=-5.0,
        max_y=5.0,
        padding=0,
    )


def test_camera_preserves_world_aspect_ratio(camera):
    assert camera.scale == pytest.approx(10.0)
    assert camera.rendered_width == pytest.approx(200.0)
    assert camera.rendered_height == pytest.approx(100.0)


def test_camera_maps_world_origin_to_screen_center(camera):
    assert camera.world_to_screen(Point2D(0.0, 0.0)) == pytest.approx((100.0, 50.0))


def test_camera_inverts_world_y_axis(camera):
    top = camera.world_to_screen(Point2D(0.0, 5.0))
    bottom = camera.world_to_screen(Point2D(0.0, -5.0))

    assert top == pytest.approx((100.0, 0.0))
    assert bottom == pytest.approx((100.0, 100.0))


def test_camera_maps_world_bounds_to_screen_bounds(camera):
    assert camera.world_to_screen(Point2D(-10.0, -5.0)) == pytest.approx((0.0, 100.0))

    assert camera.world_to_screen(Point2D(10.0, 5.0)) == pytest.approx((200.0, 0.0))


def test_camera_centres_world_when_viewport_aspect_ratios_differ():
    camera = Camera(
        viewport_x=100,
        viewport_y=50,
        viewport_width=400,
        viewport_height=300,
        min_x=-10.0,
        max_x=10.0,
        min_y=-5.0,
        max_y=5.0,
        padding=20,
    )

    assert camera.scale == pytest.approx(18.0)
    assert camera.rendered_width == pytest.approx(360.0)
    assert camera.rendered_height == pytest.approx(180.0)
    assert camera.offset_x == pytest.approx(120.0)
    assert camera.offset_y == pytest.approx(110.0)


def test_camera_round_trip_preserves_world_coordinates(camera):
    original = Point2D(3.25, -1.75)

    screen = camera.world_to_screen(original)
    restored = camera.screen_to_world(*screen)

    assert restored.x == pytest.approx(original.x)
    assert restored.y == pytest.approx(original.y)


def test_camera_round_trip_with_nonzero_viewport_origin():
    camera = Camera(
        viewport_x=200,
        viewport_y=100,
        viewport_width=800,
        viewport_height=600,
        min_x=-20.0,
        max_x=20.0,
        min_y=-10.0,
        max_y=10.0,
    )

    original = Point2D(-12.5, 7.25)

    screen = camera.world_to_screen(original)
    restored = camera.screen_to_world(*screen)

    assert restored.x == pytest.approx(original.x)
    assert restored.y == pytest.approx(original.y)


def test_camera_from_track_includes_all_track_boundaries():
    track = create_oval_track()

    camera = Camera.from_track(
        track,
        viewport=(0, 0, 1200, 800),
    )

    for point in track.left_boundary + track.right_boundary:
        assert camera.min_x <= point.x <= camera.max_x
        assert camera.min_y <= point.y <= camera.max_y


def test_camera_from_track_adds_proportional_world_margin():
    track = create_oval_track()

    camera = Camera.from_track(
        track,
        viewport=(0, 0, 1200, 800),
        world_margin=0.10,
    )

    track_min_x = min(point.x for point in track.left_boundary + track.right_boundary)
    track_max_x = max(point.x for point in track.left_boundary + track.right_boundary)

    expected_margin = (track_max_x - track_min_x) * 0.10

    assert camera.min_x == pytest.approx(track_min_x - expected_margin)
    assert camera.max_x == pytest.approx(track_max_x + expected_margin)


def test_camera_from_track_respects_viewport_origin():
    camera = Camera.from_track(
        create_oval_track(),
        viewport=(250, 80, 900, 650),
    )

    assert camera.viewport_x == 250
    assert camera.viewport_y == 80


def test_camera_is_immutable(camera):
    with pytest.raises(FrozenInstanceError):
        camera.padding = 10


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("viewport_x", -1),
        ("viewport_y", -1),
        ("viewport_width", 0),
        ("viewport_height", 0),
        ("viewport_width", True),
        ("viewport_height", 100.5),
        ("padding", -1),
        ("padding", True),
        ("min_x", float("nan")),
        ("max_x", float("inf")),
        ("min_y", float("-inf")),
    ],
)
def test_camera_rejects_invalid_configuration(field, value):
    values = {
        "viewport_x": 0,
        "viewport_y": 0,
        "viewport_width": 200,
        "viewport_height": 100,
        "min_x": -10.0,
        "max_x": 10.0,
        "min_y": -5.0,
        "max_y": 5.0,
        "padding": 0,
    }

    values[field] = value

    with pytest.raises(ValueError):
        Camera(**values)


def test_camera_rejects_zero_width_world_bounds():
    with pytest.raises(ValueError, match="positive width"):
        Camera(
            viewport_x=0,
            viewport_y=0,
            viewport_width=200,
            viewport_height=100,
            min_x=5.0,
            max_x=5.0,
            min_y=-5.0,
            max_y=5.0,
        )


def test_camera_rejects_zero_height_world_bounds():
    with pytest.raises(ValueError, match="positive height"):
        Camera(
            viewport_x=0,
            viewport_y=0,
            viewport_width=200,
            viewport_height=100,
            min_x=-10.0,
            max_x=10.0,
            min_y=5.0,
            max_y=5.0,
        )


def test_camera_rejects_padding_that_consumes_viewport():
    with pytest.raises(ValueError, match="Horizontal padding"):
        Camera(
            viewport_x=0,
            viewport_y=0,
            viewport_width=100,
            viewport_height=100,
            min_x=-10.0,
            max_x=10.0,
            min_y=-5.0,
            max_y=5.0,
            padding=50,
        )


def test_camera_rejects_invalid_track():
    with pytest.raises(TypeError, match="track"):
        Camera.from_track(
            "invalid",
            viewport=(0, 0, 800, 600),
        )


@pytest.mark.parametrize(
    "viewport",
    [
        (0, 0, 800),
        (0, 0, 800, 600, 1),
        [0, 0, 800, 600],
        "invalid",
    ],
)
def test_camera_from_track_rejects_invalid_viewport(viewport):
    with pytest.raises(ValueError, match="viewport"):
        Camera.from_track(
            create_oval_track(),
            viewport=viewport,
        )


@pytest.mark.parametrize("world_margin", [-0.1, float("nan"), float("inf"), True])
def test_camera_from_track_rejects_invalid_world_margin(world_margin):
    with pytest.raises(ValueError, match="world_margin"):
        Camera.from_track(
            create_oval_track(),
            viewport=(0, 0, 800, 600),
            world_margin=world_margin,
        )


def test_world_to_screen_rejects_invalid_point(camera):
    with pytest.raises(TypeError, match="Point2D"):
        camera.world_to_screen((1.0, 2.0))


@pytest.mark.parametrize(
    ("screen_x", "screen_y"),
    [
        (float("nan"), 10.0),
        (10.0, float("inf")),
        (True, 10.0),
        ("10", 10.0),
    ],
)
def test_screen_to_world_rejects_invalid_coordinates(
    camera,
    screen_x,
    screen_y,
):
    with pytest.raises(ValueError):
        camera.screen_to_world(screen_x, screen_y)


def test_camera_default_rotation_is_zero(camera):
    assert camera.rotation == pytest.approx(0.0)


def test_camera_default_anchor_is_viewport_center(camera):
    assert camera.screen_anchor == pytest.approx((100.0, 50.0))


def test_camera_supports_custom_screen_anchor():
    camera = Camera(
        viewport_x=0,
        viewport_y=0,
        viewport_width=200,
        viewport_height=100,
        min_x=-10.0,
        max_x=10.0,
        min_y=-5.0,
        max_y=5.0,
        padding=0,
        target_screen_x=100.0,
        target_screen_y=58.0,
    )

    assert camera.world_to_screen(Point2D(0.0, 0.0)) == pytest.approx((100.0, 58.0))


@pytest.mark.parametrize(
    "rotation",
    [
        0.0,
        0.25,
        0.7853981633974483,
        1.5707963267948966,
        -1.5707963267948966,
        3.141592653589793,
    ],
)
def test_camera_rotation_round_trip(rotation):
    camera = Camera(
        viewport_x=0,
        viewport_y=0,
        viewport_width=800,
        viewport_height=600,
        min_x=-20.0,
        max_x=20.0,
        min_y=-15.0,
        max_y=15.0,
        rotation=rotation,
        target_screen_x=400.0,
        target_screen_y=350.0,
    )

    original = Point2D(7.25, -4.5)

    screen = camera.world_to_screen(original)
    restored = camera.screen_to_world(*screen)

    assert restored.x == pytest.approx(original.x)
    assert restored.y == pytest.approx(original.y)


def test_camera_rotates_world_right_direction():
    camera = Camera(
        viewport_x=0,
        viewport_y=0,
        viewport_width=200,
        viewport_height=200,
        min_x=-10.0,
        max_x=10.0,
        min_y=-10.0,
        max_y=10.0,
        padding=0,
        rotation=1.5707963267948966,
    )

    center = camera.world_to_screen(Point2D(0.0, 0.0))
    right = camera.world_to_screen(Point2D(1.0, 0.0))

    assert right[0] == pytest.approx(center[0])
    assert right[1] < center[1]


def test_camera_rotation_with_nonzero_viewport_origin():
    camera = Camera(
        viewport_x=100,
        viewport_y=50,
        viewport_width=800,
        viewport_height=600,
        min_x=-20.0,
        max_x=20.0,
        min_y=-15.0,
        max_y=15.0,
        rotation=0.65,
        target_screen_x=500.0,
        target_screen_y=400.0,
    )

    original = Point2D(-12.5, 7.25)

    screen = camera.world_to_screen(original)
    restored = camera.screen_to_world(*screen)

    assert restored.x == pytest.approx(original.x)
    assert restored.y == pytest.approx(original.y)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("rotation", float("nan")),
        ("rotation", float("inf")),
        ("rotation", True),
        ("target_screen_x", float("nan")),
        ("target_screen_y", float("inf")),
        ("target_screen_x", True),
        ("target_screen_y", "100"),
    ],
)
def test_camera_rejects_invalid_rotation_and_anchor(field, value):
    values = {
        "viewport_x": 0,
        "viewport_y": 0,
        "viewport_width": 200,
        "viewport_height": 100,
        "min_x": -10.0,
        "max_x": 10.0,
        "min_y": -5.0,
        "max_y": 5.0,
        "padding": 0,
    }

    values[field] = value

    with pytest.raises(ValueError):
        Camera(**values)


def test_camera_supports_partial_anchor_configuration():
    camera = Camera(
        viewport_x=0,
        viewport_y=0,
        viewport_width=200,
        viewport_height=100,
        min_x=-10.0,
        max_x=10.0,
        min_y=-5.0,
        max_y=5.0,
        padding=0,
        target_screen_y=58.0,
    )

    assert camera.screen_anchor == pytest.approx((100.0, 58.0))
