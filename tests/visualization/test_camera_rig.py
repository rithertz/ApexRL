"""Tests for the ApexRL CameraRig."""

from math import pi

import pytest

from apexrl.track import Point2D, create_oval_track
from apexrl.visualization import Camera
from apexrl.visualization.camera_rig import CameraRig


@pytest.fixture
def rig() -> CameraRig:
    return CameraRig(
        create_oval_track(),
        viewport=(0, 0, 1200, 800),
    )


def test_camera_rig_starts_at_overview(rig: CameraRig) -> None:
    camera = rig.get_camera()

    assert isinstance(camera, Camera)
    assert rig.zoom == 1.0
    assert camera.viewport_x == 0
    assert camera.viewport_y == 0
    assert camera.viewport_width == 1200
    assert camera.viewport_height == 800


def test_overview_camera_contains_all_track_boundaries(rig: CameraRig) -> None:
    camera = rig.get_camera()
    track = create_oval_track()

    for point in track.left_boundary + track.right_boundary:
        assert camera.min_x <= point.x <= camera.max_x
        assert camera.min_y <= point.y <= camera.max_y


def test_focus_camera_centres_requested_world_position(rig: CameraRig) -> None:
    focus = Point2D(12.0, -7.0)
    camera = rig.get_camera(focus)

    screen_position = camera.world_to_screen(focus)

    assert screen_position == pytest.approx(
        (
            camera.viewport_x + camera.viewport_width / 2,
            camera.viewport_y + camera.viewport_height / 2,
        )
    )


def test_focus_camera_does_not_change_overview_centre(rig: CameraRig) -> None:
    before = rig.get_camera()

    rig.get_camera(Point2D(100.0, 200.0))

    after = rig.get_camera()

    assert after.min_x == pytest.approx(before.min_x)
    assert after.max_x == pytest.approx(before.max_x)
    assert after.min_y == pytest.approx(before.min_y)
    assert after.max_y == pytest.approx(before.max_y)


def test_focus_rejects_invalid_type(rig: CameraRig) -> None:
    with pytest.raises(TypeError, match="focus"):
        rig.get_camera((1.0, 2.0))  # type: ignore[arg-type]


def test_zoom_in_increases_zoom_and_reduces_world_bounds(rig: CameraRig) -> None:
    before = rig.get_camera()

    new_zoom = rig.zoom_at((600.0, 400.0), 2.0)
    after = rig.get_camera()

    assert new_zoom == pytest.approx(2.0)
    assert rig.zoom == pytest.approx(2.0)
    assert after.world_width == pytest.approx(before.world_width / 2.0)
    assert after.world_height == pytest.approx(before.world_height / 2.0)


def test_zoom_out_decreases_zoom(rig: CameraRig) -> None:
    rig.zoom_at((600.0, 400.0), 2.0)

    new_zoom = rig.zoom_at((600.0, 400.0), 0.5)

    assert new_zoom == pytest.approx(1.0)


def test_zoom_keeps_cursor_world_position_stationary(rig: CameraRig) -> None:
    cursor = (825.0, 315.0)
    before = rig.get_camera().screen_to_world(*cursor)

    rig.zoom_at(cursor, 2.5)

    after = rig.get_camera().screen_to_world(*cursor)

    assert after.x == pytest.approx(before.x)
    assert after.y == pytest.approx(before.y)


def test_zoom_preserves_cursor_anchor_with_nonzero_viewport_origin() -> None:
    camera_rig = CameraRig(
        create_oval_track(),
        viewport=(100, 50, 1200, 800),
    )
    cursor = (875.0, 325.0)

    before = camera_rig.get_camera().screen_to_world(*cursor)
    camera_rig.zoom_at(cursor, 1.8)
    after = camera_rig.get_camera().screen_to_world(*cursor)

    assert after.x == pytest.approx(before.x)
    assert after.y == pytest.approx(before.y)


def test_zoom_is_clamped_to_maximum(rig: CameraRig) -> None:
    result = rig.zoom_at((600.0, 400.0), 100.0)

    assert result == pytest.approx(4.0)
    assert rig.zoom == pytest.approx(4.0)


def test_zoom_is_clamped_to_minimum(rig: CameraRig) -> None:
    result = rig.zoom_at((600.0, 400.0), 0.001)

    assert result == pytest.approx(0.5)
    assert rig.zoom == pytest.approx(0.5)


def test_zoom_at_rejects_invalid_factor(rig: CameraRig) -> None:
    for factor in (0.0, -1.0, float("inf"), float("nan"), True, "2"):
        with pytest.raises(ValueError, match="factor"):
            rig.zoom_at((600.0, 400.0), factor)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "position",
    [
        (1.0,),
        (1.0, 2.0, 3.0),
        [1.0, 2.0],
        (float("nan"), 2.0),
        (1.0, float("inf")),
        (True, 2.0),
        ("1", 2.0),
    ],
)
def test_zoom_at_rejects_invalid_screen_position(
    rig: CameraRig,
    position: object,
) -> None:
    with pytest.raises(ValueError, match="screen_position"):
        rig.zoom_at(position, 1.5)  # type: ignore[arg-type]


def test_set_viewport_updates_camera(rig: CameraRig) -> None:
    rig.set_viewport((100, 50, 900, 600))

    camera = rig.get_camera()

    assert rig.viewport == (100, 50, 900, 600)
    assert camera.viewport_x == 100
    assert camera.viewport_y == 50
    assert camera.viewport_width == 900
    assert camera.viewport_height == 600


def test_set_viewport_preserves_zoom_and_world_centre(rig: CameraRig) -> None:
    rig.zoom_at((600.0, 400.0), 2.0)
    before = rig.get_camera()
    before_center = before.screen_to_world(
        before.viewport_x + before.viewport_width / 2,
        before.viewport_y + before.viewport_height / 2,
    )

    rig.set_viewport((100, 50, 900, 600))
    after = rig.get_camera()
    after_center = after.screen_to_world(
        after.viewport_x + after.viewport_width / 2,
        after.viewport_y + after.viewport_height / 2,
    )

    assert rig.zoom == pytest.approx(2.0)
    assert after_center.x == pytest.approx(before_center.x)
    assert after_center.y == pytest.approx(before_center.y)


@pytest.mark.parametrize(
    "viewport",
    [
        (0, 0, 800),
        (0, 0, 800, 600, 1),
        [0, 0, 800, 600],
        (-1, 0, 800, 600),
        (0, -1, 800, 600),
        (0, 0, 80, 600),
        (0, 0, 800, 80),
        (0, 0, 800.5, 600),
        (0, 0, True, 600),
    ],
)
def test_set_viewport_rejects_invalid_viewport(
    rig: CameraRig,
    viewport: object,
) -> None:
    with pytest.raises(ValueError, match="viewport"):
        rig.set_viewport(viewport)  # type: ignore[arg-type]


def test_invalid_viewport_does_not_replace_current_viewport(rig: CameraRig) -> None:
    original = rig.viewport

    with pytest.raises(ValueError):
        rig.set_viewport((0, 0, 10, 10))

    assert rig.viewport == original


def test_reset_restores_overview_and_initial_zoom() -> None:
    camera_rig = CameraRig(
        create_oval_track(),
        viewport=(0, 0, 1200, 800),
        initial_zoom=1.5,
    )
    original = camera_rig.get_camera()

    camera_rig.zoom_at((800.0, 300.0), 2.0)
    camera_rig.get_camera(Point2D(100.0, 100.0))

    camera_rig.reset()
    restored = camera_rig.get_camera()

    assert camera_rig.zoom == pytest.approx(1.5)
    assert restored.min_x == pytest.approx(original.min_x)
    assert restored.max_x == pytest.approx(original.max_x)
    assert restored.min_y == pytest.approx(original.min_y)
    assert restored.max_y == pytest.approx(original.max_y)


def test_zero_world_margin_is_valid() -> None:
    camera_rig = CameraRig(
        create_oval_track(),
        viewport=(0, 0, 1200, 800),
        world_margin=0.0,
    )

    assert isinstance(camera_rig.get_camera(), Camera)


def test_constructor_rejects_invalid_track() -> None:
    with pytest.raises(TypeError, match="track"):
        CameraRig("invalid", viewport=(0, 0, 800, 600))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"padding": -1}, "padding"),
        ({"padding": True}, "padding"),
        ({"world_margin": -0.1}, "world_margin"),
        ({"world_margin": float("nan")}, "world_margin"),
        ({"min_zoom": 0.0}, "min_zoom"),
        ({"max_zoom": float("inf")}, "max_zoom"),
        ({"max_zoom": 0.25, "min_zoom": 0.5}, "max_zoom"),
        ({"initial_zoom": 5.0}, "initial_zoom"),
    ],
)
def test_constructor_rejects_invalid_configuration(
    kwargs: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        CameraRig(
            create_oval_track(),
            viewport=(0, 0, 1200, 800),
            **kwargs,  # type: ignore[arg-type]
        )


def test_follow_state_is_uninitialized_at_construction(rig):
    assert rig.follow_position is None
    assert rig.follow_heading is None


def test_first_follow_update_initializes_immediately(rig):
    position = Point2D(12.0, -7.0)
    heading = 0.75

    rig.update_follow(position, heading, 1.0 / 60.0)

    assert rig.follow_position == position
    assert rig.follow_heading == pytest.approx(heading)


def test_follow_position_smoothly_tracks_target(rig):
    initial = Point2D(0.0, 0.0)
    target = Point2D(10.0, 0.0)

    rig.update_follow(initial, 0.0, 1.0 / 60.0)
    rig.update_follow(target, 0.0, 1.0 / 60.0)

    assert 0.0 < rig.follow_position.x < target.x
    assert rig.follow_position.y == pytest.approx(0.0)


def test_follow_position_converges_to_target(rig):
    target = Point2D(10.0, 5.0)

    rig.update_follow(Point2D(0.0, 0.0), 0.0, 1.0 / 60.0)

    for _ in range(300):
        rig.update_follow(target, 0.0, 1.0 / 60.0)

    assert rig.follow_position.x == pytest.approx(target.x, abs=0.001)
    assert rig.follow_position.y == pytest.approx(target.y, abs=0.001)


def test_follow_smoothing_is_independent_of_frame_rate():
    target = Point2D(10.0, 5.0)

    rig_30 = CameraRig(create_oval_track(), viewport=(0, 0, 1200, 800))
    rig_60 = CameraRig(create_oval_track(), viewport=(0, 0, 1200, 800))

    initial = Point2D(0.0, 0.0)

    rig_30.update_follow(initial, 0.0, 1.0 / 30.0)
    rig_60.update_follow(initial, 0.0, 1.0 / 60.0)

    for _ in range(30):
        rig_30.update_follow(target, 0.0, 1.0 / 30.0)

    for _ in range(60):
        rig_60.update_follow(target, 0.0, 1.0 / 60.0)

    assert rig_30.follow_position.x == pytest.approx(rig_60.follow_position.x)
    assert rig_30.follow_position.y == pytest.approx(rig_60.follow_position.y)


def test_follow_heading_tracks_target(rig):
    rig.update_follow(Point2D(0.0, 0.0), 0.0, 1.0 / 60.0)
    rig.update_follow(Point2D(0.0, 0.0), pi / 2.0, 1.0 / 60.0)

    assert 0.0 < rig.follow_heading < pi / 2.0


def test_follow_heading_uses_shortest_angular_path(rig):
    rig.update_follow(Point2D(0.0, 0.0), pi - 0.05, 1.0 / 60.0)
    rig.update_follow(Point2D(0.0, 0.0), -pi + 0.05, 1.0 / 60.0)

    # The heading should remain close to the pi boundary rather than
    # rotating almost a full revolution.
    assert abs(abs(rig.follow_heading) - pi) < 0.1


def test_follow_camera_requires_initialized_follow_state(rig):
    with pytest.raises(RuntimeError, match="update_follow"):
        rig.get_follow_camera()


def test_follow_camera_places_vehicle_at_below_center_anchor(rig):
    position = Point2D(12.0, -7.0)

    rig.update_follow(position, 0.0, 1.0 / 60.0)
    camera = rig.get_follow_camera()

    assert camera.world_to_screen(position) == pytest.approx(rig.follow_anchor)


def test_follow_anchor_is_at_58_percent_viewport_height(rig):
    assert rig.follow_anchor == pytest.approx((600.0, 464.0))


def test_follow_camera_rotates_vehicle_heading_to_screen_up(rig):
    position = Point2D(12.0, -7.0)
    heading = pi / 2.0

    rig.update_follow(position, heading, 1.0 / 60.0)
    camera = rig.get_follow_camera()

    vehicle_screen = camera.world_to_screen(position)
    forward_point = Point2D(
        position.x,
        position.y + 1.0,
    )
    forward_screen = camera.world_to_screen(forward_point)

    assert vehicle_screen == pytest.approx(rig.follow_anchor)
    assert forward_screen[0] == pytest.approx(vehicle_screen[0])
    assert forward_screen[1] < vehicle_screen[1]


def test_follow_updates_do_not_change_overview_camera(rig):
    before = rig.get_camera()

    rig.update_follow(Point2D(100.0, 200.0), 1.2, 1.0 / 60.0)
    rig.update_follow(Point2D(-50.0, 70.0), 2.0, 1.0 / 60.0)

    after = rig.get_camera()

    assert after.min_x == pytest.approx(before.min_x)
    assert after.max_x == pytest.approx(before.max_x)
    assert after.min_y == pytest.approx(before.min_y)
    assert after.max_y == pytest.approx(before.max_y)


def test_reset_follow_clears_follow_state(rig):
    rig.update_follow(Point2D(10.0, 20.0), 1.0, 1.0 / 60.0)

    rig.reset_follow()

    assert rig.follow_position is None
    assert rig.follow_heading is None


def test_follow_update_rejects_invalid_position(rig):
    with pytest.raises(TypeError, match="position"):
        rig.update_follow((1.0, 2.0), 0.0, 1.0 / 60.0)


@pytest.mark.parametrize(
    "heading",
    [float("nan"), float("inf"), True, "0"],
)
def test_follow_update_rejects_invalid_heading(rig, heading):
    with pytest.raises(ValueError, match="heading"):
        rig.update_follow(Point2D(0.0, 0.0), heading, 1.0 / 60.0)


@pytest.mark.parametrize(
    "delta_time",
    [-1.0, float("nan"), float("inf"), True, "0.016"],
)
def test_follow_update_rejects_invalid_delta_time(rig, delta_time):
    with pytest.raises(ValueError, match="delta_time"):
        rig.update_follow(Point2D(0.0, 0.0), 0.0, delta_time)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"follow_anchor_y": 0.49}, "follow_anchor_y"),
        ({"follow_anchor_y": 1.01}, "follow_anchor_y"),
        ({"follow_anchor_y": float("nan")}, "follow_anchor_y"),
        ({"position_smoothing_time": 0.0}, "position_smoothing_time"),
        ({"heading_smoothing_time": -0.1}, "heading_smoothing_time"),
    ],
)
def test_constructor_rejects_invalid_follow_configuration(kwargs, message):
    with pytest.raises(ValueError, match=message):
        CameraRig(
            create_oval_track(),
            viewport=(0, 0, 1200, 800),
            **kwargs,
        )


def test_overview_and_follow_zoom_start_equal(rig: CameraRig) -> None:
    assert rig.overview_zoom == pytest.approx(1.0)
    assert rig.follow_zoom == pytest.approx(1.0)


def test_overview_zoom_does_not_change_follow_zoom(rig: CameraRig) -> None:
    rig.zoom_at((600.0, 400.0), 2.0)

    assert rig.overview_zoom == pytest.approx(2.0)
    assert rig.follow_zoom == pytest.approx(1.0)


def test_follow_zoom_does_not_change_overview_zoom(rig: CameraRig) -> None:
    rig.update_follow(Point2D(10.0, 5.0), 0.0, 1.0)
    rig.zoom_follow(2.0)

    assert rig.follow_zoom == pytest.approx(2.0)
    assert rig.overview_zoom == pytest.approx(1.0)


def test_follow_zoom_keeps_vehicle_at_screen_anchor(rig: CameraRig) -> None:
    position = Point2D(10.0, 5.0)
    rig.update_follow(position, 0.0, 1.0)

    before = rig.get_follow_camera().world_to_screen(position)

    rig.zoom_follow(2.0)

    after = rig.get_follow_camera().world_to_screen(position)

    assert after == pytest.approx(before)
    assert after == pytest.approx(rig.follow_anchor)


def test_follow_zoom_is_clamped_to_limits(rig: CameraRig) -> None:
    assert rig.zoom_follow(100.0) == pytest.approx(4.0)
    assert rig.zoom_follow(0.001) == pytest.approx(0.5)


def test_follow_zoom_rejects_invalid_factor(rig: CameraRig) -> None:
    for factor in (0.0, -1.0, float("inf"), float("nan"), True, "2"):
        with pytest.raises(ValueError, match="factor"):
            rig.zoom_follow(factor)  # type: ignore[arg-type]


def test_reset_restores_both_zoom_levels(rig: CameraRig) -> None:
    rig.zoom_at((600.0, 400.0), 2.0)
    rig.zoom_follow(3.0)

    rig.reset()

    assert rig.overview_zoom == pytest.approx(1.0)
    assert rig.follow_zoom == pytest.approx(1.0)


def test_interpolation_returns_start_at_zero(rig: CameraRig) -> None:
    start = rig.get_camera()
    rig.update_follow(Point2D(20.0, 10.0), 1.0, 1.0)
    target = rig.get_follow_camera()

    result = rig.interpolate_cameras(start, target, 0.0)

    assert result is start


def test_interpolation_returns_target_at_one(rig: CameraRig) -> None:
    start = rig.get_camera()
    rig.update_follow(Point2D(20.0, 10.0), 1.0, 1.0)
    target = rig.get_follow_camera()

    result = rig.interpolate_cameras(start, target, 1.0)

    assert result is target


def test_interpolation_blends_camera_centre(rig: CameraRig) -> None:
    start = rig.get_camera()

    rig.update_follow(Point2D(20.0, 10.0), 0.0, 1.0)
    target = rig.get_follow_camera()

    result = rig.interpolate_cameras(start, target, 0.5)

    expected_x = (start.center.x + target.center.x) / 2.0
    expected_y = (start.center.y + target.center.y) / 2.0

    assert result.center.x == pytest.approx(expected_x)
    assert result.center.y == pytest.approx(expected_y)


def test_interpolation_blends_screen_anchor(rig: CameraRig) -> None:
    start = rig.get_camera()

    rig.update_follow(Point2D(20.0, 10.0), 0.0, 1.0)
    target = rig.get_follow_camera()

    result = rig.interpolate_cameras(start, target, 0.5)

    expected_x = (start.screen_anchor[0] + target.screen_anchor[0]) / 2.0
    expected_y = (start.screen_anchor[1] + target.screen_anchor[1]) / 2.0

    assert result.screen_anchor == pytest.approx((expected_x, expected_y))


def test_interpolation_blends_zoom_logarithmically(rig: CameraRig) -> None:
    start = rig.get_camera()

    rig.zoom_at((600.0, 400.0), 4.0)
    target = rig.get_camera()

    result = rig.interpolate_cameras(start, target, 0.5)

    assert result.world_width == pytest.approx((start.world_width * target.world_width) ** 0.5)
    assert result.world_height == pytest.approx((start.world_height * target.world_height) ** 0.5)


def test_interpolation_uses_shortest_rotation_path(rig: CameraRig) -> None:
    start = Camera(
        viewport_x=0,
        viewport_y=0,
        viewport_width=1200,
        viewport_height=800,
        min_x=-10.0,
        max_x=10.0,
        min_y=-10.0,
        max_y=10.0,
        rotation=3.0,
    )

    target = Camera(
        viewport_x=0,
        viewport_y=0,
        viewport_width=1200,
        viewport_height=800,
        min_x=-10.0,
        max_x=10.0,
        min_y=-10.0,
        max_y=10.0,
        rotation=-3.0,
    )

    result = rig.interpolate_cameras(start, target, 0.5)

    assert abs(result.rotation) == pytest.approx(pi)


def test_interpolation_preserves_camera_compatibility(rig: CameraRig) -> None:
    start = rig.get_camera()
    rig.update_follow(Point2D(20.0, 10.0), 0.0, 1.0)
    target = rig.get_follow_camera()

    result = rig.interpolate_cameras(start, target, 0.5)

    assert result.viewport_x == start.viewport_x
    assert result.viewport_y == start.viewport_y
    assert result.viewport_width == start.viewport_width
    assert result.viewport_height == start.viewport_height
    assert result.padding == start.padding


@pytest.mark.parametrize(
    "progress",
    [-0.1, 1.1, float("nan"), float("inf"), float("-inf"), True, "0.5"],
)
def test_interpolation_rejects_invalid_progress(
    rig: CameraRig,
    progress: object,
) -> None:
    camera = rig.get_camera()

    with pytest.raises(ValueError, match="progress"):
        rig.interpolate_cameras(
            camera,
            camera,
            progress,  # type: ignore[arg-type]
        )


def test_interpolation_rejects_invalid_camera_types(rig: CameraRig) -> None:
    camera = rig.get_camera()

    with pytest.raises(TypeError, match="start"):
        rig.interpolate_cameras("invalid", camera, 0.5)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="target"):
        rig.interpolate_cameras(camera, "invalid", 0.5)  # type: ignore[arg-type]


def test_interpolation_rejects_mismatched_viewports(rig: CameraRig) -> None:
    start = rig.get_camera()

    target = Camera(
        viewport_x=0,
        viewport_y=0,
        viewport_width=1000,
        viewport_height=800,
        min_x=-10.0,
        max_x=10.0,
        min_y=-10.0,
        max_y=10.0,
    )

    with pytest.raises(ValueError, match="viewport and padding"):
        rig.interpolate_cameras(start, target, 0.5)


def test_interpolation_rejects_mismatched_padding(rig: CameraRig) -> None:
    start = rig.get_camera()

    target = Camera(
        viewport_x=0,
        viewport_y=0,
        viewport_width=1200,
        viewport_height=800,
        min_x=-10.0,
        max_x=10.0,
        min_y=-10.0,
        max_y=10.0,
        padding=20,
    )

    with pytest.raises(ValueError, match="viewport and padding"):
        rig.interpolate_cameras(start, target, 0.5)
