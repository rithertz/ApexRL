"""Tests for the ApexRL CameraRig."""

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
