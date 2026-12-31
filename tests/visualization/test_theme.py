"""Tests for the ApexRL visual design system."""

from dataclasses import FrozenInstanceError

import pytest

from apexrl.visualization.theme import (
    ApexPalette,
    ApexSpacing,
    ApexTheme,
    ApexTypography,
)


class TestApexPalette:
    def test_default_palette_uses_apex_motorsport_identity(self) -> None:
        palette = ApexPalette()

        assert palette.background == (16, 20, 25)
        assert palette.surface == (27, 34, 41)
        assert palette.accent == (34, 199, 201)
        assert palette.accent_hover == (128, 225, 223)

        assert palette.terrain == (38, 55, 47)
        assert palette.road == (52, 59, 66)
        assert palette.road_shoulder == (89, 100, 95)
        assert palette.runoff == (119, 119, 109)

        assert palette.kerb_red == (199, 68, 66)
        assert palette.kerb_light == (231, 232, 226)

        assert palette.vehicle == palette.accent
        assert palette.vehicle_glass == (20, 31, 39)
        assert palette.vehicle_tyre == (13, 16, 19)

        assert palette.success == (88, 185, 138)
        assert palette.warning == (230, 168, 75)
        assert palette.danger == (224, 82, 82)

    def test_palette_has_distinct_semantic_surface_colours(self) -> None:
        palette = ApexPalette()

        assert palette.background != palette.surface
        assert palette.surface != palette.surface_elevated
        assert palette.terrain != palette.road
        assert palette.road != palette.runoff

    def test_palette_is_immutable(self) -> None:
        palette = ApexPalette()

        with pytest.raises(FrozenInstanceError):
            palette.accent = (255, 0, 0)

    @pytest.mark.parametrize(
        "invalid_color",
        [
            (256, 0, 0),
            (-1, 0, 0),
            (0, 0),
            (0, 0, 0, 0),
            (1.5, 2, 3),
            (True, 2, 3),
            [1, 2, 3],
            "red",
        ],
    )
    def test_palette_rejects_invalid_rgb_values(
        self,
        invalid_color: object,
    ) -> None:
        with pytest.raises(ValueError):
            ApexPalette(accent=invalid_color)


class TestApexTypography:
    def test_default_typography_has_expected_hierarchy(self) -> None:
        typography = ApexTypography()

        assert typography.interface_family == "Segoe UI"
        assert typography.monospace_family == "Cascadia Code"

        assert typography.display_size > typography.heading_size
        assert typography.heading_size > typography.subheading_size
        assert typography.subheading_size > typography.body_size
        assert typography.body_size > typography.small_size
        assert typography.small_size > typography.micro_size

    def test_font_family_names_are_normalized(self) -> None:
        typography = ApexTypography(
            interface_family="  Example Sans  ",
            monospace_family="  Example Mono  ",
        )

        assert typography.interface_family == "Example Sans"
        assert typography.monospace_family == "Example Mono"

    @pytest.mark.parametrize(
        "invalid_family",
        [
            "",
            "   ",
            None,
            123,
        ],
    )
    def test_rejects_invalid_font_family(self, invalid_family: object) -> None:
        with pytest.raises(ValueError):
            ApexTypography(interface_family=invalid_family)

    @pytest.mark.parametrize(
        "invalid_size",
        [
            0,
            -1,
            1.5,
            True,
            "14",
        ],
    )
    def test_rejects_invalid_font_size(self, invalid_size: object) -> None:
        with pytest.raises(ValueError):
            ApexTypography(body_size=invalid_size)

    def test_typography_is_immutable(self) -> None:
        typography = ApexTypography()

        with pytest.raises(FrozenInstanceError):
            typography.body_size = 18


class TestApexSpacing:
    def test_default_spacing_follows_consistent_scale(self) -> None:
        spacing = ApexSpacing()

        assert spacing.space_1 < spacing.space_2
        assert spacing.space_2 < spacing.space_3
        assert spacing.space_3 < spacing.space_4
        assert spacing.space_4 < spacing.space_5
        assert spacing.space_5 < spacing.space_6

    @pytest.mark.parametrize(
        "invalid_value",
        [
            0,
            -1,
            1.5,
            True,
            "8",
        ],
    )
    def test_rejects_invalid_spacing_values(self, invalid_value: object) -> None:
        with pytest.raises(ValueError):
            ApexSpacing(space_2=invalid_value)

    def test_spacing_is_immutable(self) -> None:
        spacing = ApexSpacing()

        with pytest.raises(FrozenInstanceError):
            spacing.space_2 = 10


class TestApexTheme:
    def test_default_theme_creates_all_components(self) -> None:
        theme = ApexTheme()

        assert isinstance(theme.palette, ApexPalette)
        assert isinstance(theme.typography, ApexTypography)
        assert isinstance(theme.spacing, ApexSpacing)

    def test_default_themes_do_not_share_component_instances(self) -> None:
        first = ApexTheme()
        second = ApexTheme()

        assert first.palette is not second.palette
        assert first.typography is not second.typography
        assert first.spacing is not second.spacing

    def test_accepts_custom_components(self) -> None:
        palette = ApexPalette(accent=(100, 200, 150))
        typography = ApexTypography(body_size=15)
        spacing = ApexSpacing(space_2=10)

        theme = ApexTheme(
            palette=palette,
            typography=typography,
            spacing=spacing,
        )

        assert theme.palette is palette
        assert theme.typography is typography
        assert theme.spacing is spacing

    @pytest.mark.parametrize(
        ("field_name", "invalid_value"),
        [
            ("palette", None),
            ("typography", None),
            ("spacing", None),
        ],
    )
    def test_rejects_invalid_theme_components(
        self,
        field_name: str,
        invalid_value: object,
    ) -> None:
        with pytest.raises(TypeError):
            ApexTheme(**{field_name: invalid_value})

    def test_theme_is_immutable(self) -> None:
        theme = ApexTheme()

        with pytest.raises(FrozenInstanceError):
            theme.palette = ApexPalette()
