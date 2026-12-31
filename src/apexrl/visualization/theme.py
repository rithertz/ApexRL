"""Centralized visual design tokens for ApexRL."""

from dataclasses import dataclass, field
from numbers import Integral

Color = tuple[int, int, int]


def _validate_color(value: object, name: str) -> Color:
    """Validate and normalize an RGB colour."""
    if (
        not isinstance(value, tuple)
        or len(value) != 3
        or any(
            isinstance(channel, bool)
            or not isinstance(channel, Integral)
            or not 0 <= channel <= 255
            for channel in value
        )
    ):
        raise ValueError(f"{name} must be an RGB tuple containing three integers in [0, 255].")

    return tuple(int(channel) for channel in value)


def _validate_positive_integer(value: object, name: str) -> int:
    """Validate and normalize a positive integer."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")

    return int(value)


@dataclass(frozen=True, slots=True)
class ApexPalette:
    """Semantic colour palette for the Apex Performance Lab identity.

    Colours are RGB tuples and remain independent of the rendering framework.
    """

    # Application surfaces
    background: Color = (16, 20, 25)  # #101419 - Obsidian
    surface: Color = (27, 34, 41)  # #1B2229 - Graphite
    surface_elevated: Color = (37, 46, 54)  # #252E36
    border: Color = (58, 69, 78)  # #3A454E

    # Text hierarchy
    text_primary: Color = (237, 241, 242)  # #EDF1F2
    text_secondary: Color = (160, 173, 182)  # #A0ADB6
    text_muted: Color = (116, 130, 140)  # #74828C

    # Brand and semantic interaction states
    accent: Color = (34, 199, 201)  # #22C7C9 - Apex Cyan
    accent_hover: Color = (128, 225, 223)  # #80E1DF
    success: Color = (88, 185, 138)  # #58B98A
    warning: Color = (230, 168, 75)  # #E6A84B
    danger: Color = (224, 82, 82)  # #E05252

    # Racing environment
    terrain: Color = (38, 55, 47)  # #26372F
    road: Color = (52, 59, 66)  # #343B42
    road_shoulder: Color = (89, 100, 95)  # #59645F
    runoff: Color = (119, 119, 109)  # #77776D
    road_boundary: Color = (215, 221, 222)  # #D7DDDE
    centerline: Color = (125, 137, 142)  # #7D898E
    road_marking: Color = (231, 232, 226)  # #E7E8E2
    kerb_red: Color = (199, 68, 66)  # #C74442
    kerb_light: Color = (231, 232, 226)  # #E7E8E2

    # Vehicle presentation
    vehicle: Color = (34, 199, 201)  # Apex cyan livery
    vehicle_outline: Color = (237, 241, 242)
    vehicle_secondary: Color = (37, 46, 54)
    vehicle_glass: Color = (20, 31, 39)
    vehicle_tyre: Color = (13, 16, 19)
    vehicle_shadow: Color = (10, 13, 16)

    # Trajectory and diagnostics
    trajectory: Color = (123, 205, 183)
    pursuit_target: Color = (230, 168, 75)
    pursuit_connection: Color = (230, 168, 75)
    sensor_hit: Color = (88, 185, 138)
    sensor_clear: Color = (230, 168, 75)
    sensor_origin: Color = (237, 241, 242)

    def __post_init__(self) -> None:
        """Validate every palette colour."""
        for field_name in self.__dataclass_fields__:
            object.__setattr__(
                self,
                field_name,
                _validate_color(getattr(self, field_name), field_name),
            )


@dataclass(frozen=True, slots=True)
class ApexTypography:
    """Typography hierarchy used throughout the application.

    System font families remain the initial fallback. Bundled font assets
    will be introduced separately after their licences and loading strategy
    have been verified.
    """

    interface_family: str = "Segoe UI"
    monospace_family: str = "Cascadia Code"

    display_size: int = 32
    heading_size: int = 20
    subheading_size: int = 16
    body_size: int = 14
    small_size: int = 12
    micro_size: int = 10

    def __post_init__(self) -> None:
        """Validate font family names and sizes."""
        for field_name in ("interface_family", "monospace_family"):
            value = getattr(self, field_name)

            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string.")

            object.__setattr__(self, field_name, value.strip())

        for field_name in (
            "display_size",
            "heading_size",
            "subheading_size",
            "body_size",
            "small_size",
            "micro_size",
        ):
            object.__setattr__(
                self,
                field_name,
                _validate_positive_integer(
                    getattr(self, field_name),
                    field_name,
                ),
            )


@dataclass(frozen=True, slots=True)
class ApexSpacing:
    """Consistent spacing, corner-radius and border-width tokens."""

    space_1: int = 4
    space_2: int = 8
    space_3: int = 12
    space_4: int = 16
    space_5: int = 24
    space_6: int = 32

    radius_small: int = 4
    radius_medium: int = 8
    radius_large: int = 12

    border_width: int = 1
    divider_width: int = 1

    def __post_init__(self) -> None:
        """Validate all spacing and geometry tokens."""
        for field_name in self.__dataclass_fields__:
            object.__setattr__(
                self,
                field_name,
                _validate_positive_integer(
                    getattr(self, field_name),
                    field_name,
                ),
            )


@dataclass(frozen=True, slots=True)
class ApexTheme:
    """Complete immutable visual theme for the ApexRL application."""

    palette: ApexPalette = field(default_factory=ApexPalette)
    typography: ApexTypography = field(default_factory=ApexTypography)
    spacing: ApexSpacing = field(default_factory=ApexSpacing)

    def __post_init__(self) -> None:
        """Validate the theme's component groups."""
        if not isinstance(self.palette, ApexPalette):
            raise TypeError("palette must be an ApexPalette instance.")

        if not isinstance(self.typography, ApexTypography):
            raise TypeError("typography must be an ApexTypography instance.")

        if not isinstance(self.spacing, ApexSpacing):
            raise TypeError("spacing must be an ApexSpacing instance.")
