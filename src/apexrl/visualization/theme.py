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
    """Semantic colour palette for the Apex Performance Lab interface.

    Colours are expressed as RGB tuples so they remain independent
    of any particular rendering framework.
    """

    # Application surfaces
    background: Color = (15, 19, 25)
    surface: Color = (23, 29, 37)
    surface_elevated: Color = (31, 39, 48)
    border: Color = (53, 64, 76)

    # Text hierarchy
    text_primary: Color = (235, 241, 246)
    text_secondary: Color = (164, 177, 190)
    text_muted: Color = (111, 126, 140)

    # Brand and interaction
    accent: Color = (35, 197, 211)
    accent_hover: Color = (75, 218, 228)
    success: Color = (67, 190, 132)
    warning: Color = (241, 180, 74)
    danger: Color = (235, 85, 91)

    # Racing environment
    terrain: Color = (25, 39, 34)
    road: Color = (48, 56, 65)
    road_boundary: Color = (185, 197, 207)
    centerline: Color = (112, 126, 139)

    # Vehicle and diagnostics
    vehicle: Color = (35, 197, 211)
    vehicle_outline: Color = (225, 240, 245)
    trajectory: Color = (92, 205, 170)
    pursuit_target: Color = (241, 180, 74)
    pursuit_connection: Color = (244, 205, 125)
    sensor_hit: Color = (67, 190, 132)
    sensor_clear: Color = (241, 180, 74)
    sensor_origin: Color = (235, 241, 246)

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
    """Typography hierarchy used throughout the application."""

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
