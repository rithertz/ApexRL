"""Tests for application configuration validation."""

from dataclasses import FrozenInstanceError

import pytest

from apexrl.application.config import ApplicationConfig, TimingConfig


def test_application_config_defaults() -> None:
    config = ApplicationConfig()

    assert config.title == "ApexRL | Apex Performance Lab"
    assert config.window_width == 1440
    assert config.window_height == 900
    assert config.render_fps == 60
    assert isinstance(config.timing, TimingConfig)


def test_application_config_custom_values() -> None:
    timing = TimingConfig(
        max_frame_delta=0.2,
        max_catch_up_steps=5,
    )

    config = ApplicationConfig(
        title="ApexRL Test",
        window_width=1280,
        window_height=720,
        render_fps=90,
        timing=timing,
    )

    assert config.title == "ApexRL Test"
    assert config.window_width == 1280
    assert config.window_height == 720
    assert config.render_fps == 90
    assert config.timing is timing


@pytest.mark.parametrize(
    "field,value",
    [
        ("window_width", 0),
        ("window_width", -1),
        ("window_width", 1.5),
        ("window_width", True),
        ("window_height", 0),
        ("window_height", -1),
        ("window_height", False),
        ("render_fps", 0),
        ("render_fps", -1),
        ("render_fps", 60.5),
        ("render_fps", True),
    ],
)
def test_application_config_rejects_invalid_integers(
    field: str,
    value: object,
) -> None:
    with pytest.raises(ValueError):
        ApplicationConfig(**{field: value})


@pytest.mark.parametrize(
    "title",
    ["", " ", "\t\n"],
)
def test_application_config_rejects_blank_title(title: str) -> None:
    with pytest.raises(ValueError):
        ApplicationConfig(title=title)


def test_application_config_strips_title_whitespace() -> None:
    config = ApplicationConfig(title="  ApexRL  ")

    assert config.title == "ApexRL"


def test_application_config_rejects_invalid_timing_type() -> None:
    with pytest.raises(TypeError):
        ApplicationConfig(timing=None)  # type: ignore[arg-type]


def test_application_config_is_immutable() -> None:
    config = ApplicationConfig()

    with pytest.raises(FrozenInstanceError):
        config.render_fps = 120  # type: ignore[misc]


def test_timing_config_defaults() -> None:
    config = TimingConfig()

    assert config.max_frame_delta == 0.25
    assert config.max_catch_up_steps == 8


@pytest.mark.parametrize(
    "value",
    [0.0, -0.1, float("inf"), float("-inf"), float("nan"), True],
)
def test_timing_config_rejects_invalid_frame_delta(value: object) -> None:
    with pytest.raises(ValueError):
        TimingConfig(max_frame_delta=value)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "value",
    [0, -1, 1.5, True],
)
def test_timing_config_rejects_invalid_catch_up_limit(value: object) -> None:
    with pytest.raises(ValueError):
        TimingConfig(max_catch_up_steps=value)  # type: ignore[arg-type]


def test_timing_config_is_immutable() -> None:
    config = TimingConfig()

    with pytest.raises(FrozenInstanceError):
        config.max_catch_up_steps = 4  # type: ignore[misc]
