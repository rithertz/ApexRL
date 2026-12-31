"""Pygame application shell for interactive ApexRL sessions."""

import pygame

from apexrl.application.config import ApplicationConfig
from apexrl.application.input import KeyboardInput
from apexrl.application.session import ApplicationSession
from apexrl.application.state import ApplicationStatus, CameraMode, DrivingMode
from apexrl.track.geometry import Point2D
from apexrl.vehicle.dynamics import VehicleControl
from apexrl.visualization.camera_rig import CameraRig
from apexrl.visualization.hud import HUDRenderer
from apexrl.visualization.renderer import SimulationRenderer


class PygameApplication:
    """Own the Pygame window and presentation layer for an application session.

    Construction creates ordinary Python objects only. Pygame initialization,
    display creation and clock creation are deferred until _initialize().
    """

    def __init__(
        self,
        session: ApplicationSession,
        config: ApplicationConfig | None = None,
    ) -> None:
        if not isinstance(session, ApplicationSession):
            raise TypeError("session must be an ApplicationSession instance.")

        if config is None:
            config = ApplicationConfig()
        elif not isinstance(config, ApplicationConfig):
            raise TypeError("config must be an ApplicationConfig instance or None.")

        self._session = session
        self._config = config

        self._keyboard = KeyboardInput()
        self._camera_rig = CameraRig(
            session.track,
            viewport=(
                0,
                0,
                config.window_width,
                config.window_height,
            ),
        )
        self._simulation_renderer = SimulationRenderer()
        self._hud_renderer = HUDRenderer()

        self._show_sensor_rays = True
        self._show_trajectory = True
        self._show_pursuit_diagnostics = True
        self._exit_requested = False

        self._screen: pygame.Surface | None = None
        self._clock: pygame.time.Clock | None = None
        self._initialized = False

        # Camera transition state.
        self._camera_transition_duration = 0.4
        self._camera_transition_elapsed = 0.0
        self._camera_transition_start = None

        # The camera currently presented to the renderer.
        self._current_camera = self._camera_rig.get_camera()

    @property
    def session(self) -> ApplicationSession:
        """Return the session coordinated by this application."""
        return self._session

    @property
    def config(self) -> ApplicationConfig:
        """Return the immutable application configuration."""
        return self._config

    @property
    def initialized(self) -> bool:
        """Return whether the Pygame application is initialized."""
        return self._initialized

    def _initialize(self) -> None:
        """Initialize Pygame and create the application display.

        If any startup operation fails, all partially initialized Pygame
        resources are released before the original exception is re-raised.
        """
        if self._initialized:
            raise RuntimeError("Pygame application is already initialized.")

        try:
            pygame.init()

            self._screen = pygame.display.set_mode(
                (
                    self._config.window_width,
                    self._config.window_height,
                ),
                pygame.RESIZABLE,
            )
            pygame.display.set_caption(self._config.title)
            if self._config.start_maximized:
                from pygame._sdl2 import Window

                window = Window.from_display_module()
                window.maximize()
            self._clock = pygame.time.Clock()

            self._initialized = True

        except BaseException:
            self._shutdown()
            raise

    def _shutdown(self) -> None:
        """Release Pygame resources safely; repeated calls are harmless."""
        try:
            pygame.quit()
        finally:
            self._screen = None
            self._clock = None
            self._initialized = False

    def _handle_resize(self, event: pygame.event.Event) -> None:
        """Update the display and camera viewport after window resizing."""
        if event.type != pygame.VIDEORESIZE:
            raise ValueError("event must be a VIDEORESIZE event.")

        width = max(event.w, 1)
        height = max(event.h, 1)

        self._screen = pygame.display.set_mode(
            (width, height),
            pygame.RESIZABLE,
        )

        self._camera_rig.set_viewport((0, 0, width, height))

        # Existing Camera instances use the previous viewport dimensions.
        # Cancel the transition and rebuild the active view for the new size.
        self._camera_transition_start = None
        self._camera_transition_elapsed = 0.0
        self._current_camera = self._get_mode_camera()

    def _handle_events(self) -> bool:
        """Process queued Pygame events.

        Returns:
            False when the application should exit; otherwise True.
        """
        if not self._initialized:
            raise RuntimeError("Pygame application must be initialized before handling events.")

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False

                self._handle_keydown(event)

            elif event.type == pygame.MOUSEWHEEL:
                self._handle_mouse_wheel(event)
            elif event.type == pygame.VIDEORESIZE:
                self._handle_resize(event)

        return True

    def _get_mode_camera(self):
        """Build the camera corresponding to the active camera mode."""
        if self._session.camera_mode is CameraMode.OVERVIEW:
            return self._camera_rig.get_camera()

        if self._camera_rig.follow_position is None:
            snapshot = self._session.latest_snapshot

            self._camera_rig.update_follow(
                Point2D(
                    snapshot.vehicle_state.x,
                    snapshot.vehicle_state.y,
                ),
                snapshot.vehicle_state.heading,
                0.0,
            )

        return self._camera_rig.get_follow_camera()

    def _get_render_camera(self):
        """Return the current camera, including any active transition."""
        target_camera = self._get_mode_camera()

        if self._camera_transition_start is None:
            self._current_camera = target_camera
            return target_camera

        progress = min(
            self._camera_transition_elapsed / self._camera_transition_duration,
            1.0,
        )

        # Smoothstep easing: 3t² - 2t³.
        eased_progress = progress * progress * (3.0 - 2.0 * progress)

        camera = self._camera_rig.interpolate_cameras(
            self._camera_transition_start,
            target_camera,
            eased_progress,
        )

        self._current_camera = camera

        if progress >= 1.0:
            self._camera_transition_start = None
            self._camera_transition_elapsed = 0.0

        return camera

    def _start_camera_transition(self) -> None:
        """Begin a transition from the currently displayed camera."""
        self._camera_transition_start = self._current_camera
        self._camera_transition_elapsed = 0.0

    def _handle_keydown(self, event: pygame.event.Event) -> None:
        """Handle one discrete keyboard event."""
        if event.type != pygame.KEYDOWN:
            raise ValueError("event must be a KEYDOWN event.")

        key = event.key

        if key == pygame.K_SPACE:
            if self._session.status is ApplicationStatus.RUNNING:
                self._session.pause()
            elif self._session.status is ApplicationStatus.PAUSED:
                self._session.resume()

        elif key == pygame.K_r:
            self._session.reset()
            self._camera_rig.reset()

            self._camera_transition_start = None
            self._camera_transition_elapsed = 0.0
            self._current_camera = self._camera_rig.get_camera()

        elif key == pygame.K_TAB:
            if self._session.driving_mode is DrivingMode.MANUAL:
                try:
                    self._session.set_driving_mode(DrivingMode.CLASSICAL)
                except RuntimeError:
                    # A classical controller is optional. If none is
                    # configured, leave the current mode unchanged.
                    pass
            else:
                self._session.set_driving_mode(DrivingMode.MANUAL)

        elif key == pygame.K_c:
            if self._session.camera_mode is CameraMode.OVERVIEW:
                self._session.set_camera_mode(CameraMode.FOLLOW)
            else:
                self._session.set_camera_mode(CameraMode.OVERVIEW)

            self._start_camera_transition()

        elif key == pygame.K_v:
            self._show_sensor_rays = not self._show_sensor_rays

        elif key == pygame.K_t:
            self._show_trajectory = not self._show_trajectory

        elif key == pygame.K_p:
            self._show_pursuit_diagnostics = not self._show_pursuit_diagnostics

    def _handle_mouse_wheel(self, event: pygame.event.Event) -> None:
        """Zoom the active camera independently of the other camera."""
        if event.type != pygame.MOUSEWHEEL:
            raise ValueError("event must be a MOUSEWHEEL event.")

        if event.y == 0:
            return

        factor = 1.1**event.y

        if self._session.camera_mode is CameraMode.OVERVIEW:
            mouse_position = pygame.mouse.get_pos()
            self._camera_rig.zoom_at(mouse_position, factor)
        else:
            self._camera_rig.zoom_follow(factor)

    def _poll_manual_control(self) -> VehicleControl:
        """Translate the current keyboard state using KeyboardInput."""
        if self._session.driving_mode is DrivingMode.CLASSICAL:
            return VehicleControl()

        keys = pygame.key.get_pressed()
        return self._keyboard.get_control(keys)

    def _update(self, frame_delta: float) -> None:
        """Advance the simulation and update camera transition state."""
        if not self._initialized:
            raise RuntimeError("Pygame application must be initialized before updating.")

        manual_control = None

        if self._session.driving_mode is DrivingMode.MANUAL:
            manual_control = self._poll_manual_control()

        self._session.advance_frame(
            frame_delta,
            manual_control=manual_control,
        )

        # Update the smoothed follow camera using the latest vehicle pose.
        if self._session.camera_mode is CameraMode.FOLLOW:
            snapshot = self._session.latest_snapshot

            self._camera_rig.update_follow(
                Point2D(
                    snapshot.vehicle_state.x,
                    snapshot.vehicle_state.y,
                ),
                snapshot.vehicle_state.heading,
                frame_delta,
            )

        # Progress an active camera transition.
        if self._camera_transition_start is not None:
            self._camera_transition_elapsed += frame_delta

    def _render(self, fps: float | None = None) -> None:
        """Render the current simulation snapshot and application HUD."""
        if not self._initialized or self._screen is None:
            raise RuntimeError("Pygame application must be initialized before rendering.")

        snapshot = self._session.latest_snapshot

        camera = self._get_render_camera()

        trajectory = self._session.trajectory_history if self._show_trajectory else ()

        self._screen.fill((12, 16, 24))

        self._simulation_renderer.render(
            self._screen,
            self._session.track,
            snapshot,
            camera,
            trajectory=trajectory,
            pursuit_target=None,
            show_sensor_rays=self._show_sensor_rays,
        )

        self._hud_renderer.render(
            self._screen,
            snapshot,
            self._session.state,
            self._session.track.length,
            fps=fps,
        )

        pygame.display.flip()

    def run(self) -> None:
        """Initialize, run and safely shut down the interactive application."""
        if self._initialized:
            raise RuntimeError("Pygame application is already running.")

        self._exit_requested = False

        try:
            self._initialize()

            while not self._exit_requested:
                assert self._clock is not None

                frame_delta_ms = self._clock.tick(self._config.render_fps)
                frame_delta = frame_delta_ms / 1000.0

                if not self._handle_events():
                    self._exit_requested = True
                    continue

                self._update(frame_delta)
                self._render(fps=self._clock.get_fps())

        finally:
            self._shutdown()
