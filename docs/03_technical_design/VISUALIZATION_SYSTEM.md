# ApexRL — Visualization and Interactive Application System

**Status:** Camera, camera rig, theme, drawing primitives, renderer, HUD, headless application session and interactive Pygame application implemented.  
**Implementation:** `src/apexrl/visualization/`, `src/apexrl/application/`, `scripts/run_interactive.py`  
**Tests:** `tests/visualization/`, `tests/application/`

## 1. Purpose and Boundaries

The visualization package maps simulation-world data into Pygame drawing operations. It is a read-only observer: it must not advance physics, control an agent, recalculate sensor intersections or mutate simulation models. Render cadence must not affect fixed-step physics.

The application package coordinates lifecycle, input selection, fixed-step scheduling and simulator advancement without moving those responsibilities into rendering code. The Pygame application owns the desktop window, event loop and presentation.

## 2. Architecture

- `camera.py`: immutable `Camera` world/screen transformations, rotation and off-centre screen anchor.
- `camera_rig.py`: stateful overview/follow framing, smoothing, independent zoom, camera interpolation and viewport management.
- `theme.py`: immutable `ApexPalette`, `ApexTypography`, `ApexSpacing` and `ApexTheme` semantic design tokens.
- `drawing.py`: immutable drawing styles and low-level drawing functions.
- `renderer.py`: `SimulationRenderer`, composing drawing primitives for a simulation snapshot.
- `hud.py`: `HUDRenderer`, drawing telemetry and application status.
- `projection_debugger.py`: separate standalone projection diagnostic application.
- `application/config.py`: validated application and timing configuration.
- `application/state.py`: application lifecycle, driving mode and camera mode state.
- `application/timing.py`: fixed-step wall-time scheduling and timing diagnostics.
- `application/input.py`: stateless keyboard-state translation into normalized `VehicleControl` commands.
- `application/session.py`: headless orchestration of scheduler, simulator, controller selection, snapshots and bounded trajectory history.
- `application/pygame_app.py`: Pygame lifecycle, event handling, input polling, camera presentation and rendering.
- `scripts/run_interactive.py`: desktop entry point that constructs the oval simulator, classical agent, session and Pygame application.

Ownership flow:

`PygameApplication → ApplicationSession → FixedStepScheduler + RacingSimulator`

The session owns simulation advancement and returns snapshots. The Pygame application obtains snapshots and asks the renderers to draw them. The renderer does not own or call the simulator.

## 3. Camera and Coordinates

World +X is right and +Y is up; screen +X is right and +Y is down. `Camera.from_track()` derives bounds from actual left/right boundary vertices, adds a proportional world margin and fits the world into a viewport while preserving aspect ratio.

Uniform scale for the unrotated world bounds:

[
s=\min\left(\frac{W_v-2p}{W_w},\frac{H_v-2p}{H_w}\right)
]

The rendered world is centred/letterboxed. `world_to_screen()` returns floating-point coordinates; drawing functions round when passing points to Pygame. `screen_to_world()` performs the inverse mapping.

The camera can rotate around its world-space centre. An optional screen-space target anchor maps that centre to a location other than the viewport centre. Defaults preserve the original unrotated, centred camera behaviour.

### CameraRig

`CameraRig` maintains independent overview and follow states:
- Overview framing fits the complete track.
- Follow framing tracks a supplied vehicle position and heading.
- Position and heading use time-based exponential smoothing.
- Follow orientation aligns the vehicle's forward direction with screen-up.
- The vehicle is anchored horizontally at viewport centre and vertically at a configurable fraction of viewport height (default 0.58), leaving more visible road ahead.
- Overview and follow zoom values are independent and bounded.
- Overview zoom can preserve the world point under the mouse cursor.
- Camera interpolation blends centre and screen anchor linearly, world bounds logarithmically and rotation along the shortest angular path.
- Viewport updates preserve rig state; reset restores the initial overview framing and zooms.

The follow camera is initialized from the current vehicle pose when first selected. The Pygame layer updates it from the latest snapshot. The camera rig itself does not process events or render pixels.

**Audit note:** the camera's scale calculation is based on its unrotated world bounds. A rotated, non-square follow view may therefore need a rotation-aware fit calculation to guarantee that all rotated bounds remain inside the viewport. This is a known candidate for a focused follow-camera framing test and correction; current desktop behaviour has been manually checked on the oval preset.

## 4. Theme

`ApexTheme` groups immutable semantic tokens:
- `ApexPalette`: RGB colours for surfaces, text, brand accents, road, vehicle and diagnostics.
- `ApexTypography`: interface/display/monospace font families and text sizes.
- `ApexSpacing`: spacing, radius and border dimensions.

Components accept a theme rather than defining unrelated colour choices.

## 5. Track Drawing

`draw_track(surface, track, camera, style)` draws road area, inner infield, left/right boundaries and dashed centreline from supplied geometry. `TrackStyle` configures colours, widths and dash/gap dimensions.

## 6. Vehicle and Trajectory

`draw_vehicle()` draws a heading-oriented polygon, outline and front marker. Its dimensions are visual world-unit dimensions, not collision geometry. `draw_trajectory()` draws supplied position history; empty history is a no-op and a single point is marked. `VehicleStyle` controls body and trajectory appearance.

Trajectory history is collected by `ApplicationSession` in a bounded deque and exposed as an immutable tuple. The low-level drawing functions and renderer do not retain history.

## 7. Pure Pursuit Diagnostics

`PurePursuitController.compute_lookahead_target()` exposes the exact steering target. `draw_pure_pursuit_diagnostics()` draws the connection and target marker. The renderer consumes a supplied target and must not compute a second target.

The interactive application currently does not supply a pursuit target to the renderer; the P-key visibility flag is retained for diagnostics integration, but live target drawing is not yet wired into the desktop loop. This is a known presentation gap.

## 8. Sensor Rays

`draw_sensor_rays(surface, readings, camera, style)` consumes `RangeReading` values:
- Hit endpoint is exact `reading.hit_details.point`.
- No-hit endpoint is `origin + direction * distance`.
- Hit/no-hit rays have distinct styles.
- Hit points and unique sensor origins are marked.
- Configured sensor origin offset is respected.

No intersection is recomputed in visualization. This keeps displayed diagnostics consistent with measurements available to the policy.

## 9. SimulationRenderer

`SimulationRenderer` composes existing drawing primitives. It accepts a Pygame surface, track, immutable `SimulationSnapshot`, camera and optional presentation diagnostics such as trajectory history and Pure Pursuit target. Sensor-ray visibility can be configured.

The draw order is:
1. Track.
2. Trajectory.
3. Sensor rays.
4. Pure Pursuit target diagnostics.
5. Vehicle.

The vehicle is drawn last so it remains visually prominent. The renderer does not advance the simulator, process input, own trajectory history or select/compute agent actions.

## 10. HUD and Telemetry

`HUDRenderer` draws a compact telemetry panel using the shared theme and cached Pygame fonts. It presents:
- Vehicle speed in km/h.
- Lap/progress bar based on along-track distance divided by track length.
- Elapsed simulation time.
- Simulation step count.
- Driving mode and camera mode.
- Application/simulation lifecycle status.
- Optional measured render FPS.

Status display distinguishes application termination from simulation off-track termination. The HUD is a presentation component; it does not control lifecycle transitions or change simulation state.

## 11. Application Configuration and State

`ApplicationConfig` provides a title, initial window dimensions, maximized-startup flag, render FPS and nested `TimingConfig`. Timing configuration defines maximum accepted wall-frame delta and maximum physics catch-up steps per rendered frame.

`ApplicationState` models:
- Lifecycle: running, paused or terminated.
- Driving mode: manual or classical.
- Camera mode: overview or follow.

Lifecycle transitions are validated; terminated is a final state. State transitions do not themselves pause or advance the simulator.

## 12. Fixed-Step Scheduler and Session

`FixedStepScheduler` converts wall-frame delta into a count of due fixed-duration physics steps. `FrameTiming` reports accepted and discarded wall time, scheduled simulation time, dropped physics steps/time, remaining accumulator, interpolation alpha and pause state.

The scheduler clamps unusually large frame deltas, limits catch-up work, accounts for dropped whole physics steps and clears accumulated time while paused. It never calls `RacingSimulator.step()`.

`ApplicationSession` owns the scheduler and coordinates the simulator:
- Manual input is sampled once per rendered frame and reused for all physics steps scheduled in that frame.
- Classical control is recomputed before each physics step using the latest vehicle state.
- The latest immutable snapshot and bounded trajectory are retained.
- Pause/resume/reset and driving-mode changes are explicit state operations.
- Reset synchronizes simulator, scheduler accumulator, trajectory and frame diagnostics.
- Mode changes preserve vehicle state, progress and simulation time.
- A terminated simulation is not advanced further; a reset can start a new episode unless the application lifecycle itself is terminated.

A `SessionFrame` distinguishes scheduled physics steps from steps actually executed when an episode terminates partway through a frame.

## 13. Keyboard and Desktop Controls

`KeyboardInput.get_control(keys)` accepts a keyboard-state object supporting integer-key indexing (normally `pygame.key.get_pressed()`) and returns a `VehicleControl`:
- W or Up Arrow: full throttle.
- S or Down Arrow: full brake.
- A or Left Arrow: full left steering (`+1`).
- D or Right Arrow: full right steering (`-1`).
- Opposing left/right inputs cancel to neutral steering.
- No relevant key produces a neutral value for that control axis.

The interactive application handles discrete events separately from continuous keyboard polling:

| Input | Action |
|---|---|
| Space | Pause / resume |
| R | Reset simulation and overview camera |
| Tab | Manual / classical driving |
| C | Overview / follow camera |
| V | Toggle sensor rays |
| T | Toggle trajectory |
| P | Toggle pursuit diagnostics (target rendering is not yet wired) |
| Mouse wheel | Zoom active camera |
| Esc / window close | Exit application |

The desktop launcher is `python scripts/run_interactive.py`. The window starts maximized by default and is resizable.

## 14. Pygame Lifecycle and Main Loop

Constructing `PygameApplication` creates ordinary Python objects only; Pygame initialization and display creation are deferred until `run()` calls `_initialize()`.

The application initializes Pygame, creates a resizable display, sets the title, optionally maximizes the window and creates a clock. Startup failures trigger cleanup and re-raise the original exception. `_shutdown()` is idempotent and clears display/clock references while calling `pygame.quit()`.

Each loop iteration:
1. Tick the configured render FPS cap and obtain frame delta.
2. Process quit, keyboard, mouse-wheel and resize events.
3. Poll continuous manual keyboard state when manual mode is active.
4. Advance the session once using the frame delta.
5. Update follow-camera state and camera-transition elapsed time.
6. Render the latest snapshot, trajectory, sensor rays and HUD.
7. Flip the display.

The session scheduler is the only physics scheduler. Rendering cadence does not directly determine the number of physics steps.

**Platform/robustness follow-ups:** maximized startup currently uses `pygame._sdl2.Window.from_display_module()`, which emits a deprecation warning in the current Pygame-ce environment. The desktop application has been manually exercised on Windows, but resize handling currently targets `VIDEORESIZE`; platform-specific window-size event variants should be verified. Very small resize dimensions can also conflict with the camera's minimum usable viewport enforced by padding. These are tracked hardening items, not claims of failed normal desktop operation.

## 15. Testing and Known Follow-ups

Automated tests cover camera transforms, camera rig smoothing/zoom/interpolation, application configuration/state/timing, session lifecycle and scheduling, and Pygame event/render/lifecycle behaviour. Pygame application tests use a headless SDL driver.

The latest reported local full suite after interactive application integration was **1,261 passed**. GitHub Actions CI completed successfully for the `develop` head at the documentation baseline. This confirms automated checks passed, but does not replace cross-platform interactive testing.

Known follow-ups:
- Replace or isolate the deprecated maximize-window API.
- Handle and test platform-appropriate resize events and small/minimized viewport states.
- Make rotated camera fitting account for transformed extents.
- Wire the Pure Pursuit target into the interactive renderer or remove the unused toggle until it is available.
- Consider transactional exception safety for simulator steps (documented in the simulator design).
- Add broader manual/classical repeatability and track-variation tests.

These follow-ups should preserve the boundary between deterministic simulation, application orchestration and read-only rendering.
