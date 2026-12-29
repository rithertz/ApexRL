# ApexRL — Simulator Visualization System

**Status:** Camera, camera rig, theme, drawing primitives, composed renderer and HUD implemented; interactive simulator application pending.  
**Implementation:** `src/apexrl/visualization/`  
**Tests:** `tests/visualization/`

## 1. Purpose

The visualization package maps simulation-world data into Pygame drawing operations. It is a read-only observer: it must not advance physics, control an agent, recalculate sensor intersections or mutate simulation models. Render cadence must not affect fixed-step physics.

The application foundation also contains configuration, lifecycle state and a fixed-step scheduler. These are deliberately separate from the rendering layer and from the simulator itself.

## 2. Architecture

- `camera.py`: immutable `Camera` world/screen transformations.
- `camera_rig.py`: stateful overview/follow framing, zoom and viewport management; returns `Camera` values for rendering.
- `theme.py`: immutable `ApexPalette`, `ApexTypography`, `ApexSpacing` and `ApexTheme` semantic design tokens.
- `drawing.py`: immutable drawing styles and low-level drawing functions.
- `renderer.py`: `SimulationRenderer`, which composes drawing primitives for a simulation snapshot.
- `hud.py`: `HUDRenderer`, which draws telemetry and application status.
- `projection_debugger.py`: separate standalone projection diagnostic application, not the simulator UI.
- `application/config.py`: validated application and timing configuration.
- `application/state.py`: application lifecycle, driving mode and camera mode state.
- `application/timing.py`: fixed-step wall-time scheduling and timing diagnostics.
- `application/input.py`: stateless keyboard-state translation into normalized `VehicleControl` commands.

The renderer and HUD do not own the simulator, input state, application event loop or trajectory-history collection. `KeyboardInput` translates a supplied current keyboard state but does not poll Pygame, process events or decide application modes.

## 3. Camera and Coordinates

World +X is right and +Y is up; screen +X is right and +Y is down. `Camera.from_track()` derives bounds from actual left/right boundary vertices, adds a proportional world margin and fits the world into a viewport while preserving aspect ratio.

Uniform scale:

\[
s=\min\left(\frac{W_v-2p}{W_w},\frac{H_v-2p}{H_w}\right)
\]

The rendered world is centred/letterboxed. `world_to_screen()` returns floating-point coordinates; drawing functions round when passing points to Pygame. `screen_to_world()` performs the inverse mapping.

### CameraRig

`CameraRig` manages camera presentation without changing the immutable `Camera` contract:
- Overview framing fits the complete track.
- Follow framing is produced around a supplied focus position.
- Zoom is constrained by configured limits.
- Cursor-centred overview zoom preserves the world point under the cursor.
- Viewport resize updates the camera viewport while retaining the rig's framing state.
- `get_camera(focus=...)` can produce a follow view without mutating the overview centre.
- `zoom_at()` operates on overview camera state; it is not a follow-camera zoom operation.

CameraRig does not process Pygame events or render pixels. Input/event handling belongs to the future application layer.

## 4. Theme

`ApexTheme` groups immutable semantic tokens:
- `ApexPalette`: RGB colours for surfaces, text, brand accents, road, vehicle and diagnostics.
- `ApexTypography`: interface/display/monospace font families and text sizes.
- `ApexSpacing`: spacing, radius and border dimensions.

The default theme uses a dark graphite interface with a restrained cyan/teal accent and distinct success, warning and danger colours. Components accept a theme rather than defining unrelated colour choices.

## 5. Track Drawing

`draw_track(surface, track, camera, style)` draws road area, inner infield, left/right boundaries and dashed centreline from supplied geometry. `TrackStyle` configures colours, widths and dash/gap dimensions.

## 6. Vehicle and Trajectory

`draw_vehicle()` draws a heading-oriented polygon, outline and front marker. Its dimensions are visual world-unit dimensions, not collision geometry. `draw_trajectory()` draws supplied position history; empty history is a no-op and a single point is marked. `VehicleStyle` controls body and trajectory appearance.

Trajectory history is supplied by the application/presentation layer; it is not retained by the low-level drawing functions or renderer.

## 7. Pure Pursuit Diagnostics

`PurePursuitController.compute_lookahead_target()` exposes the exact steering target. `draw_pure_pursuit_diagnostics()` draws the connection and target marker. The renderer consumes the supplied target and must not compute a second target.

## 8. Sensor Rays

`draw_sensor_rays(surface, readings, camera, style)` consumes `RangeReading` values:
- Hit endpoint is exact `reading.hit_details.point`.
- No-hit endpoint is `origin + direction * distance`.
- Hit/no-hit rays have distinct styles.
- Hit points and unique sensor origins are marked.
- Configured sensor origin offset is respected.

No intersection is recomputed in visualization. This keeps displayed diagnostics consistent with measurements available to the future policy.

## 9. SimulationRenderer

`SimulationRenderer` composes the existing drawing primitives. It accepts a Pygame surface, track, immutable `SimulationSnapshot`, camera and optional presentation diagnostics such as trajectory history and Pure Pursuit target. Sensor-ray visibility can be configured.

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

Status display distinguishes application termination from a simulation off-track termination: application termination is shown as `TERMINATED`, a terminated snapshot is shown as `OFF TRACK`, paused application state is shown as `PAUSED`, otherwise `RUNNING`. Application termination takes precedence if both application and simulation are terminated.

The HUD is a presentation component. It does not control lifecycle transitions or change simulation state.

## 11. Application Configuration, State and Timing

### Configuration

`ApplicationConfig` provides validated window/application settings and a nested `TimingConfig`. Timing configuration defines a maximum accepted wall-frame delta and a maximum number of physics catch-up steps per rendered frame.

### Application state

`ApplicationState` models:
- Lifecycle: running, paused or terminated.
- Driving mode: manual or classical.
- Camera mode: overview or follow.

Lifecycle transitions are validated; terminated is a final state. State transitions do not themselves pause or advance the simulator.

### Fixed-step scheduler

`FixedStepScheduler` converts wall-frame delta into a count of due fixed-duration physics steps. `FrameTiming` reports accepted and discarded wall time, scheduled simulation time, dropped physics steps/time, remaining accumulator, interpolation alpha and pause state.

The scheduler:
- Clamps unusually large wall-frame deltas.
- Limits catch-up work per rendered frame.
- Explicitly accounts for dropped whole physics steps rather than silently accumulating an unbounded backlog.
- Retains the fractional accumulator remainder for interpolation.
- Clears accumulated time while paused.
- Does not call `RacingSimulator.step()` or advance simulation time.

The future application runner must execute the returned number of steps. This separation keeps scheduling policy testable and prevents the scheduler from becoming a second simulation owner.

## 12. Keyboard Input Translation

`KeyboardInput.get_control(keys)` accepts a keyboard-state object supporting integer-key indexing (normally the value returned by `pygame.key.get_pressed()`) and returns a `VehicleControl`:
- W or Up Arrow: full throttle.
- S or Down Arrow: full brake.
- A or Left Arrow: full left steering (`+1`).
- D or Right Arrow: full right steering (`-1`).
- Opposing left/right inputs cancel to neutral steering.
- No relevant key produces a neutral value for that control axis.

The translator is stateless and does not poll the keyboard itself. It is intentionally independent of window/event handling and simulator advancement. The application loop is responsible for polling the keyboard and selecting manual versus classical control based on `ApplicationState.driving_mode`.

## 13. Timing and Ownership Contract

The intended application data flow is:

`Pygame events and keyboard polling → application state and control selection (including `KeyboardInput` in manual mode) → FixedStepScheduler → scheduled `RacingSimulator.step()` calls → `SimulationSnapshot` → `SimulationRenderer` + `HUDRenderer` → display`

For each rendered frame, the runner will:
1. Process events and update application state/input.
2. Ask the scheduler how many fixed physics steps are due.
3. Execute those steps against the simulator when not paused/terminated.
4. Collect presentation diagnostics such as trajectory history and the current Pure Pursuit target.
5. Obtain the appropriate camera from CameraRig.
6. Render the latest snapshot and HUD.
7. Present the completed frame.

The exact runner/session API is still to be implemented. The scheduler and renderers must not be coupled directly.

## 14. Styles and Testing

Styles and theme tokens are immutable dataclasses validating RGB colours and relevant dimensions. Drawing functions validate Pygame surfaces and model inputs. Renderer and HUD tests draw to off-screen surfaces and do not require an interactive display.

The visualization/application foundation has been exercised as part of the full automated suite; commit `92aedde` reports **1,053 passing tests**, including keyboard-input mapping and HUD lifecycle/validation coverage.

## 15. Remaining Work

Implemented:
- Camera and CameraRig.
- Apex semantic theme.
- Track, vehicle, trajectory, Pure Pursuit diagnostic and sensor-ray drawing.
- Composed SimulationRenderer.
- HUDRenderer and telemetry.
- Application/timing configuration and lifecycle/mode state.
- Fixed-step wall-time scheduler with pause and overload accounting.

Not implemented:
- Main interactive Pygame application/window and event loop.
- Application runner/session orchestration.
- Wiring of pause/resume/reset and camera controls to actual input events.
- Live manual/classical driving demonstration and complete application integration.
- Gymnasium environment and trained-policy playback.

These should compose existing components without moving physics, policy logic or state mutation into the renderer.
