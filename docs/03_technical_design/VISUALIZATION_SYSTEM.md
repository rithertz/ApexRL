# ApexRL — Simulator Visualization System

**Status:** Camera and read-only drawing primitives implemented; interactive simulator application pending.  
**Implementation:** `src/apexrl/visualization/`  
**Tests:** `tests/visualization/`

## 1. Purpose
The visualization package maps simulation-world data into Pygame drawing operations. It is a read-only observer: it must not advance physics, control an agent, recalculate sensor intersections or mutate simulation models. Render cadence must not affect fixed-step physics.

## 2. Architecture
- `camera.py`: immutable `Camera` world/screen transformations.
- `drawing.py`: immutable styles and drawing functions.
- `__init__.py`: public exports.
- `projection_debugger.py`: separate standalone projection diagnostic application, not the simulator UI.

## 3. Camera and Coordinates
World +X is right and +Y is up; screen +X is right and +Y is down. `Camera.from_track()` derives bounds from actual left/right boundary vertices, adds a proportional world margin and fits the world into a viewport while preserving aspect ratio.

Uniform scale:
[
s=minleft(rac{W_v-2p}{W_w},rac{H_v-2p}{H_w}ight)
]
The rendered world is centred/letterboxed. `world_to_screen()` returns floating-point coordinates; drawing functions round when passing points to Pygame. `screen_to_world()` performs the inverse mapping.

## 4. Track Drawing
`draw_track(surface, track, camera, style)` draws road area, inner infield, left/right boundaries and dashed centreline from supplied geometry. `TrackStyle` configures colours, widths and dash/gap dimensions.

## 5. Vehicle and Trajectory
`draw_vehicle()` draws a heading-oriented polygon, outline and front marker. Its dimensions are visual world-unit dimensions, not collision geometry. `draw_trajectory()` draws supplied position history; empty history is a no-op and a single point is marked. `VehicleStyle` controls body and trajectory appearance.

## 6. Pure Pursuit Diagnostics
`PurePursuitController.compute_lookahead_target()` exposes the exact steering target. `draw_pure_pursuit_diagnostics()` draws the connection and target marker. Renderer must not compute a second target.

## 7. Sensor Rays
`draw_sensor_rays(surface, readings, camera, style)` consumes `RangeReading` values:
- Hit endpoint is exact `reading.hit_details.point`.
- No-hit endpoint is `origin + direction * distance`.
- Hit/no-hit rays have distinct styles.
- Hit points and unique sensor origins are marked.
- Configured sensor origin offset is respected.

No intersection is recomputed in visualization. This keeps displayed diagnostics consistent with measurements available to the future policy.

## 8. Styles and Testing
Styles are immutable dataclasses validating RGB colors, dimensions and line widths. Drawing functions validate Pygame surfaces and model inputs. Tests draw to off-screen surfaces and do not require an interactive display.

## 9. Timing Contract
The future application loop must separate fixed-step simulation scheduling from rendering. The simulation loop calls `RacingSimulator.step()`; renderer reads the latest snapshot/diagnostics. Repeated or skipped render frames must not change physics. Trajectory history belongs to application/presentation state.

## 10. Remaining Work
Implemented: camera, track/vehicle/trajectory drawing, Pure Pursuit diagnostics and sensor-ray rendering.

Not implemented: main interactive application/event loop, keyboard control, pause/reset, speed and track selection, telemetry/episode panel, live classical-agent display and trained-policy playback. These should compose existing primitives without moving physics or policy logic into the renderer.
