# Projection Debugger

## Purpose
The Projection Debugger is a standalone interactive development tool for inspecting centreline projection. It visualizes a world-space query point and its geometric projections onto track centreline segments.

It is distinct from the simulator visualization primitives. It does not advance racing physics and is not part of the RL observation pipeline.

## Architecture
- `DebugCamera`: debugger-specific coordinate mapping.
- `ProjectionDebugRenderer`: track and projection diagnostics.
- `ProjectionDebugger`: input, debug position and application loop.
- `Track.project_candidates()`: sorted geometric candidates.
- `Track.project()`: nearest geometric projection.

The simulator visualization uses `visualization.Camera` and `visualization.drawing`; it does not depend on the debugger's loop.

## Coordinate Conventions
World +X right, +Y up; screen +X right, +Y down; metres and radians internally; aspect ratio preserved.

## Visual Elements
Blue: query point. Green: nearest projection. Purple: alternatives. Yellow: selected segment. Red: separation vector. Grey: centreline/vertices. White: boundaries.

## Candidate Display and Controls
Two nearest alternatives are shown by default. C toggles alternatives; A shows all candidates; H toggles controls; WASD moves query point; Shift increases movement speed; R resets; Esc exits. Nearest projection remains independently visible.

## Limitations
The debug point is not a simulated vehicle. No dynamics are applied. Projection is stateless; nearest geometric projection may not equal temporally consistent progress. Candidate distance gaps are diagnostics, not definitive ambiguity classifications. The debugger uses a deterministic demonstration track.

## Relationship to Simulator Visualization
See `VISUALIZATION_SYSTEM.md` for camera and read-only drawing primitives: track, vehicle, trajectory, Pure Pursuit target and sensor rays. Those primitives do not constitute the main interactive racing application. A dedicated application loop, keyboard control and telemetry remain roadmap work.

## Future Extensions
Configurable tracks, mouse query placement, seam/corner scenarios and stateful progress overlays.
