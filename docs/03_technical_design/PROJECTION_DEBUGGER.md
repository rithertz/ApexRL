
# Projection Debugger

## Purpose

The Projection Debugger is an interactive development tool for inspecting
ApexRL centreline projection behaviour.

It visualises the relationship between a world-space query position and
its geometric projections onto the track centreline.

It is not part of the RL observation pipeline or vehicle dynamics.

## Architecture

- DebugCamera: maps world-space coordinates into a dedicated viewport.
- ProjectionDebugRenderer: renders track geometry and projection diagnostics.
- ProjectionDebugger: handles input, debug position and application loop.
- Track.project_candidates(): supplies sorted projection candidates.
- Track.project(): supplies the nearest geometric projection.

## Coordinate conventions

- World X increases right.
- World Y increases up.
- World coordinates are measured in metres.
- Screen X increases right.
- Screen Y increases down.
- Camera scaling preserves world aspect ratio.

## Visual elements

| Element | Meaning |
|---|---|
| Blue | Debug vehicle position |
| Green | Nearest centreline projection |
| Purple | Alternative segment projections |
| Yellow | Selected centreline segment |
| Red | Euclidean separation vector |
| Grey | Centreline and reference vertices |
| White | Track boundaries |

## Candidate display

The debugger displays the two nearest alternative candidates by default.

The C key toggles alternative projections.

The A key switches between the nearest alternatives and all alternatives.

The nearest projection is always displayed independently.

## Controls

| Key | Action |
|---|---|
| WASD | Move debug vehicle |
| Shift | Increase movement speed |
| R | Reset debug vehicle |
| C | Toggle alternatives |
| A | Show all candidates |
| H | Toggle controls |
| Esc | Exit |

## Important limitations

- The debug point is not a simulated vehicle.
- No vehicle dynamics are applied.
- Projection is stateless.
- The nearest geometric projection is not necessarily the correct
  temporally consistent racing progress.
- Candidate distance gaps are diagnostic indicators, not definitive
  ambiguity classifications.
- The debugger uses a deterministic demonstration track.

## Future extensions

- Configurable track selection.
- Mouse-based vehicle placement.
- Projection seam and corner test scenarios.
- Stateful progress tracker visualisation.
- Vehicle heading and sensor visualisation.
