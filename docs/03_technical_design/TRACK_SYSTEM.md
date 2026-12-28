# ApexRL Track System — Technical Specification

**Status:** Track construction, boundaries, geometry, projection, progress, containment and oval preset are implemented. Checkpoints and procedural generation remain future work.  
**Implementation:** `src/apexrl/track/`  
**Tests:** `tests/track/`

## 1. Purpose and Architectural Principles
The track system represents a closed racing circuit and supplies validated geometry to vehicle simulation, progress tracking and sensing. It is independent of Pygame, rendering cadence, Gymnasium, Stable-Baselines3 and vehicle dynamics.

Responsibilities are separated:
- Geometry primitives implement deterministic stateless calculations.
- `Track` owns immutable centreline and derived boundary geometry.
- Projection maps a point to one or more centreline candidates.
- `ProgressTracker` resolves route position over time.
- Presets create reusable hand-designed circuits.
- Future generators create seeded track variations.
- Visualization consumes geometry but does not belong in this package.

## 2. Coordinate and Winding Convention
World +X points right; +Y points up; angles are radians; positive angle is counterclockwise. Centreline is counterclockwise (CCW). Positive lateral offset is left of the directed segment. The centreline is implicitly closed: do not repeat the first point at the end.

## 3. Track Representation
`Track.from_centerline(points, width=..., name=...)` constructs a validated immutable circuit. Track stores centreline, left/right boundaries, segment lengths, cumulative lengths, total length, width, identity and configuration.

Construction rejects invalid point counts, repeated consecutive vertices, invalid winding/area, degenerate edges, self-intersections and invalid derived boundaries. The closing segment from last point to first is part of the geometry and length.

The initial implementation uses constant full track width. Variable-width tracks are out of scope.

## 4. Boundary Geometry
For a CCW centreline, left boundary is the inner boundary and right boundary is the outer boundary. Offset construction handles joins and configured miter limits; boundary validation rejects collapsed or invalid polygons. Left/right boundary vertex counts need not match because bevel joins can add vertices.

## 5. Geometry and Containment
Geometry primitives include point/vector operations, closest-point projection, polygon classification and segment intersection utilities. `Track.contains_point(point, tolerance=None)` classifies the point against the outer right boundary and inner left boundary. Boundary and tolerance-near points count as drivable.

**Important:** containment is point-based. It currently checks the vehicle reference point, not its complete footprint or collision geometry.

## 6. Stateless Projection
`Track.project(position)` returns the nearest centreline projection. `Track.project_candidates(position)` preserves alternative candidates ordered by geometric distance.

A projection reports segment index, segment parameter, projected point, along-track distance, signed lateral offset, Euclidean distance and segment heading. Along-track distance is wrapped into [0,L). Positive lateral offset means left of travel direction; negative means right.

Projection is geometric and stateless. On close parallel sections the nearest candidate may not be the temporally correct route location.

## 7. Stateful Progress
`ProgressTracker` consumes candidates over time and uses movement prediction, plausibility gates and ambiguity detection. It maintains wrapped distance, signed unwrapped total progress, signed geometric lap index, accepted progress delta, direction and status.

Ambiguous attempts preserve accepted progress but accumulate elapsed time. Rejected attempts preserve accepted progress and do not accumulate attempted time. See `PROGRESS_TRACKER_DESIGN.md` and `PROGRESS_TRACKER_ALGORITHM.md`.

The lap index is not a race completion rule. Checkpoint order, valid lap direction and race completion remain separate future responsibilities.

## 8. Oval Preset
`create_oval_track()` creates a reusable ellipse-like circuit sampled counterclockwise. Defaults are semi-major axis 45 m, semi-minor axis 25 m, width 10 m and 32 centreline points. Parameters are validated and the result is built through the standard Track constructor.

The preset is a deterministic hand-designed baseline, not a procedural track generator.

## 9. Current Package Structure
```text
src/apexrl/track/
    geometry.py
    track.py
    track_config.py
    projection.py
    progress.py
    progress_config.py
    progress_tracker.py
    presets.py
```
Exact exports are defined by package `__init__.py`. Tests are in `tests/track/`.

## 10. Future Work
Not implemented:
- Ordered checkpoint gates and race-level lap validation.
- Procedural centreline generation.
- Seeded track distributions and train/validation/test separation.
- Variable-width tracks.
- Vehicle footprint/collision geometry.
- Stateful progress overlays in the diagnostic debugger.

These features must be added with explicit contracts and tests; the presence of roadmap items does not imply implementation.
