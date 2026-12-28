# ApexRL Track System — Test Plan

**Status:** Geometry, projection, containment, progress and oval-preset tests implemented.  
**Specification:** `TRACK_SYSTEM.md`  
**Tests:** `tests/track/`

## 1. Purpose
Verify mathematical correctness, input validation, determinism and geometric edge-case robustness. Track tests remain headless and independent of Pygame/RL frameworks.

## 2. Implemented Coverage
Current suite covers geometry primitives/polygon classification; track construction and boundaries; projection/candidates; progress reset, forward/reverse, seam, ambiguity and rejection; drivable-area containment; oval preset construction and validation.

A test-plan item is not proof that a future feature is implemented.

## 3. Geometry
Verify vector arithmetic, dot/cross products, magnitudes, normals, normalization, non-finite rejection, closest-point projection, polygon signed area/classification, and segment intersection policies including endpoints/collinearity.

## 4. Track Construction and Boundaries
Verify CCW implicit closure, invalid point counts/repeated edges/winding/area/coordinates, positive width, segment/cumulative lengths, left/right offset orientation, straight widths, corner joins, miter limits, boundary winding and self-intersection rejection. Geometry must remain immutable.

## 5. Projection
Verify segment interior/endpoints, segment index/parameter, along-track distance, signed lateral offset, closing segment, seam, candidate ordering and deterministic ties. Close parallel candidates must remain available for stateful resolution.

## 6. Progress
Verify initialization/reset, signed forward/reverse motion, stationary deadband, seam crossings, lap index, close-section continuity, ambiguous elapsed-time accumulation, rejected sample semantics and independent tracker state.

## 7. Containment
`Track.contains_point()` checks the point against outer and inner boundaries. Verify road points, outside-outer points, inner-infield points, inclusive boundary/tolerance policy, non-mutation and non-axis-aligned geometry.

**Limitation:** this is reference-point containment, not full vehicle footprint/collision detection.

## 8. Oval Preset
Verify defaults, valid minimum point count, positive finite axes/width, deterministic construction, CCW winding, valid boundaries and distinct valid axis ratios.

## 9. Future Checkpoint/Generation Tests
When implemented, test checkpoint order/direction/repeated gate handling and seeded procedural generation, geometry validity, curvature/spacing constraints, bounded retries and deterministic failure reporting.

## 10. Numerical and Integration Checks
Where useful, test translation/rotation invariance, scaling, boundary symmetry, finite outputs, vehicle projection, progress around oval, simulator termination, sensor use of boundaries, reset coherence and renderer non-mutation.

## 11. Acceptance
The implemented subsystem is accepted when unit tests, Ruff and full suite pass; invalid geometry is rejected deterministically; accepted boundaries are valid; and seam/close-section projection-progress cases are covered. Checkpoints and procedural generation remain future work.
