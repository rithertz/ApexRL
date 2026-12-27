# ApexRL Track System — Test Plan

**Document:** `docs/03_technical_design/TRACK_TEST_PLAN.md`
**Status:** Initial verification plan
**Related specification:** `TRACK_SYSTEM.md`

---

## 1. Purpose

This document defines the expected verification coverage for the ApexRL track system. Tests should validate mathematical correctness, input validation, deterministic behaviour, and robustness around geometric edge cases.

Tests must be headless. No test in this plan should require opening a Pygame window.

## 2. Test organisation

```text
tests/track/
    test_track_config.py
    test_geometry.py
    test_track.py
    test_projection.py
    test_progress.py
    test_checkpoints.py
    test_generation.py
```

Create each test file when its corresponding implementation exists. Do not add placeholder tests for unimplemented APIs.

## 3. Configuration tests

Verify:

- Default track width is positive and finite.
- Zero, negative, NaN and infinite width are rejected.
- Invalid tolerance and miter-limit values are rejected.
- Frozen configuration cannot be mutated.
- Configuration values are preserved exactly.

## 4. Geometry primitive tests

### 4.1 Point/vector operations

Verify:

- Addition and subtraction.
- Scalar multiplication.
- Dot product and cross product.
- Squared magnitude, magnitude and distance.
- Left and right normals are perpendicular to the input direction.
- Normalised vectors have unit length within tolerance.
- Zero-vector normalisation is rejected.
- Non-finite coordinates are rejected.

### 4.2 Closest point on segment

Use a segment from A=(0,0) to B=(10,0). Verify:

- A query before A clamps to A.
- A query after B clamps to B.
- A query above the midpoint projects to (5,0).
- The returned parameter is within [0,1].
- A degenerate segment is handled according to the documented function contract.
- Projection distance is correct.

### 4.3 Polygon and segment geometry

Verify:

- CCW polygon has positive signed area.
- Clockwise polygon has negative signed area.
- Collinear polygon has near-zero area.
- Proper segment crossing is detected.
- Parallel non-collinear segments are not classified as intersecting.
- Collinear overlapping segments are classified consistently.
- Shared endpoints are handled according to the documented intersection policy.

## 5. Track construction tests

Verify:

- A valid CCW closed centreline is accepted.
- The first point is not required to be repeated at the end.
- Fewer than three points are rejected.
- Repeated consecutive points are rejected.
- Non-finite coordinates are rejected.
- Clockwise input is rejected by the initial constructor.
- Zero-area loops are rejected.
- Track width must be positive and finite.
- Total length includes the closing segment.
- Segment lengths and cumulative lengths are correct.

## 6. Boundary tests

Use simple geometries with analytically predictable offsets.

Verify:

- For a CCW horizontal segment, the left boundary is on the positive-Y side.
- Left and right boundary offsets are symmetric around the centreline.
- Nominal width is correct on straight sections.
- Miter joins work on ordinary corners.
- Acute corners respect the configured miter limit.
- Fallback joins do not create unbounded spikes.
- Boundary polygons have valid winding.
- Self-intersecting or collapsed boundaries are rejected.
- Boundary validation does not silently mutate centreline points.

## 7. Projection tests

Verify:

- Projection onto a straight segment.
- Projection at either segment endpoint.
- Projection at an interior point.
- Correct along-track distance.
- Correct signed lateral offset.
- Projection near the closing segment.
- Projection exactly at the start/finish seam.
- Equal or near-equal candidates are represented or resolved according to the API contract.
- A position near two track sections does not cause temporal progress to jump arbitrarily.

## 8. Progress and lap tracking tests

Verify:

- Initialisation from a valid vehicle position.
- Forward progress increases.
- Stationary position does not create progress.
- Reverse movement is represented correctly.
- Start/finish wrap is handled.
- One forward lap increments the lap count exactly once.
- Small numerical jitter around the seam does not increment multiple laps.
- Implausible projection jumps are rejected or handled according to the documented policy.
- Reset clears temporal history and lap count.
- Two progress trackers maintain independent state.

## 9. Checkpoint tests

Verify:

- Checkpoints preserve their configured order.
- A checkpoint is passed only in its intended direction.
- Passing a later checkpoint early is not accepted.
- A checkpoint is not repeatedly counted while the vehicle remains on its gate.
- Reset returns the expected next checkpoint.
- Start/finish and checkpoint progression agree on lap completion.

## 10. Procedural generation tests

Verify:

- Same seed and same configuration produce identical track geometry.
- Different seeds can produce different valid tracks.
- Generated centreline is closed implicitly and has no duplicate terminal point.
- Segment lengths satisfy constraints.
- Curvature and spacing constraints are respected.
- Centreline does not self-intersect.
- Derived boundaries are valid.
- Invalid generated candidates are rejected and do not leak into the result.
- Generation failure is bounded and reported clearly rather than looping indefinitely.

## 11. Numerical and property-based checks

Where practical, add parametrised tests for:

- Translation invariance of distances and projection.
- Rotation invariance of distances and dot products.
- Scaling behaviour of distances.
- Normal vectors remaining perpendicular to tangents.
- Boundary symmetry around the centreline.
- Finite outputs for all accepted finite inputs.

Property-based testing may be added later, but the initial suite should not require another dependency.

## 12. Integration tests

After individual components pass, verify:

- Vehicle position can be projected onto a track.
- Lateral offset has the expected sign on both sides.
- A vehicle travelling along a simple oval produces monotonic forward progress.
- Boundary queries can be consumed by the future ray sensor.
- Track reset and vehicle reset can be coordinated by the future Gymnasium environment.

## 13. Acceptance criteria

The track subsystem is ready for integration when:

1. All unit tests pass.
2. Ruff formatting and lint checks pass.
3. No geometry module imports Pygame or RL libraries.
4. Track construction rejects invalid geometry deterministically.
5. Boundary generation produces valid, non-self-intersecting road geometry for all accepted test tracks.
6. Projection and progress tests cover the start/finish seam and close track sections.
7. Procedural generation, once implemented, is reproducible from saved seeds and configuration.
8. The full repository test suite continues to pass.
