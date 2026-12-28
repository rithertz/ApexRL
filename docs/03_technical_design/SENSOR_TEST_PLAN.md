# ApexRL — Ray Sensor Test Plan

**Status:** Measurement orchestration and headless regression tests implemented; local verification pending  
**Targets:** \`tests/sensors/\`  
**Related specifications:** \`SENSOR_SYSTEM_DESIGN.md\`, \`SENSOR_ALGORITHM.md\`

## 1. Test principles

- All tests are headless.
- Use deterministic hand-authored tracks with analytically predictable boundaries.
- Test the geometry independently from Pygame and vehicle dynamics.
- Use \`pytest.approx\` for floating-point values.
- Test hit and no-hit semantics separately.
- Include horizontal, vertical, diagonal, parallel and collinear cases.
- Test both boundary loops and the closing segment.
- Ensure tests do not depend on random track generation.

## 2. Configuration tests

Verify:
- Default configuration has seven rays at -90°, -60°, -30°, 0°, +30°, +60°, +90°.
- Maximum range defaults to 30 m.
- Sensor longitudinal offset defaults to 0 m.
- Numerical tolerance defaults to \(10^{-9}\) m.
- Custom angle order is preserved.
- Empty angle lists are rejected.
- Duplicate angles are rejected.
- Non-finite angles are rejected.
- Angles outside [-π, π] are rejected.
- A configuration without exactly one zero-angle forward ray is rejected.
- Zero, negative, NaN, infinite and boolean range/tolerance values are rejected.
- Frozen configuration cannot be mutated.

## 3. Ray construction tests

Use vehicle poses with known headings.

Verify:
- Heading zero and relative angle zero produce direction (1, 0).
- Heading zero and +90° produce direction (0, 1).
- Heading zero and -90° produce direction (0, -1).
- A 90° vehicle heading rotates the forward ray to (0, 1).
- Relative positive angles rotate counterclockwise.
- Longitudinal origin offset is applied along vehicle heading.
- Zero offset leaves the origin at the vehicle reference position.
- Directions have unit magnitude.
- Angles are not affected by screen-coordinate conventions.

## 4. Analytic intersection tests

Test the low-level ray/segment intersection helper with exact cases:

- Horizontal segment crossed by a vertical ray.
- Vertical segment crossed by a horizontal ray.
- Diagonal segment.
- Intersection at segment start.
- Intersection at segment end.
- Intersection at ray origin (distance zero).
- Segment entirely behind the ray.
- Segment entirely beyond maximum range.
- Hit exactly at maximum range.
- Hit just inside and just outside the maximum range tolerance.
- Parallel non-collinear segment.
- Parallel collinear segment ahead of the origin.
- Collinear segment containing the origin.
- Collinear segment entirely behind the origin.
- Degenerate segment handling according to the helper's documented contract.
- Near-parallel segments that cross the ray with both endpoints inside the distance tolerance; the true crossing point must be returned.\n- Reversed endpoint order for a shallow crossing.\n- Near-parallel segments on one side of the ray, under the documented tolerant-collinearity policy.

## 5. Track boundary measurement tests

Use the existing square track fixture (20 m by 20 m centreline, 10 m full width) and other valid simple tracks.

Verify:
- A forward ray from a known interior point hits the expected boundary.
- A ray angled toward the left hits the expected nearest boundary.
- A ray angled toward the right hits the expected nearest boundary.
- A ray can hit either boundary regardless of its relative angle.
- The nearest of multiple intersections is selected.
- Both left and right boundaries are checked.
- The closing segment of each boundary is checked.
- Shared-vertex intersections produce deterministic results.
- A ray with no boundary within range returns a no-hit reading.
- A hit exactly at maximum range is distinguished from no-hit.
- Starting on a boundary produces a zero-distance hit.
- A ray starting outside the track is measured geometrically without the sensor pretending to classify on-track status.

## 6. Reading and result contract tests

Verify:
- One reading is returned for each configured angle.
- Reading order matches configuration order exactly.
- Every distance is finite and within [0, max_range].
- Hit readings contain valid hit details.
- No-hit readings use max_range and contain no hit details.
- Hit point equals origin plus direction multiplied by hit distance within tolerance.\n- A reading with a hit point inconsistent with its origin, direction and distance is rejected.
- Boundary identity is either left or right.
- Segment index is valid for the selected boundary.
- Returned reading collections and result objects are immutable.
- The sensor does not mutate the track or vehicle state.

## 7. Determinism and isolation

Verify:
- Repeated measurements with identical inputs are equivalent.
- Two sensor instances do not share mutable state.
- Custom configurations do not affect default instances.
- Sensor imports do not load Pygame, Gymnasium or Stable-Baselines3.
- Sensor tests run without opening a display.
- The sensor does not import or instantiate a Vehicle; it consumes the immutable state type only.

## 8. Integration sequence tests

After the unit tests pass:
- Move a vehicle along a straight section and verify stable forward-facing range readings.
- Drive around a simple square/oval and verify readings change continuously except at genuine geometry transitions.
- Compare ray hit points with the rendered rays in a later visualization debugger.
- Verify a vehicle reset changes the next measurement immediately without stale sensor history.
- Verify fixed-step simulation calls produce the same measurements independent of rendering frame rate.

## 9. Acceptance criteria

The sensor subsystem is ready for environment integration when:
1. All configuration, geometry and measurement tests pass.
2. Ruff formatting and lint checks pass.
3. The full repository test suite passes.
4. Both boundaries and their closing segments are measured.
5. Parallel and collinear cases are handled deterministically.
6. No-hit and maximum-range-hit semantics are unambiguous.
7. The sensor package is independent of Pygame and RL libraries.
8. Public exports and documentation match the implementation.
9. A later visual debugger can draw the exact origins, rays and hit points returned by the sensor.
