# ApexRL — Ray Sensor Test Plan

**Status:** Measurement orchestration and headless regression tests implemented; visualization integration implemented.  
**Targets:** `src/apexrl/sensors/`, `tests/sensors/`, `src/apexrl/visualization/drawing.py`

## 1. Principles
Geometry tests are headless; use deterministic tracks and analytic cases; test intersection separately from Pygame/vehicle dynamics; use approximate floating-point assertions; cover hit/no-hit, both boundary loops and closing segments.

## 2. Configuration
Verify seven default angles, 30 m range, zero longitudinal offset, (10^{-9}) m tolerance, preserved custom order, rejection of empty/duplicate/non-finite/out-of-range angles, exactly one forward ray and invalid range/tolerance values. Verify immutability.

## 3. Ray Construction
Verify heading/relative-angle combinations, counterclockwise positive angles, longitudinal origin offset along heading, zero-offset origin and unit directions. Screen coordinates must not affect sensor angles.

## 4. Analytic Intersections
Cover horizontal/vertical/diagonal crossings; segment endpoints; origin hit; behind/beyond-range segments; exact max-range hit; tolerance boundaries; parallel non-collinear; collinear ahead/containing/behind; degenerate segment policy; near-parallel shallow crossing; reversed endpoint order. Verify true crossing point and distance, not false collinear classification.

## 5. Boundary Measurement
Verify either boundary can be nearest; nearest hit wins; both loops and closing segments are checked; shared vertices are deterministic; no-hit has max range/no metadata; exact max-range hit remains a hit; boundary-origin hit can be zero distance; rays from outside are still geometric measurements.

## 6. Reading Contract
Verify one reading per ray in configured order; finite distance in [0,max_range]; consistent hit metadata; no metadata for no-hit; point = origin + direction × distance within tolerance; valid boundary/segment; immutable results; no input mutation.

## 7. Determinism and Isolation
Identical inputs produce identical readings; instances do not share state; custom configs do not alter defaults; sensor imports do not load Pygame/RL frameworks; no display required; sensor consumes immutable vehicle state rather than owning Vehicle.

## 8. Visualization Regression
`tests/visualization/test_sensor_drawing.py` covers exact hit endpoints, measured no-hit range endpoints, distinct colors, hit-only markers, offset origins, arbitrary ray counts, empty readings, invalid inputs/styles and immutable style configuration. These tests verify faithful drawing, not sensor geometry.

## 9. Future Environment Integration
After Gymnasium exists, verify normalized readings have stable order, dtype and declared bounds; reset updates measurements immediately; fixed-step measurements do not depend on render rate.

## 10. Acceptance
Sensor geometry, measurement and visualization tests, Ruff and full suite must pass; both boundaries and closing segments must be measured; parallel/collinear cases and hit/no-hit semantics must be deterministic; sensor package remains Pygame/RL independent.
