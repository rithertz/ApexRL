# ApexRL — Ray-Based Sensor System Design

**Status:** Measurement subsystem implemented; visualization consumes the measurement results.  
**Implementation:** `src/apexrl/sensors/`  
**Tests:** `tests/sensors/`

## 1. Purpose
The sensor measures distances from a vehicle-mounted ray fan to the two track boundaries. It provides geometric inputs for a future Gymnasium observation. It is stateless and does not own vehicle dynamics, progress, reward, observations or termination.

## 2. Architecture
- `ray_intersection.py`: finite ray/segment geometry.
- `ray_sensor_config.py`: immutable validated configuration.
- `ray_sensor_models.py`: immutable `RayHit` and `RangeReading`.
- `ray_sensor.py`: ray construction, boundary traversal and nearest-hit orchestration.

The package depends on track geometry and immutable vehicle state, not Pygame, Gymnasium, SB3 or the stateful Vehicle wrapper.

## 3. Coordinates and Origin
World +X right, +Y up, positive angles counterclockwise; angles in radians. For vehicle pose ((x,y,	heta)) and longitudinal sensor offset (o):
[
O=(x+ocos	heta, y+osin	heta)
]
Positive offset is forward along heading. Lateral mounting offsets, multiple mounts and body occlusion are out of initial scope.

## 4. Ray Layout and Configuration
Default relative angles are [-90°, -60°, -30°, 0°, +30°, +60°, +90°]. Exactly one forward ray at zero is required. Custom order is preserved. Default maximum range is 30 m; tolerance is (10^{-9}) m. Values are configurable subject to validation.

## 5. Measurement Contract
`RaySensor.measure(track, vehicle_state)` returns a tuple of immutable readings in configured order. Each reading includes relative angle, world origin, unit direction, distance, hit flag and optional hit details (exact point, boundary, segment index and distance).

Hit at maximum range is still a hit. No-hit reports max range and no hit metadata; consumers must use the hit boolean rather than infer from distance.

## 6. Intersection Policy
Every ray checks every segment of both boundary loops, including closing segments. The nearest valid forward intersection within range wins. Exact distance ties use deterministic boundary/segment ordering. Parallel and collinear cases have explicit handling; no slope-intercept shortcut is used. See `SENSOR_ALGORITHM.md`.

## 7. Complexity
For K rays and N total boundary segments, reference work is O(KN). This is appropriate for current small circuits. Add acceleration only after profiling.

## 8. Visualization Contract
`draw_sensor_rays()` consumes supplied readings. Hit endpoints use exact `hit_details.point`; no-hit endpoints use origin + direction × distance. It marks hit points and origins and respects origin offsets. It never recomputes intersections.

## 9. Gymnasium Contract
The future environment normalizes readings, fixes observation order/dtype/bounds, combines sensor values with state/progress, and defines reward/termination. The sensor does not classify on-track status.

## 10. Non-Goals
No image observations, noise/dropout/latency, dynamic obstacles/opponents, body occlusion, surface semantics, reward shaping, route planning, GPU acceleration or spatial index in the initial sensor.
