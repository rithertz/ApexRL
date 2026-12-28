# ApexRL — Ray-Based Sensor System Design

**Status:** Approved implementation specification  
**Target package:** \`src/apexrl/sensors/\`  
**Related systems:** Track geometry, vehicle state, visualization, future Gymnasium environment  
**Units:** Metres and radians

## 1. Purpose

The sensor subsystem provides a simulated vehicle with range measurements to the boundaries of its racing circuit.

The initial sensor is a configurable fan of 2D rays. Each ray begins at a vehicle-relative sensor origin, travels in a specified direction, and reports the distance to the nearest intersected track-boundary segment within a finite range.

The subsystem must be:
- Deterministic and independent of rendering frame rate.
- Usable in headless simulation and RL training.
- Independent of Pygame, Gymnasium, Stable-Baselines3, rewards and vehicle dynamics.
- Testable using small hand-authored tracks and analytic geometry.
- Reusable by a visual debugger and the future environment.

This is a geometric range sensor, not a camera, lidar point cloud, collision system or complete vehicle-localisation system.

## 2. Architectural boundaries

The sensor subsystem consumes:
- A validated immutable \`Track\`.
- An immutable vehicle state exposing world position and heading.
- An immutable sensor configuration.

It produces immutable range readings.

It must not:
- Advance or modify vehicle state.
- Modify track geometry.
- Apply steering, throttle or braking.
- Decide whether the vehicle is on-track.
- Calculate progress, rewards, episode termination or lap completion.
- Depend on Pygame, NumPy, Gymnasium or Stable-Baselines3.

The environment will later compose the sensor readings with track-relative progress and vehicle state to build the agent observation. The sensor must not own that observation contract.

## 3. Coordinate conventions

Use the established ApexRL world convention:
- +X points right.
- +Y points up.
- Heading zero points along +X.
- Positive angles rotate counterclockwise.
- All angles are radians.
- Distances are metres.

The vehicle position \`(x, y)\` is the rear-axle midpoint. Heading is the vehicle's world-space orientation.

For a ray with relative angle \`alpha\` and vehicle heading \`theta\`:

\[
\phi = \theta + \alpha
\]

\[
d = (\cos\phi,\ \sin\phi)
\]

The ray direction is a unit vector. A point at distance \`t\` from the ray origin is:

\[
R(t) = O + td,\quad t \geq 0
\]

Positive relative angles point to the vehicle's left; negative angles point to its right.

## 4. Boundary geometry as the sensing target

The validated \`Track\` already exposes two closed polygonal boundary loops:
- \`left_boundary\`
- \`right_boundary\`

The initial range sensor measures against the line segments of both loops. It does not measure the centreline, the vehicle's own outline, other vehicles or obstacles.

Each boundary is treated as a sequence of finite segments, including the closing segment from the final vertex back to the first.

The sensor should iterate over both boundaries and select the nearest valid ray/segment intersection. A boundary's name is retained in the hit result for diagnostics; it does not change the measured distance.

The track's existing geometry is the single source of truth. Do not independently reconstruct or offset boundaries inside the sensor package.

## 5. Sensor origin and mounting

The initial sensor origin is the vehicle reference position (rear-axle midpoint), with an optional configurable longitudinal offset along the vehicle heading.

For offset \(o\):

\[
O = (x + o\cos\theta,\ y + o\sin\theta)
\]

The default offset is **0 metres**. This keeps the initial sensor geometry aligned with the existing vehicle state definition and avoids inventing vehicle body dimensions that the current dynamics model does not contain.

A positive offset places the sensor forward of the rear axle; a negative offset places it behind. Lateral mounting offsets, multiple sensor mounts and vehicle-body occlusion are out of initial scope.

The sensor origin is a mathematical point. The sensor does not compensate measurements for vehicle width or body shape.

## 6. Ray layout

The initial default configuration uses seven rays spanning a 180-degree forward-facing fan:

| Ray index | Relative angle |
|---:|---:|
| 0 | -90° |
| 1 | -60° |
| 2 | -30° |
| 3 | 0° |
| 4 | +30° |
| 5 | +60° |
| 6 | +90° |

Angles are stored in radians and ordered from the vehicle's right to its left. Index 3 is the forward-facing ray.

This is a deliberately small, interpretable baseline. Seven rays provide forward, diagonal and side awareness without making the first observation unnecessarily large. The configuration must permit a different angle tuple later, but the initial project experiments should keep the default fixed so comparisons remain controlled.

The configuration must:
- Contain at least one ray.
- Contain only finite angles.
- Reject duplicate angles.
- Preserve the caller's angle order.
- Include exactly one forward ray at zero radians for the initial driving observation contract.
- Reject angles outside the supported interval \([-\pi,\pi]\).

A future experiment may compare sensor layouts, but that is not part of the first implementation.

## 7. Maximum range and no-hit semantics

The initial maximum range is **30 metres**.

For each ray:
- If one or more boundary intersections occur at distance \(t\) in the inclusive interval \([0, R_{max}]\), report the smallest such distance and \`hit=True\`.
- If no boundary is intersected within range, report \`distance=R_{max}\` and \`hit=False\`.
- A no-hit result has no hit point, boundary side or segment index.

A hit exactly at maximum range counts as a hit. This distinction is useful for debugging and avoids confusing "wall at the range limit" with "no wall detected".

The distance is always finite and in \([0,R_{max}]\). A no-hit reading is not represented by infinity, NaN, \`None\` as the distance, or a negative sentinel.

The future RL observation may use the distance divided by maximum range, yielding a value in \([0,1]\). That normalisation belongs to the environment/observation layer, not the sensor result.

## 8. Ray intersection contract

Each ray is intersected with every segment of both track boundaries.

For ray \(O + td\) and segment \(A + u(B-A)\), solve:

\[
O + td = A + u(B-A)
\]

with:
- \(t \geq 0\), distance along the unit ray.
- \(u \in [0,1]\), position on the finite boundary segment.

A valid intersection must satisfy both constraints, subject to the configured numerical tolerance. The sensor reports the smallest nonnegative \(t\) not exceeding maximum range.

Parallel non-collinear ray/segment pairs do not intersect. Collinear pairs require explicit handling:
- If the ray origin lies on the segment, report a zero-distance hit.
- Otherwise, if the segment overlaps the forward ray, use the nearest nonnegative point of the overlap.
- If the overlap is entirely behind the ray origin, there is no hit.

Shared boundary vertices may be encountered by two adjacent segments. They represent one physical hit: select the same nearest distance deterministically. Duplicate geometric hits must not create multiple readings.

The implementation must not use slope-intercept equations; vertical and horizontal segments are ordinary cases.

## 9. Numerical tolerance

Use a small positive distance tolerance in metres to handle floating-point comparisons in ray/segment intersection.

The tolerance must be:
- Finite and strictly positive.
- Configurable through the sensor configuration.
- Applied consistently to parallel/collinear classification and endpoint inclusion.
- Small relative to the simulator's metre-scale geometry.

The first implementation should use a default of \(10^{-9}\) metres, matching the existing track geometry tolerance. This is a numerical robustness parameter, not a physical sensor resolution.

Do not round reported distances to this tolerance. Return the computed floating-point distance.

## 10. Public API direction

The intended public types are:

- \`RaySensorConfig\`: immutable sensor configuration.
- \`RayHit\`: immutable diagnostic description of one successful boundary intersection.
- \`RangeReading\`: immutable result for one configured ray.
- \`RaySensor\`: stateless measurement interface.

Conceptual usage:

\`\`\`python
sensor = RaySensor(config=RaySensorConfig())
readings = sensor.measure(track, vehicle_state)
\`\`\`

The returned readings preserve configured ray order. Each reading contains:
- Relative angle.
- World-space ray origin.
- World-space unit direction.
- Measured distance.
- Whether a boundary was hit.
- Optional hit details.

The hit details should include:
- World-space hit point.
- Boundary identity (\`left\` or \`right\`).
- Boundary segment index.
- Distance along the ray.

A no-hit reading has no hit details. Avoid storing redundant values that can disagree; if a \`RayHit\` stores distance and point, validate their consistency where practical.

The sensor object is stateless. Repeated calls with the same track, vehicle state and configuration must produce equivalent results.

## 11. Error handling

- Wrong track or vehicle-state object types: \`TypeError\`.
- Invalid configuration values: \`ValueError\`.
- Non-finite vehicle pose values: reject before intersection.
- A malformed or unusable track should already have been rejected by \`Track\`; the sensor should not attempt to repair it.
- Empty boundary loops or impossible internal geometry indicate a violated Track contract and should raise a clear error rather than silently return all no-hit readings.

The sensor must not mutate its inputs on either success or failure.

## 12. Performance expectations

The initial track sizes are small hand-designed polygonal circuits. A straightforward implementation that tests each ray against every segment of both boundaries is preferred over a spatial acceleration structure.

For \(N\) total boundary segments and \(K\) rays, the straightforward cost is \(O(KN)\). With seven rays and a modest number of track vertices, this is expected to be inexpensive relative to the simulation.

Do not add a spatial index, vectorisation dependency or caching before profiling demonstrates a need. A future generated-track workload can motivate acceleration without changing the public measurement contract.

## 13. Integration policy

The sensor returns physical distances only. The future Gymnasium environment is responsible for:
- Ordering and normalising readings for the observation space.
- Combining readings with speed, steering, track-relative progress and other state.
- Defining observation-space bounds.
- Choosing reward and termination rules.

The sensor may be called once per physics step. Rendering may draw the same ray origins, directions, endpoints and hit points, but visualisation must consume sensor results rather than duplicate the intersection algorithm.

## 14. Explicit non-goals

The initial sensor does not include:
- Camera or image observations.
- Lidar noise, dropout, quantisation or latency.
- Dynamic obstacles or opponent detection.
- Vehicle-body occlusion or sensor collision geometry.
- Multiple sensor mounting locations.
- Surface classification, colour or semantic labels.
- Sensor-driven off-track termination.
- Reward shaping or route planning.
- GPU acceleration or spatial indexing.

These are possible extensions, not requirements for the first working racing environment.
