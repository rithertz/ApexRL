# ApexRL — Ray Sensor Measurement Algorithm

**Status:** Implemented in `src/apexrl/sensors/ray_sensor.py`; regression coverage in `tests/sensors/test_ray_sensor.py`  
**Implementation target:** \`src/apexrl/sensors/\`  
**Related design:** \`SENSOR_SYSTEM_DESIGN.md\`

## 1. Measurement pipeline

For a call to \`RaySensor.measure(track, vehicle_state)\`:

1. Validate the input types and finite vehicle pose.
2. Calculate the sensor origin from vehicle position, heading and configured longitudinal offset.
3. For each configured relative angle, calculate its world-space angle.
4. Construct the unit ray direction.
5. Intersect the ray with every segment of the left and right track boundaries.
6. Keep valid intersections in front of the origin and within maximum range.
7. Select the nearest valid hit using deterministic tie-breaking.
8. Construct one immutable range reading.
9. Return readings in the exact configured angle order.

No state is retained between measurements.

## 2. Ray construction

Given vehicle pose \((x,y,\theta)\), longitudinal sensor offset \(o\), and relative ray angle \(\alpha_i\):

\[
O = (x + o\cos\theta,\ y + o\sin\theta)
\]

\[
\phi_i = \theta + \alpha_i
\]

\[
d_i = (\cos\phi_i,\ \sin\phi_i)
\]

The ray is \(R_i(t)=O+td_i\), where \(t\) is measured in metres because \(d_i\) is a unit vector.

Do not transform to screen coordinates. Do not round angles or directions.

## 3. Ray/segment intersection

Let:
- \(O\): ray origin.
- \(d\): unit ray direction.
- \(A\): boundary segment start.
- \(B\): boundary segment end.
- \(e=B-A\).

The intersection equation is:

\[
O + td = A + ue
\]

Using the 2D cross product:

\[
t = \frac{(A-O)\times e}{d\times e}
\]

\[
u = \frac{(A-O)\times d}{d\times e}
\]

For a non-parallel pair, accept the intersection if:
- \(t \geq -\varepsilon\).
- \(0 \leq u \leq 1\), allowing only tolerance-sized endpoint error.
- \(t \leq R_{max}+\varepsilon\).

Clamp tolerance-sized negative \(t\) to zero and tolerance-sized endpoint excursions in \(u\) to \([0,1]\). Reject intersections genuinely behind the origin, outside the segment, or beyond maximum range.

The hit point is calculated from the ray:

\[
H=O+td
\]

The reported distance is \(t\), clamped to \([0,R_{max}]\) only for tolerance-sized endpoint excursions.

## 4. Parallel and collinear cases

Parallel classification uses a floating-point roundoff threshold scaled by segment length, not the geometric distance tolerance. This prevents a shallow segment that crosses the ray from being incorrectly treated as collinear merely because both endpoints lie within the distance tolerance. Opposite signed endpoint offsets identify a crossing and force the parametric intersection solution.

For parallel lines:
- If the perpendicular distance from the segment to the ray line exceeds tolerance, there is no intersection.
- If they are collinear, project both segment endpoints onto the unit ray:

\[
t_A=(A-O)\cdot d,\quad t_B=(B-O)\cdot d
\]

The segment overlaps the ray's forward half-line when its projected interval intersects \([0,R_{max}]\).

The nearest overlap distance is:

\[
t_{hit}=\max(0,\min(t_A,t_B))
\]

provided the overlap interval is non-empty and its nearest point is within maximum range. If the ray origin lies on the segment, the result is zero.

This avoids division by a near-zero denominator and gives deterministic behaviour for a ray that runs along a boundary.

## 5. Nearest hit selection

Collect valid hits from all segments of both boundaries.

Select by:
1. Smallest distance along the ray.
2. Boundary order: left before right only when computed distances are exactly equal.
3. Lowest segment index within the selected boundary.

The secondary rules exist only to make diagnostics reproducible at shared vertices or coincident boundary geometry. A farther hit must never replace a nearer hit merely because the distance difference is within the geometric tolerance.

If two hits are within tolerance of the same shared vertex, they are physically equivalent. Returning either adjacent segment's identity is acceptable only if the tie-break is deterministic.

## 6. No-hit result

If no valid intersection exists in \([0,R_{max}]\):
- \`hit=False\`.
- \`distance=R_max\`.
- \`hit_details=None\`.

A valid hit at exactly \(R_{max}\) has \`hit=True\`. The boolean must not be inferred from the distance alone.

## 7. Boundary traversal

For each boundary tuple \(P_0,\ldots,P_{n-1}\), traverse segments:

\[
(P_i,\ P_{(i+1)\bmod n})
\]

This includes the closing segment. Never assume the boundary repeats its first vertex at the end.

The sensor should inspect both left and right boundaries for every ray. It must not assume that a ray angled left can only hit the left boundary: at corners or unusual poses, either boundary may be the nearest valid intersection.

## 8. Robustness invariants

For every returned reading:
- Distance is finite.
- \(0 \leq distance \leq R_{max}\).
- Direction has unit magnitude within floating-point tolerance.
- A hit has finite hit coordinates and a valid boundary/segment identity.
- A no-hit reading has no hit point or boundary identity.
- Readings follow the configured angle order.

For identical inputs, output must be deterministic.

## 9. Complexity

With \(K\) rays and \(N\) total boundary segments, the reference algorithm performs \(K \times N\) segment tests: \(O(KN)\).

Keep this simple baseline until measured profiling demonstrates that it is a bottleneck. If acceleration is later introduced, compare its results against this reference algorithm in tests.
