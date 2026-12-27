# ApexRL Track System — Technical Specification

**Document:** `docs/03_technical_design/TRACK_SYSTEM.md`
**Status:** Living technical specification; geometry, projection, and progress tracking implemented
**Scope:** Track geometry, boundaries, projection, progress, checkpoints and procedural generation
**Units:** Metres and radians

---

## 1. Purpose

The track system defines the road geometry on which the ApexRL vehicle operates. It must support:

- Hand-designed and procedurally generated closed circuits.
- Vehicle containment and off-track detection.
- Track-relative observations for reinforcement learning.
- Centreline projection and continuous progress measurement.
- Ray-based distance sensing against track boundaries.
- Lap and checkpoint validation.
- Deterministic, reproducible track generation.
- Headless simulation and independent visualisation.

The track system must not depend on Pygame, rendering frame rate, a particular RL algorithm, or the vehicle implementation.

## 2. Architectural principles

1. **Single geometric source of truth:** the centreline and track width define the track. Boundaries are derived geometry.
2. **Separation of concerns:** geometric calculations, track data, temporal progress tracking, generation, and rendering are separate responsibilities.
3. **Determinism:** pure geometry functions return the same result for the same inputs. Procedural generation is controlled by an explicit seed.
4. **Explicit units and conventions:** world coordinates are metres, angles are radians, and the mathematical Y-axis points upward.
5. **Fail loudly on invalid geometry:** degenerate segments, non-finite coordinates, invalid loops, and unusable boundaries must not be silently accepted.
6. **Immutable geometry data:** geometry objects exposed by the track should not be mutable by callers.
7. **No hidden simulation time:** track queries are geometric and do not advance with wall-clock time.
8. **Progress is not just nearest-point distance:** temporal progress tracking must handle close parallel sections, self-near circuits, and lap wrapping.

## 3. Coordinate system

ApexRL uses the same world coordinate convention as the vehicle model:

- Positive X points right.
- Positive Y points up.
- Heading zero points along positive X.
- Positive angles rotate counterclockwise.
- Internal angles are radians.
- Linear distances are metres.

Pygame's screen coordinate conversion belongs to the renderer. Track geometry must never store screen pixels.

A 2D point is represented as an immutable pair of finite floating-point coordinates:

\[
P=(x,y)
\]

The preferred implementation type is an immutable `Point2D` value object. Tuple conversion may be provided at API boundaries, but internal algorithms should use one consistent representation.

## 4. Track representation

### 4.1 Centreline

A track centreline is an ordered sequence:

\[
C=[P_0,P_1,\ldots,P_{N-1}]
\]

where \(N \geq 3\). The track is closed implicitly: the final segment connects \(P_{N-1}\) to \(P_0\). The first point must **not** be repeated at the end.

Each consecutive pair defines a segment:

\[
S_i=(P_i,P_{(i+1)\bmod N})
\]

Every segment must have finite endpoints and length greater than the configured minimum segment length. Consecutive duplicate points and zero-length segments are invalid.

The centreline is the authoritative geometry. The track's total length is the sum of all closed-loop segment lengths:

\[
L=\sum_{i=0}^{N-1}\|P_{(i+1)\bmod N}-P_i\|
\]

### 4.2 Track width

The initial simulator uses constant full track width \(W\), where \(W>0\). The nominal half-width is \(h=W/2\).

Variable-width tracks are deliberately excluded from the initial implementation. The data model should not make them impossible in a later version, but the first implementation should not carry unused complexity.

### 4.3 Orientation

Centreline points must have a consistent winding direction. The initial convention is counterclockwise (CCW), which makes the left side of the direction of travel the geometric inside for a simple CCW loop.

Signed polygon area is:

\[
A=\frac{1}{2}\sum_{i=0}^{N-1}(x_i y_{i+1}-x_{i+1}y_i)
\]

with indices wrapping around. A positive signed area indicates CCW orientation. A near-zero area is invalid.

The track constructor should reject clockwise input rather than silently reverse it. Silent reversal could change the intended start direction, checkpoint order, or metadata. A later explicit utility may reverse a track while updating all dependent ordered data.

### 4.4 Track identity and metadata

A track may carry a stable identifier, display name, source type (hand-designed or generated), and generation metadata/seed. Metadata must not affect geometry calculations.

## 5. Boundary geometry

The boundaries are derived by offsetting the centreline by half the track width.

For a directed segment from \(P_i\) to \(P_{i+1}\), define its unit tangent:

\[
\hat d_i=\frac{P_{i+1}-P_i}{\|P_{i+1}-P_i\|}
\]

For a CCW centreline, its left unit normal is:

\[
\hat n_i=(-d_{iy},d_{ix})
\]

A simple segment offset is:

\[
P_{left}=P+h\hat n_i
\]

\[
P_{right}=P-h\hat n_i
\]

At vertices, a join algorithm is required. The initial approach is a miter join with a configured miter limit. If the miter length exceeds the limit, the join must use a documented fallback (bevel join) rather than producing an unbounded spike.

Boundary construction must separately detect:

- Self-intersections.
- Degenerate or near-zero edges.
- Boundary collapse on tight curves.
- Incorrect winding or left/right swapping.
- Invalid road polygons.

A valid centreline does not automatically imply valid offset boundaries. Track creation must fail if the resulting drivable region is invalid. Do not silently alter the centreline to force a result.

The exact polygon representation and robust intersection implementation will be specified when the boundary builder is implemented. Geometry primitives must be designed to support that work.

## 6. Geometry primitives

The geometry module contains deterministic, stateless operations. It must not import Pygame, Gymnasium, Stable-Baselines3, or vehicle classes.

Initial primitives:

- Point/vector addition and subtraction.
- Scalar multiplication and division where valid.
- Dot product and 2D cross product.
- Squared magnitude, magnitude, and distance.
- Normalisation with explicit zero-length handling.
- Left and right perpendicular unit normals.
- Signed polygon area.
- Closest point and parameter on a finite line segment.
- Segment intersection classification, including parallel and collinear cases, when needed by boundary validation.

Use squared distances for comparisons when a square root is unnecessary. Geometry functions should reject non-finite inputs and define behaviour for degenerate vectors explicitly.

For a point \(Q\) and segment \(AB\), the closest-point parameter is:

\[
t=\operatorname{clip}\left(
\frac{(Q-A)\cdot(B-A)}{(B-A)\cdot(B-A)},0,1
\right)
\]

and the closest point is:

\[
R=A+t(B-A)
\]

A zero-length segment is invalid for track geometry. The low-level function should either reject it with a clear exception or document a safe point-segment behaviour; the track validator must never pass degenerate track segments into projection.

## 7. Centreline projection

### 7.1 Stateless projection

Projection is a deterministic geometric operation. It does not maintain
previous positions, lap counts, or movement history.

For every centreline segment, project the query position onto the finite
segment and calculate:

- Closest point on the centreline.
- Segment index.
- Segment parameter in [0, 1].
- Along-track distance.
- Signed lateral offset.
- Euclidean distance from the query position.
- Segment heading.

The segment parameter is clamped to [0, 1]. Projection therefore remains
on the finite segment rather than extending along its infinite supporting
line.

### 7.2 Projection result

The immutable `TrackProjection` result contains:

| Field | Meaning |
|---|---|
| `segment_index` | Index of the projected centreline segment |
| `segment_parameter` | Clamped parameter in [0, 1] |
| `point` | Closest centreline point |
| `along_track_distance` | Distance from start/finish |
| `lateral_offset` | Signed lateral distance |
| `distance` | Euclidean distance to centreline |
| `heading` | Projected segment heading in radians |

Positive lateral offset means left of the direction of travel.
Negative lateral offset means right.

### 7.3 Candidate projections

`Track.project_candidates(position)` returns one projection for each
centreline segment, sorted by increasing Euclidean distance. Equal
distances are ordered by segment index to guarantee deterministic output.

`Track.project(position)` returns the first candidate, representing the
nearest geometric projection.

An optional `max_distance` parameter filters candidates by Euclidean
distance. It is a query constraint, not a track-boundary or off-track
test.

Multiple candidates must be preserved because nearby parallel sections,
corners, and the start/finish seam can produce geometrically ambiguous
projections.

### 7.4 Start/finish seam

The public along-track distance is canonicalised to [0, L), where L is
the track length. A projection at the end of the closing segment maps to
zero.

The segment index and segment parameter remain available, so projections
from either side of the seam can still be distinguished.

### 7.5 Separation from progress tracking

Projection is stateless. It must not infer lap completion or decide
whether a vehicle moved forwards or backwards.

The implemented `ProgressTracker` consumes projection candidates and uses
previous accepted progress, movement constraints, and lap state to select
a temporally consistent projection.

## 8. Stateful progress and lap tracking

### 8.1 Separation of responsibilities

The track subsystem separates geometric projection from temporal
progress interpretation.

-   `Track.project_candidates(position)` is stateless and returns
    geometric projections onto centreline segments.
-   `ProgressTracker` is stateful and selects a projection consistent
    with previously accepted vehicle movement.

The tracker depends on `Track`, `Point2D` and `TrackProjection`. It must
not depend on vehicle, rendering, Gymnasium or reinforcement-learning
libraries.

### 8.2 Progress quantities

The tracker exposes: - `along_track_distance`: wrapped distance from the
start/finish reference in `[0, L)`. - `total_progress`: signed
continuous progress measured from the tracker's reset origin. -
`lap_index`: `floor(total_progress / L)`, a signed start/finish wrap
index relative to reset. - `progress_delta`: signed change in accepted
progress for the latest accepted update.

Forward motion increases progress. Reverse motion decreases it. The
tracker does not clamp progress to be nonnegative or monotonically
increasing.

The lap index is a geometric wrap counter, not a complete
race-validation rule. A future race manager must separately enforce
required direction, checkpoint order and lap-completion conditions.

### 8.3 Update inputs

The public update operation accepts a world-space `Point2D` and elapsed
simulation time `dt` in seconds. `dt` must be finite and strictly
positive.

The tracker retains the last accepted position, projection, wrapped
distance, unwrapped progress and elapsed time since the last accepted
sample.

### 8.4 Candidate selection

For each candidate, calculate the shortest signed wrapped progress
difference:

``` python
delta = ((s_candidate - s_previous + L / 2) % L) - L / 2
```

For each candidate, combine the previous and candidate segment tangents
into a local midpoint tangent. If the tangents are nearly opposite, use
the previous tangent as a fallback. Project observed world displacement
onto this candidate-specific tangent to estimate expected progress
displacement.

Rank plausible candidates by motion consistency and geometric projection
distance. Use deterministic tie-breaking. Adjacent segment projections
representing the same local route position must not be mistaken for
separate route branches.

### 8.5 Plausibility and ambiguity

A configurable maximum plausible speed and movement tolerance constrain
world displacement and candidate progress change. The update interval
must be short enough that a half-lap or greater movement is not
physically plausible under that bound; otherwise the wrap count cannot
be inferred from two samples.

When two distinct route locations remain similarly plausible, return
`AMBIGUOUS` and do not accept either candidate.

When displacement or progress violates plausibility constraints, return
`REJECTED` and preserve the last accepted state.

Ambiguous samples accumulate elapsed time since the last accepted sample
so a later sample can resolve the branch. Rejected samples do not
accumulate the attempted elapsed time; this prevents a teleported
position from becoming plausible merely by remaining there. A known
teleport or respawn must use explicit reset.

### 8.6 Direction and lap index

Direction is determined from accepted signed progress delta: - Positive
beyond the configured deadband: forward. - Negative beyond the
configured deadband: reverse. - Within the deadband: stationary. -
Ambiguous or rejected update: unresolved.

For accepted total progress `p` and track length `L`:

``` python
lap_index = math.floor(p / L)
```

This definition handles negative progress and reverse seam crossings
consistently.

### 8.7 Reset

Reset starts a new tracking episode, selects an initial projection, sets
total progress to the initial wrapped distance, sets lap index to zero
and clears temporal history.

At a geometric crossing where multiple distinct route locations are
equally plausible, reset requires an explicit segment hint. The tracker
must not silently guess the intended route branch.

### 8.8 Runtime outcomes

Each update reports one of: - `TRACKING`: a unique plausible candidate
was accepted. - `AMBIGUOUS`: multiple distinct route locations remain
similarly plausible; accepted progress is unchanged. - `REJECTED`: no
candidate passes plausibility constraints; accepted progress is
unchanged. - `INITIALIZED`: state produced by reset.

The returned immutable state always describes the last accepted
projection and progress. Its status and diagnostic fields describe the
latest attempted update.

### 8.9 Downstream integration

The Gymnasium environment may use `progress_delta` for progress-based
reward only when update status is `TRACKING`. It must not award progress
from ambiguous or rejected samples.

Off-track detection, checkpoint validation, lap completion and reward
policy remain separate responsibilities.

## 9. Checkpoints and start/finish

Checkpoints are ordered gates or regions placed along the circuit. Each checkpoint has a stable index and a defined crossing direction.

A checkpoint is passed only when the vehicle crosses its gate in the intended direction. Merely being close to, or appearing on the far side of, a checkpoint is insufficient.

The checkpoint tracker must enforce order. It must not accept checkpoint \(k+1\) before checkpoint \(k\), and it must handle the start/finish transition consistently with lap counting.

Checkpoints validate route completion; they are not a replacement for continuous centreline projection.

## 10. Procedural generation

Procedural generation is a later stage built on validated track geometry.

Requirements:

- An explicit random seed.
- A configuration object describing generation constraints.
- Deterministic output for the same seed and configuration.
- Bounded curvature and segment spacing.
- No self-intersecting centreline.
- Valid offset boundaries.
- Adequate straight/turn variety for learning.
- Rejection of invalid candidates rather than silently emitting broken tracks.

Generated tracks should carry their seed and generation configuration in metadata. Training and evaluation track sets must be separated. Unseen evaluation circuits must not be drawn from the exact training seed set.

## 11. Public API direction

The intended API will evolve in stages. Initial geometry primitives should remain independently importable.

Conceptual usage:

```python
projection = track.project(vehicle_position)

candidates = track.project_candidates(
    vehicle_position,
    max_distance=15.0,
)
```

Exact class and method signatures will be finalised alongside implementation and tests. Avoid implementing placeholder APIs before their contracts are needed.

## 12. Error handling and numerical policy

- Reject NaN and infinite coordinates.
- Reject invalid widths and tolerances.
- Reject fewer than three distinct centreline points.
- Reject zero-length or too-short segments.
- Reject zero-area loops and unsupported winding.
- Use a documented geometric tolerance in metres; do not compare floating-point geometry using exact equality where a tolerance is required.
- Keep tolerances configurable only when they represent meaningful design constraints. Avoid exposing every internal epsilon as a public setting.
- Error messages should identify the violated invariant.

The implementation should distinguish invalid user input (`ValueError`), wrong object types (`TypeError`), and impossible internal states (`RuntimeError` or an assertion in internal-only code).

## 13. Testing strategy

Tests are specified in `TRACK_TEST_PLAN.md`. At minimum, test:

- Point/vector operations and normalisation.
- Degenerate segment handling.
- Segment projection at endpoints and in the interior.
- Signed area and winding.
- Closed-loop length.
- Boundary offset direction and width.
- Boundary self-intersection and tight-turn rejection.
- Projection near the start/finish seam.
- Ambiguous nearby track sections.
- Forward/reverse progress and lap wrapping.
- Checkpoint order and direction.
- Deterministic procedural generation.
- Generated track validity.

All core geometry tests must run headlessly and must not require a display.

## 14. Planned package structure

```text
src/apexrl/track/
    __init__.py
    track_config.py
    geometry.py
    track.py
    projection.py
    progress.py
    checkpoints.py
    generation.py

tests/track/
    test_track_config.py
    test_geometry.py
    test_track.py
    test_projection.py
    test_progress_tracker.py
    test_checkpoints.py
    test_generation.py
```

Implementation will be incremental. Do not create empty modules for every future stage merely to match this tree. Add each module when its contract is ready.

## 15. Implementation sequence

1. Track configuration and validation.
2. Immutable point representation and geometry primitives.
3. Track construction, centreline validation, length and orientation.
4. Boundary offset construction and polygon validation.
5. Stateless centreline projection.
6. Stateful progress and lap tracking.
7. Checkpoints and directional crossing.
8. Hand-designed circuits.
9. Seeded procedural generation.
10. Integration with vehicle, sensors, Gymnasium and rendering.

---

## 16. Explicit non-goals for the initial track system

- Variable-width tracks.
- 3D terrain, banking, elevation or suspension.
- Dynamic obstacles.
- Opponent vehicles.
- Pygame drawing or screen-space coordinates in the track package.
- Automatic repair of arbitrary invalid circuits.
- Treating nearest-centreline projection as a complete lap-validation mechanism.

These can be considered later without compromising the initial architecture.
