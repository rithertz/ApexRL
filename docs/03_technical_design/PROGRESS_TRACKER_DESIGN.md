# ApexRL --- Stateful Progress Tracker Design

**Status:** Implemented; see `src/apexrl/track/progress_tracker.py` and `tests/track/test_progress_tracker.py`\
**Baseline:** Repository commit `b38bc49`\
**Implementation package:** `src/apexrl/track/`

## 1. Purpose

The progress tracker converts successive world-space vehicle positions
into a temporally consistent estimate of position along a closed racing
circuit.

It is separate from stateless geometric projection:

-   `Track.project_candidates(position)` answers: where can this
    position project onto the centreline?
-   `ProgressTracker.update(position, dt=...)` answers: which projection
    is consistent with previously accepted movement?

This component will eventually support lap indexing, checkpoint
progression, progress-based rewards and track-relative observations.

## 2. Scope

Included: - Explicit initialisation and reset. - Forward and reverse
progress. - Continuous progress across the start/finish seam. -
Candidate selection using temporal continuity and observed
displacement. - Plausibility gates for movement and sampling interval. -
Explicit ambiguous and rejected outcomes. - Immutable state snapshots
and deterministic diagnostics.

Excluded: - Vehicle dynamics or controls. - Pygame rendering. -
Checkpoint gate crossing/order. - Collision and track-boundary
termination. - Reward shaping. - Automatic recovery from teleportation.

## 3. Architectural boundary

The tracker depends only on the existing `Track`, `Point2D` and
`TrackProjection` contracts. It must not import `Vehicle`,
`VehicleState`, Pygame, Gymnasium, NumPy or Stable-Baselines3.

Implemented modules:

``` text
src/apexrl/track/
    progress.py
    progress_config.py

tests/track/
    test_progress_config.py
    test_progress_state.py\n    test_progress_tracker.py
```

Add modules only when their contracts are ready. Do not create
placeholders for future checkpoints or generation.

## 4. Existing conventions

The current repository defines: - World X right, world Y up. -
Counterclockwise centreline winding. - Internal angles in radians. -
Positive lateral offset to the left of the directed segment. - Closed
centreline with implicit final-to-first segment. - Positive track length
`L`. - Wrapped projection distance in `[0, L)`.

These conventions remain unchanged.

## 5. Progress quantities

### 5.1 Wrapped distance

`along_track_distance` is the accepted projection's distance from the
start/finish reference, in `[0, L)`.

### 5.2 Unwrapped total progress

`total_progress` is a signed continuous distance coordinate. At reset it
is initialised to the selected projection's wrapped distance.
Thereafter, accepted signed progress deltas are accumulated.

For a 180 m track:

``` text
Forward:
wrapped:       178, 179,   0,   1,   2
unwrapped:     178, 179, 180, 181, 182

Reverse:
wrapped:         2,   1, 179, 178
unwrapped:       2,   1,  -1,  -2
```

Do not clamp total progress to zero or require it to increase
monotonically.

### 5.3 Lap index

Use:

``` python
lap_index = math.floor(total_progress / track.length)
```

The index is signed. It increments on forward seam crossings and
decrements on reverse crossings.

This is a geometric wrap index relative to the track start/finish
reference and the tracker's reset origin. It is not, by itself, a
race-completion rule. A future race manager must separately define valid
lap completion, required direction and checkpoint order.

### 5.4 Progress delta

Each accepted update reports the signed change in total progress:

``` python
progress_delta = new_total_progress - previous_total_progress
```

Positive means forward along the directed centreline; negative means
reverse; near-zero means stationary within the configured deadband.

Ambiguous or rejected samples report zero accepted progress delta.

## 6. Public API proposal

``` python
tracker = ProgressTracker(track, config=ProgressConfig())

initial_state = tracker.reset(
    Point2D(x, y),
    segment_index_hint=None,
)

state = tracker.update(
    Point2D(next_x, next_y),
    dt=1.0 / 60.0,
)
```

-   `dt` is elapsed simulation time in seconds since the previous update
    call.
-   `dt` must be finite and strictly positive.
-   `reset` begins a new tracking episode and clears temporal history.
-   `segment_index_hint` is optional and is used only when a known spawn
    location is geometrically ambiguous.
-   `update` before `reset` raises `RuntimeError`.
-   Known teleports and respawns must call `reset`; they must not be
    treated as ordinary movement.

The tracker exposes a read-only `state` property containing the latest
immutable state snapshot.

## 7. Progress state contract

Implemented immutable `ProgressState` fields:

  -----------------------------------------------------------------------
  Field                               Meaning
  ----------------------------------- -----------------------------------
  `projection`                        Last accepted `TrackProjection`

  `along_track_distance`              Wrapped distance of the accepted
                                      projection

  `total_progress`                    Signed unwrapped progress

  `lap_index`                         Signed start/finish wrap index

  `progress_delta`                    Accepted change from the preceding
                                      accepted state

  `direction`                         `FORWARD`, `REVERSE`, `STATIONARY`
                                      or `UNRESOLVED`

  `status`                            `INITIALIZED`, `TRACKING`,
                                      `AMBIGUOUS` or `REJECTED`

  `candidate_count`                   Number of geometric candidates
                                      considered

  `score_margin`                      Score gap between the best and next
                                      distinct-route candidate, if
                                      available

  `reason`                            Optional diagnostic explanation
  -----------------------------------------------------------------------

The projection and progress fields always describe the last accepted
state. After an ambiguous or rejected attempt they remain unchanged.
Status and diagnostic fields describe the latest attempted update.

## 8. Candidate selection

### 8.1 Candidate generation

Use all candidates:

``` python
candidates = track.project_candidates(position)
```

Do not use `max_distance` as an off-track detector. It is a query filter
and should not silently discard temporal alternatives.

### 8.2 Signed wrapped progress delta

For candidate wrapped distance `s_candidate`, previous accepted wrapped
distance `s_previous`, and track length `L`, calculate:

``` python
delta = ((s_candidate - s_previous + L / 2) % L) - L / 2
```

This produces a signed shortest difference in `[-L/2, L/2)`.

Two samples cannot reveal an unambiguous wrap count if the vehicle could
plausibly have travelled half a lap or more between them. A runtime
sampling-interval gate must prevent the tracker from pretending
otherwise.

The candidate's unwrapped progress is:

``` python
candidate_total_progress = previous_total_progress + delta
```

### 8.3 Plausibility gates

Let `T` be elapsed time since the last accepted sample. It includes
elapsed time accumulated during ambiguous attempts.

Define:

``` python
maximum_plausible_movement = config.max_speed * T + config.movement_tolerance
```

Reject the attempted update if: -
`maximum_plausible_movement >= track.length / 2`, because the wrap count
is no longer uniquely inferable; or - observed world displacement from
the last accepted position exceeds `maximum_plausible_movement`.

Also reject individual candidates whose absolute signed progress delta
exceeds this bound.

The configured speed is a tracking plausibility limit, not a claim about
calibrated real-world vehicle performance.

### 8.4 Candidate-specific motion prediction

Let `displacement` be current world position minus last accepted world
position.

For each candidate: 1. Convert the previous accepted segment heading
into a unit tangent. 2. Convert the candidate segment heading into a
unit tangent. 3. Add the two tangents. 4. If the sum is
well-conditioned, normalise it to obtain a local midpoint tangent. 5. If
the tangents are nearly opposite, use the previous tangent as a
fallback. 6. Project observed displacement onto that midpoint tangent.

In code-like form:

``` python
predicted_delta = dot(displacement, midpoint_tangent)
```

This candidate-specific first-order prediction accommodates ordinary
corners better than using only the previous segment tangent. It is
intended for ApexRL's small fixed physics timesteps; long intervals are
gated.

### 8.5 Candidate score

For each plausible candidate:

``` python
motion_error = abs(candidate_delta - predicted_delta)
score = motion_error + config.distance_weight * candidate.distance
```

The score is measured in metres. Lower is better.

The motion term should dominate: a geometrically close candidate
implying an implausible progress change should lose to a slightly
farther candidate consistent with observed movement.

Deterministic tie-breaking: 1. Lower score. 2. Lower geometric distance.
3. Lower segment index.

## 9. Equivalent route locations and ambiguity

A vertex can produce projections onto both incident segments. Their
segment indices/headings differ, but they may represent the same route
location.

For ambiguity analysis only, treat candidates whose unwrapped route
positions differ by no more than `track.config.geometry_tolerance` as locally
equivalent. Keep the best-scoring representative. This grouping must not
modify `Track.project_candidates()`.

Do not use transitive chaining that can merge a long sequence of route
positions. Compare candidates against a stable representative or the
best candidate's route position.

After ranking distinct route locations, compare the best and second-best
scores. If: - the route positions are separated by at least
`ambiguity_progress_separation`; and - the score gap is less than or
equal to `ambiguity_score_margin`;

return `AMBIGUOUS`.

An ambiguous sample is not accepted. Preserve accepted position,
projection and progress. Accumulate elapsed time so a later sample can
resolve the branch relative to the full displacement from the last
accepted point.

## 10. Rejection policy

A rejected update preserves all accepted state and does not accumulate
the attempted `dt`.

This is intentional. If rejected samples accumulated time, a teleported
position could eventually pass a speed gate merely by remaining at the
new location.

A caller must explicitly reset after a known teleport or respawn. A
rejected sample must never partially mutate accepted position,
projection, wrapped distance, total progress or lap index.

## 11. Initialisation ambiguity

At reset there is no temporal history.

-   If one geometric candidate is clearly closest, initialise from it.
-   If tied candidates represent the same route location (for example,
    the two segments meeting at the start/finish vertex), initialise
    deterministically.
-   If equally plausible candidates represent distinct route locations,
    require `segment_index_hint`.

The hint must identify a candidate segment for the reset position.
Invalid hints raise a clear `ValueError`.

## 12. Direction

For accepted progress delta:

``` text
delta > direction_epsilon   -> FORWARD
delta < -direction_epsilon  -> REVERSE
otherwise                   -> STATIONARY
```

For ambiguous or rejected updates, direction is `UNRESOLVED`.

Direction describes motion along the directed centreline, not the
vehicle body's heading.

## 13. Configuration proposal

`ProgressConfig` should be a frozen, slotted dataclass following the
validation style of `TrackConfig`.

  ------------------------------------------------------------------------------------
  Parameter                                     Initial proposal Purpose
  --------------------------------- ---------------------------- ---------------------
  `max_speed`                                           40.0 m/s Maximum plausible
                                                                 world/progress speed

  `movement_tolerance`                                    0.25 m Allowance in movement
                                                                 plausibility gates

  `distance_weight`                                         1.0 Geometric distance
                                                                 weight in candidate
                                                                 score

  `ambiguity_score_margin`                                0.25 m Maximum score gap
                                                                 considered ambiguous

  `ambiguity_progress_separation`                          2.0 m Minimum route
                                                                 separation for
                                                                 distinct ambiguity
                                                                 candidates

  `direction_epsilon`                                     0.02 m Progress deadband for
                                                                 stationary
                                                                 classification
  ------------------------------------------------------------------------------------

These are initial simulator values, not empirically calibrated
constants. Keep the set small and document each parameter. Do not
implicitly derive these values from `VehicleConfig`; the track subsystem
remains independently configurable.

Validation must reject booleans, non-numeric values, NaN, infinity and
invalid signs/ranges. `distance_weight` may be zero but not negative.

## 14. State and determinism

-   `ProgressState` and `ProgressConfig` are immutable.
-   Each tracker owns independent mutable temporal state.
-   Same track, configuration, reset input and update sequence produce
    identical outputs.
-   Track geometry and projection objects are never mutated.
-   Ambiguous/rejected updates do not partially mutate accepted state.

## 15. Integration contract

The future Gymnasium environment should: 1. Reset vehicle and tracker
together. 2. After each physics step, pass world position and physics
elapsed time to `update`. 3. Use `progress_delta` for progress-based
reward only when status is `TRACKING`. 4. Never award progress from
ambiguous or rejected samples. 5. Keep off-track detection, checkpoint
validation, lap completion and reward policy separate. 6. Reset the
tracker after respawn/teleport.

## 16. Implementation sequence (completed)

1.  Implement and test `ProgressConfig`.
2.  Implement direction/status enums and immutable `ProgressState`.
3.  Implement reset and initialisation ambiguity.
4.  Implement signed wrapped delta and lap indexing.
5.  Implement plausibility gates and candidate scoring.
6.  Implement ambiguity/rejection semantics and elapsed-time handling.
7.  Add deterministic sequence tests and integration tests.
8.  Update `TRACK_SYSTEM.md` Section 8 and package exports.

Do not add checkpoint logic in this milestone.
