# ApexRL --- Progress Tracker Algorithm Specification

**Status:** Implemented algorithm specification; source of truth is `src/apexrl/track/progress_tracker.py`\
**Implementation target:** `src/apexrl/track/progress_tracker.py`\
**Related design:** `PROGRESS_TRACKER_DESIGN.md`

## 1. Algorithm goals

Select a temporally consistent centreline projection from the complete
set of stateless geometric candidates.

The algorithm must support forward/reverse motion, seam crossing, nearby
track sections, explicit ambiguity, plausibility rejection and
deterministic output.

## 2. State retained between accepted samples

The mutable `ProgressTracker` stores: - Track and immutable
configuration. - Last accepted world position. - Last accepted
`TrackProjection`. - Signed unwrapped total progress. - Elapsed time
accumulated since the last accepted sample. - Latest immutable
`ProgressState`.

The last accepted wrapped distance is read from the accepted projection.

Elapsed time starts at zero after reset. It accumulates only for
`AMBIGUOUS` updates. It resets to zero after an accepted update. A
`REJECTED` update does not increase the elapsed-time allowance.

## 3. Signed wrapped delta

For current wrapped distance `s_now`, previous wrapped distance
`s_prev`, and track length `L`:

``` python
delta = ((s_now - s_prev + L / 2) % L) - L / 2
```

The result is in `[-L/2, L/2)`.

The half-lap interval is intrinsically ambiguous from two samples. The
runtime interval gate prevents the tracker from claiming to know the
wrap count when the configured maximum possible travel reaches half the
circuit.

## 4. Update pseudocode

``` text
update(position, dt):
    validate Point2D and finite positive dt
    require reset has been called

    proposed_elapsed = elapsed_since_acceptance + dt
    displacement = position - last_accepted_position
    maximum_movement = max_speed * proposed_elapsed + movement_tolerance

    if maximum_movement >= track.length / 2:
        return REJECTED("sampling interval too long")
        # Do not commit proposed_elapsed.

    if magnitude(displacement) > maximum_movement:
        return REJECTED("world displacement exceeds plausible movement")
        # Do not commit proposed_elapsed.

    candidates = track.project_candidates(position)
    previous_s = last_accepted_projection.along_track_distance
    previous_tangent = unit vector from previous accepted heading

    plausible = []

    for candidate in candidates:
        delta = shortest_signed_wrapped_delta(
            candidate.along_track_distance,
            previous_s,
            track.length,
        )

        if abs(delta) > maximum_movement:
            continue

        candidate_tangent = unit vector from candidate.heading
        tangent_sum = previous_tangent + candidate_tangent

        if tangent_sum is well-conditioned:
            midpoint_tangent = normalize(tangent_sum)
        else:
            midpoint_tangent = previous_tangent

        predicted_delta = dot(displacement, midpoint_tangent)
        motion_error = abs(delta - predicted_delta)
        score = motion_error + distance_weight * candidate.distance

        add candidate, delta, score to plausible

    if plausible is empty:
        return REJECTED("no candidate satisfies progress constraints")
        # Do not commit proposed_elapsed.

    identify distinct route locations without transitive chaining
    rank deterministically

    if best and second-best distinct locations have a score gap
       <= ambiguity_score_margin:
        elapsed_since_acceptance = proposed_elapsed
        return AMBIGUOUS("multiple route locations are similarly plausible")

    accept best candidate:
        total_progress += candidate_delta
        last_accepted_position = position
        last_accepted_projection = candidate
        elapsed_since_acceptance = 0

        lap_index = floor(total_progress / track.length)
        direction = classify(candidate_delta)

        return TRACKING
```

## 5. Candidate score

For candidate `c`:

``` python
motion_error = abs(candidate_delta - predicted_delta)
score = motion_error + distance_weight * candidate.distance
```

The score is measured in metres. Lower is better.

The motion term is intentionally dominant. A candidate that is
geometrically close but implies a large progress jump should generally
lose to a slightly farther candidate consistent with observed movement.

The geometric term still matters when the vehicle is stationary or
multiple candidates have similar progress continuity.

## 6. Equivalent route locations

A vertex may produce two candidates, one for each adjacent segment.
Their segment indices/headings differ, but their route positions may be
effectively identical.

For ambiguity analysis only, compare unwrapped candidate progress
values. Candidates within `ambiguity_progress_separation` of the best
candidate's route position are treated as the same local route location.
Keep the lowest-score representative.

Do not use transitive chaining: candidates must be compared to a stable
representative, not merged merely because each neighbour is close to the
next.

This grouping must not alter `Track.project_candidates()` or remove
information from the geometry layer.

## 7. Ambiguity

Let the best and second-best distinct route locations have scores `J1`
and `J2`.

If:

``` python
J2 - J1 <= ambiguity_score_margin
```

the update is ambiguous, provided their route positions are separated by
at least `ambiguity_progress_separation`.

On ambiguity: - Do not accept either candidate. - Do not change accepted
position, projection, wrapped progress, total progress or lap index. -
Accumulate elapsed time since the last accepted sample. - Return
`AMBIGUOUS` with candidate count, score margin and reason.

A later sample may resolve the ambiguity because it is evaluated
relative to the last accepted position over the accumulated elapsed
interval.

## 8. Rejection

Reject when: - The elapsed interval permits half a lap or more at the
configured maximum speed. - World displacement exceeds the maximum
plausible movement. - No candidate's signed progress delta is plausible.

On rejection: - Preserve all accepted state. - Do not accumulate the
attempted `dt`. - Return `REJECTED` with a diagnostic reason.

Do not accumulate time after a rejected sample. Otherwise, a teleported
position could eventually pass the speed gate simply by remaining at the
new location. A known teleport/respawn must use `reset`.

## 9. Direction

For accepted `progress_delta`:

``` text
delta > direction_epsilon   -> FORWARD
delta < -direction_epsilon  -> REVERSE
otherwise                   -> STATIONARY
```

For ambiguous/rejected attempts, direction is `UNRESOLVED`.

## 10. Lap index

For every accepted state:

``` python
lap_index = math.floor(total_progress / track.length)
```

The index is signed and relative to the reset origin. A future race
manager must separately define valid lap completion and direction
requirements.

## 11. Deterministic tie-breaking

Candidate ordering: 1. Lowest score. 2. Lowest geometric distance. 3.
Lowest segment index.

If distinct route locations remain similarly plausible, return
`AMBIGUOUS`. Deterministic tie-breaking must not conceal genuine
uncertainty.

## 12. Numerical policy

-   Require finite positive `dt`.
-   Use the track's positive finite length.
-   Use `math.floor` for signed lap indexing.
-   Use signed modulo for circular progress deltas.
-   Use a direction deadband to suppress floating-point jitter.
-   Keep all distances in metres and time in seconds.
-   Never infer a full wrap count from two samples when half a lap or
    more could have been travelled.
