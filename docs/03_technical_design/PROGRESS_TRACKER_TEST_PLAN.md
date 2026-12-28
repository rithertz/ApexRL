# ApexRL --- Progress Tracker Test Plan

**Status:** Regression suite implemented; local verification and GitHub Actions CI passed (527 tests)
**Targets:** `tests/track/test_progress_config.py`,
`tests/track/test_progress_state.py`, `tests/track/test_progress_tracker.py`

## 1. Test principles

-   All tests are headless.
-   Use deterministic hand-authored tracks with known lengths.
-   Use `pytest.approx` for floating-point comparisons.
-   Do not require Pygame, Gymnasium or Stable-Baselines3.
-   Test accepted state separately from latest-attempt diagnostics.
-   Test complete position sequences, not only isolated updates.

## 2. Fixtures

### Square circuit

Use the existing 20 m square centreline:

``` python
(
    Point2D(0, 0),
    Point2D(20, 0),
    Point2D(20, 20),
    Point2D(0, 20),
)
```

Perimeter: 80 m. Start/finish reference: `(0, 0)`.

### Oval circuit

Use the deterministic 96-segment demonstration oval for curved geometry
and close parallel sections. Tests must not launch the Pygame debugger.

### Near-section circuit

Create a valid simple closed centreline with two close, non-adjacent
sections. The fixture must be accepted by `Track.from_centerline`; do
not use a self-intersecting centreline.

## 3. Configuration tests

Verify: - Defaults are finite and valid. - Positive parameters reject
zero, negative, NaN, infinity, booleans and strings. - `distance_weight`
accepts zero but rejects negative/non-finite values. - Ambiguity
separation and score margin are positive. - Frozen configuration cannot
be mutated. - Custom values are preserved.

## 4. Reset and API tests

Verify: - Update before reset raises `RuntimeError`. - Reset accepts a
valid `Point2D`. - Reset returns an immutable initial state. - Initial
wrapped distance matches the chosen projection. - Initial total progress
equals wrapped distance. - Initial lap index is zero. - Reset clears
direction and temporal history. - Reset can be called repeatedly. -
Wrong position type raises `TypeError`. - Invalid segment hint raises
`ValueError`. - A valid hint selects the requested segment at an
ambiguous spawn. - Distinct-route tied initial candidates require a
hint. - Same-location adjacent-segment candidates at a vertex do not
require a hint.

## 5. Forward movement

On a straight square segment: - Forward movement increases total
progress. - Progress delta matches expected distance. - Wrapped distance
increases without seam crossing. - Direction is `FORWARD`. - Sequential
updates accumulate correctly. - Stationary updates do not create
progress. - Tiny jitter within the direction deadband is `STATIONARY`.

## 6. Reverse movement

Verify: - Moving opposite the centreline direction decreases total
progress. - Direction becomes `REVERSE`. - Progress is not clamped to
zero. - Reverse movement across the start/finish seam is continuous. - A
forward-then-reverse sequence approximately returns to its initial total
progress.

## 7. Seam and lap indexing

For the 80 m square: - Forward movement from near 80 m to near 0 m
increases unwrapped progress continuously. - A forward seam crossing
changes lap index from 0 to 1 exactly once. - Reverse movement from near
0 m to near 80 m decreases unwrapped progress continuously. - Reverse
seam crossing decrements lap index to -1 when total progress becomes
negative. - Multiple forward laps produce indices 1, 2, etc. - Multiple
reverse laps produce negative indices. - Samples immediately
before/after the seam are handled with tolerance. - Repeated stationary
samples at the seam do not change lap index.

## 8. Candidate continuity and ambiguity

Verify: - The previously followed branch wins over a geometrically
closer but temporally implausible branch. - Adjacent segment candidates
at a shared corner are equivalent for ambiguity analysis. - A genuine
close-section ambiguity returns `AMBIGUOUS`. - Ambiguous updates do not
alter accepted position, projection, wrapped progress, total progress or
lap index. - Elapsed time accumulates while ambiguous. - A later
disambiguating sample can be accepted relative to the last accepted
position. - Score margin and route-separation thresholds are
respected. - Tie-breaking is deterministic. - Candidate grouping does
not use transitive chaining.

## 9. Plausibility and rejection

Verify: - Excessive world displacement returns `REJECTED`. - A progress
jump beyond the speed/time bound is rejected. - A sampling interval that
could permit half a lap or more is rejected. - No plausible candidate
returns `REJECTED`. - Rejected updates preserve accepted state. -
Elapsed time does not accumulate after rejection. - Repeated samples at
a teleported position remain rejected rather than becoming valid as time
passes. - Explicit reset recovers after teleportation. - Invalid `dt`
values (zero, negative, NaN, infinity, boolean, string and overflow-sized values) raise
`ValueError`. - Update before reset raises `RuntimeError`.

## 10. State and isolation tests

Verify: - `ProgressState` is immutable. - Two trackers on the same Track
do not share temporal state. - Track geometry remains unchanged. -
Projection objects are not mutated. - Identical input
sequences/configurations produce identical states. - Rejected/ambiguous
status describes the latest attempt while projection/progress fields
still describe the last accepted state.

## 11. Integration sequence tests

Verify: - A path sampled at 60 Hz produces expected progress. - The same
path sampled at another valid rate produces approximately equivalent
total progress. - A vehicle travelling around a complete oval produces
continuous progress. - A vehicle travelling opposite the track direction
produces negative progress. - A sample sequence crossing an ordinary
corner remains continuous. - Progress implementation is independent of
Pygame and RL packages.

## 12. Acceptance criteria

The subsystem passed its implementation checkpoint in commit `09a190d`. The following criteria define ongoing regression acceptance: 1. All
configuration and progress tests pass. 2. Ruff passes for source and
tests. 3. The full repository test suite passes. 4. Forward/reverse seam
tests pass. 5. Ambiguous samples cannot corrupt accepted state. 6.
Implausible jumps are rejected deterministically. 7.
`apexrl.track.progress` imports no Pygame, Vehicle, Gymnasium or
Stable-Baselines3 modules. 8. Documentation and public exports match the
implementation.
