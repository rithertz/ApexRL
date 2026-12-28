# ApexRL — Stateful Progress Tracker Design

**Status:** Implemented; see `src/apexrl/track/progress_tracker.py` and `tests/track/test_progress_tracker.py`.  
**Package:** `src/apexrl/track/`

## 1. Purpose and Boundary
The tracker converts successive world positions into temporally consistent progress along a closed circuit. `Track.project_candidates(position)` answers where a point geometrically projects; `ProgressTracker.update(position, dt)` selects a route location consistent with previously accepted motion.

It provides geometric progress and lap-index primitives, not race completion, checkpoint ordering or reward policy.

## 2. Scope
Included: reset/initialization; forward and reverse progress; seam continuity; candidate scoring; movement/sampling plausibility gates; ambiguous/rejected outcomes; immutable state and deterministic diagnostics.

Excluded: vehicle dynamics, rendering, checkpoint order, race-level lap validation, reward shaping and automatic teleport recovery.

## 3. Architectural Boundary
The tracker depends on Track, Point2D and TrackProjection. It does not depend on Vehicle, Pygame, Gymnasium, NumPy or Stable-Baselines3.

## 4. Progress Quantities
Wrapped `along_track_distance` lies in [0,L). Signed unwrapped `total_progress` accumulates accepted signed deltas and may decrease.

```text
Forward wrapped: 178, 179, 0, 1, 2
Forward total:   178, 179, 180, 181, 182
Reverse wrapped: 2, 1, 179, 178
Reverse total:   2, 1, -1, -2
```

`lap_index = floor(total_progress / track.length)` is a signed geometric wrap index relative to the track start/finish reference and reset origin. It is not proof of a valid racing lap.

## 5. API
```python
tracker = ProgressTracker(track, config=ProgressConfig())
initial = tracker.reset(Point2D(x, y), segment_index_hint=None)
state = tracker.update(Point2D(next_x, next_y), dt=1.0 / 60.0)
```
`dt` is finite positive elapsed simulation time. Reset clears temporal history. A segment hint resolves an ambiguous initial position. Update before reset raises RuntimeError. Known teleports/respawns require reset.

## 6. State Contract
Immutable ProgressState contains last accepted projection, wrapped distance, signed total progress, lap index, accepted progress delta, direction (forward/reverse/stationary/unresolved), status (initialized/tracking/ambiguous/rejected), candidate count, score margin and optional reason.

After ambiguous/rejected attempts, accepted projection/progress remain unchanged; status/diagnostics describe the latest attempt.

## 7. Candidate Selection
For candidate wrapped position (s_c), previous (s_p), track length (L):
[
Delta s=((s_c-s_p+L/2)mod L)-L/2
]
Plausible movement is bounded by configured max speed times elapsed time plus movement tolerance. Elapsed time includes ambiguous attempts. If plausible movement reaches half a lap, wrap count is no longer uniquely inferable and the update is rejected.

Candidate motion prediction projects observed displacement onto a local midpoint tangent from previous/candidate segment headings. Candidate score combines prediction error and weighted geometric distance. Deterministic tie-breaking uses score, distance and segment index.

## 8. Ambiguity vs Rejection
Ambiguous update: no accepted state changes; unresolved direction; elapsed time accumulates so a later sample may resolve the route branch.

Rejected update: no accepted state changes and attempted dt does not accumulate. This prevents a teleported position from becoming plausible merely by remaining there.

## 9. Direction and Determinism
Direction derives from accepted progress delta and a deadband, not body heading. Identical track/config/reset/update sequences produce identical results. Track geometry is not mutated.

## 10. Downstream Integration
Gymnasium should reset vehicle and tracker together, update after physics steps, reward only accepted tracking progress, and keep off-track detection, checkpoint/race completion and reward policy separate. Reset after known teleports.

## 11. Verification
Configuration, state, reset, seam, forward/reverse, candidate continuity, ambiguity/rejection and deterministic tests are implemented. See `PROGRESS_TRACKER_ALGORITHM.md` and `PROGRESS_TRACKER_TEST_PLAN.md`.
