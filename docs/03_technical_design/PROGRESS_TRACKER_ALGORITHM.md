# ApexRL — Progress Tracker Algorithm Specification

**Status:** Implemented; source of truth is `src/apexrl/track/progress_tracker.py`.

## 1. Goal
Select a temporally plausible centreline projection from geometric candidates and report signed progress without arbitrary jumps between nearby route sections.

## 2. Signed Wrapped Delta
For candidate wrapped distance (s_c), previous accepted distance (s_p), and track length L:
[
Delta s=((s_c-s_p+L/2)mod L)-L/2
]
Candidate unwrapped progress is previous total progress + delta. The shortest-delta method cannot infer multiple wraps; sampling gates prevent claiming a unique wrap when plausible travel reaches half a lap.

## 3. Plausibility
Let T be elapsed time since last accepted sample, including ambiguous attempts:
[
d_{max}=v_{max,mathrm{tracker}}T+epsilon_{mathrm{movement}}
]
Reject when maximum plausible travel reaches half track length or observed world displacement exceeds the bound. Candidates with absolute progress delta beyond the bound are excluded.

## 4. Candidate Motion Prediction
Use previous and candidate segment unit tangents. Their normalized sum gives a local midpoint tangent when well-conditioned; otherwise use the previous tangent. Project observed displacement onto it to estimate local along-track motion.

## 5. Candidate Score
[
e_{mathrm{motion}}=|Delta s-Delta s_{mathrm{predicted}}|
]
[
score=e_{mathrm{motion}}+w_d,d_{mathrm{geometric}}
]
Lower is better. Deterministic tie-break: score, geometric distance, segment index.

## 6. Equivalent Candidates and Ambiguity
Adjacent-segment projections at a shared vertex can represent the same route location. Group locally equivalent route positions for ambiguity analysis only; do not modify Track candidate generation. If distinct route positions remain sufficiently separated and their score gap is within the configured ambiguity margin, return AMBIGUOUS.

## 7. Ambiguous and Rejected Samples
Ambiguous samples are not accepted and do accumulate elapsed time, allowing a later sample to resolve the route branch relative to the full displacement. Rejected samples do not accumulate attempted dt; otherwise a teleport could become plausible by remaining stationary at the new position.

## 8. Direction and Lap Index
Accepted progress delta relative to direction epsilon yields FORWARD, REVERSE or STATIONARY. Ambiguous/rejected attempts yield UNRESOLVED. Lap index is floor(total_progress / track.length), a signed geometric wrap index, not a race completion rule.

## 9. Determinism
Tie-breaking and equivalent-location comparison must be deterministic. Identical track/config/reset/update sequences produce identical states. Accepted progress is never partially mutated by ambiguous/rejected samples.
