# ApexRL — Progress Tracker Test Plan

**Status:** Regression suite implemented.  
**Implementation:** `src/apexrl/track/progress_tracker.py`  
**Tests:** `tests/track/test_progress_tracker.py`, related progress configuration/state tests.

## 1. Principles
Use deterministic hand-authored tracks and explicit sequences. Keep tests headless and independent of Pygame, Gymnasium and Stable-Baselines3. Use approximate assertions for floating-point quantities and assert both returned state and mutation semantics.

## 2. Fixtures
Use:
- A simple square circuit for exact segment and seam cases.
- An oval for continuous lap sequences.
- A near-section/parallel geometry for candidate ambiguity.
- Invalid/degenerate geometries for constructor rejection.

## 3. Configuration and State
Verify defaults and validation of finite numeric configuration; reject booleans and invalid ranges. Verify frozen configuration/state. Verify direction/status enums and immutable ProgressState fields.

## 4. Reset and Initialization
Verify reset establishes projection and progress; reset clears temporal history; repeated resets are independent; update before reset raises; valid segment hint resolves ambiguous initial location; invalid hint fails clearly; independent trackers do not share state.

## 5. Forward and Reverse Movement
Verify positive forward progress, negative reverse progress, stationary deadband, direction classification and exact progress delta. Verify wrapped along-track distance remains in [0,L) while total progress is signed/unwrapped.

## 6. Seam and Lap Index
Verify forward and reverse crossings through the start/finish seam. Lap index increments/decrements as the signed geometric wrap index dictates. Numerical jitter around the seam must not cause repeated false wraps.

## 7. Candidate Continuity and Ambiguity
Verify all geometric candidates are considered; close route sections do not cause arbitrary nearest-distance jumps; equivalent adjacent-segment vertex candidates are treated as one route location; distinct similarly scored route locations return AMBIGUOUS; deterministic tie-breaking is stable.

## 8. Plausibility and Rejection
Verify movement and elapsed-time gates; half-lap ambiguity gate; candidate-specific prediction and scoring; ambiguous attempts accumulate elapsed time; rejected attempts do not. A teleported position must not become accepted simply by remaining stationary after rejection.

## 9. State Preservation
After ambiguous/rejected attempts, accepted position, projection, wrapped distance, total progress and lap index remain unchanged. Status/reason/candidate diagnostics describe the latest attempt. Failed validation must not partially mutate accepted state.

## 10. Integration
Verify a vehicle following a simple circuit produces consistent progress; tracker reset is coordinated with simulator reset; progress remains independent of render frame rate; off-track termination remains a simulator responsibility rather than a tracker side effect.

## 11. Acceptance
The implemented tracker is accepted when configuration, reset, forward/reverse, seam, ambiguity, plausibility, rejection, determinism and isolation tests pass with Ruff and the full suite. Checkpoints, race completion and procedural generation are outside this test plan until implemented.
