# ApexRL — Classical Agent Baselines

**Status:** Pure Pursuit, proportional speed control, combined classical agent and headless experiment implemented.  
**Implementation:** `src/apexrl/agents/`, `scripts/run_classical_baseline.py`  
**Tests:** `tests/agents/`

## 1. Purpose
Classical controllers provide non-learning references for simulator validation and later comparison with PPO. A successful heuristic lap tests whether vehicle dynamics, track, progress, sensing and episode lifecycle can work together. It is not evidence of learning.

## 2. Architecture
`ClassicalRacingAgent` composes:
- `PurePursuitController`: normalized steering from pose and track centreline.
- `SpeedController`: throttle/brake from current speed and target speed.

The agent returns `VehicleControl`; it never advances the simulator. The application/experiment loop owns the call to `RacingSimulator.step()`.

## 3. Pure Pursuit
The controller projects the vehicle reference point onto the centreline, then advances by a configured lookahead distance along the closed route.

For target displacement ((d_x,d_y)), distance (d=sqrt{d_x^2+d_y^2}), heading error (alpha) and wheelbase (L):

[
delta=operatorname{atan2}(2Lsinalpha,d)
]

The physical steering angle is divided by maximum steering angle and clamped to [-1,1]. Default lookahead is 8 m and must be positive and less than half the track length.

`compute_lookahead_target()` exposes the exact target used by steering. Diagnostics must draw this target rather than independently recalculate it.

**Limitations:** current projection is nearest geometric projection, not ProgressTracker's temporally accepted projection. Close parallel/self-near sections may select the wrong branch. Lookahead is fixed rather than speed/curvature adaptive. No lateral grip or optimal racing-line model is present.

## 4. Proportional Speed Control
[
e_v=v_{mathrm{target}}-v,qquad a_{mathrm{desired}}=K_p e_v
]
Desired acceleration is clamped to configured maximum acceleration/braking. Positive acceleration maps to throttle; negative maps to brake. This controller never commands both simultaneously.

Defaults: target speed 12 m/s; proportional gain 1.5. Target speed cannot exceed vehicle maximum. The controller does not anticipate upcoming curvature or calculate braking distance.

## 5. Combined Agent
`compute_control(track, state)` computes steering and longitudinal controls and returns immutable `VehicleControl`. It is stateless and deterministic for identical inputs/configuration.

## 6. Headless Experiment
Run:
```powershell
python scripts/run_classical_baseline.py
```
An initial successful default-oval run reported track length about 224.06 m, 1,197 steps, 19.95 s simulated time, 11.23 m/s average speed, 12 m/s maximum/target speed and approximately 100.13% progress. This is one smoke/baseline observation. Repeatability and multiple circuits are required before formal comparison.

## 7. Fair Comparison
Classical and PPO agents must share track/start distributions, vehicle dynamics, timestep, off-track semantics, time limits, evaluation tracks and completion/metric definitions. Record controller settings. Avoid tuning on held-out test circuits.

## 8. Future Baselines
Random action policy; progress-aware controller; curvature-aware lookahead and braking; multi-track evaluation of a fixed classical configuration.
