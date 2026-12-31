# ApexRL — Project Roadmap

**Project period:** December 2026 – April 2027  
**Status basis:** checked items denote delivered implementation; design-approved items are distinguished from implemented code.

## Phase 0 — Repository and Environment Foundation
**Status: Complete**
- [x] Python 3.12 environment, package structure and dependencies.
- [x] Git repository and GitHub collaboration.
- [x] pytest, Ruff and GitHub Actions CI.
- [x] Project charter and documentation structure.

## Phase 1 — Technical Foundations
**Status: Complete for current low-level foundations**
- [x] Immutable vehicle state, control and configuration.
- [x] Deterministic kinematic bicycle dynamics.
- [x] Validated closed-track geometry and derived boundaries.
- [x] Stateless projection and candidate projections.
- [x] Stateful progress tracking, signed direction, seam continuity, lap index, ambiguity and rejection.
- [x] Drivable-area point containment, reusable oval preset and ray sensing.
- [x] Regression tests and CI.

## Phase 2 — Custom Racing Simulator
**Status: Headless simulator, classical baseline and interactive Pygame application implemented.**
- [x] Fixed-step headless RacingSimulator and immutable snapshots.
- [x] Vehicle, track containment, progress and sensor integration.
- [x] Pure Pursuit steering, proportional speed controller and combined classical agent.
- [x] Headless classical baseline script.
- [x] Camera, visual theme, track/vehicle/trajectory/sensor drawing, renderer and HUD.
- [x] Headless ApplicationSession and interactive PygameApplication.
- [x] Interactive application and camera/session automated tests.
- [ ] Additional hand-designed circuits.
- [ ] Repeatability runs and recorded baseline series.
- [ ] Consider transactional exception safety for simulator step.

## Phase 3 — Gymnasium Environment Integration
**Status: Core environment and evaluation implementation complete; final audit/CI and profiling remain.**

Design specification: [GYMNASIUM_ENVIRONMENT.md](../03_technical_design/GYMNASIUM_ENVIRONMENT.md).

### Approved environment contract
- [x] Define observation feature order, dtype, normalization and bounds.
- [x] Define continuous steering/throttle/brake action space and safe conversion.
- [x] Define four-physics-step action repeat.
- [x] Define progress-led reward and potential-based alignment shaping.
- [x] Define one-forward-lap success and off-track termination.
- [x] Define time-limit truncation and post-episode lifecycle.
- [x] Define deterministic fixed-start reset semantics and later seeded variation boundary.
- [x] Define episode metrics and validation gates.

### Implementation and validation
- [x] Inspect exact projection/sensor APIs and implement pure observation helpers.
- [x] Implement pure reward/potential helpers and reward edge-case tests.
- [x] Implement `RacingEnv.reset()` and `step()` with deterministic fixed-start semantics.
- [x] Implement action repeat and early-stop semantics.
- [x] Test lap success, off-track termination and time-limit truncation.
- [x] Test reset integrity and deterministic rollouts.
- [x] Validate with Gymnasium `check_env` and Stable-Baselines3 environment checker.
- [x] Add random-action smoke tests.
- [x] Evaluate the existing classical controller through the wrapper; add multi-episode evaluation metrics and a CLI.
- [x] Audit and complete the `info` telemetry contract (per-decision progress/physics ticks, terminal flags/reason, lap time and off-track event count).
- [ ] Profile headless throughput and memory on the target CPU.
- [ ] Record repeatability runs and the classical wrapper baseline in project documentation.

**Exit criterion:** core deterministic episodes pass Gymnasium/SB3 checks, reward behaviour is covered by tests, and the classical controller completes/evaluates through the wrapper without rendering. Final CI, telemetry audit and profiling remain before PPO.

## Phase 4 — Reinforcement Learning Training
**Status: Not started; blocked on remaining Phase 3 audit, CI and profiling items.**
- [ ] Integrate Stable-Baselines3 PPO.
- [ ] Establish CPU-compatible rollout and batch defaults.
- [ ] Record hyperparameters and training seeds.
- [ ] Configure TensorBoard, checkpoints and resume.
- [ ] Train an initial policy and evaluate fixed deterministic episodes.

## Phase 5 — Generalisation and Experimental Evaluation
**Status: Not started**
- [ ] Define training, validation and held-out test track sets.
- [ ] Implement seeded procedural variations with validity constraints.
- [ ] Prevent train/test geometry leakage.
- [ ] Evaluate multiple training and test seeds.
- [ ] Measure completion, lap time, speed and off-track events.
- [ ] Compare random, classical and PPO agents and analyze uncertainty.

## Phase 6 — Final Integration and Submission
**Status: Not started**
- [ ] Integrate trained policy with visual application.
- [ ] Add track/model selection and telemetry.
- [ ] Finalize analysis, plots, report and presentation.
- [ ] Verify clean-environment setup and reproducibility.
- [ ] Rehearse final demonstration.

## Milestone Ledger

| Capability | Commit on develop |
|---|---|
| Track containment | 2cff719 |
| Headless simulator | 859efcc |
| Oval preset | 4e447d3 |
| Pure Pursuit | a10b343 |
| Speed controller/classical agent | 795beb1 |
| Visualization primitives | 5c067e7 |
| Classical baseline script | 6fb630d |
| CameraRig, theme, renderer, HUD and application foundation | d247486 |
| Keyboard input translation and HUD lifecycle/validation hardening | 92aedde |
| Headless application session | 771d998 |
| Interactive Pygame application and desktop launcher | bd46b21 |

## Team Responsibilities
Simulation/integration: physics, tracks, sensing, simulator, Gymnasium, visualization, tests and docs.  
RL/experimentation: PPO, configs, checkpoints, monitoring, evaluation and analysis.  
Joint: observation/reward design, reviews, interpretation and final delivery.

## Risk Management

| Risk | Mitigation |
|---|---|
| Simplified physics limits realism | Document assumptions; add grip only if evaluation justifies it |
| Reward exploitation | Inspect reward components and trajectories |
| CPU training throughput | Profile environment before scaling PPO |
| Poor generalisation | Held-out circuits and controlled distributions |
| Integration defects | Explicit contracts and boundary tests |
| Time pressure | Prioritize complete PPO demonstration over optional realism |
| Weak conclusions | Multiple seeds and fixed evaluation conditions |

## Immediate Priorities
1. Complete the Gymnasium telemetry-contract audit and any resulting fixes.
2. Confirm green GitHub Actions on the feature branch.
3. Profile headless throughput and memory on the target CPU.
4. Record reproducible classical-controller evaluation results.
5. Begin PPO only after the Phase 3 exit criteria are closed.
