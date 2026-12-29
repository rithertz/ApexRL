# ApexRL — Project Roadmap

**Project period:** December 2026 – April 2027  
**Status basis:** implementation on the `develop` branch at the documentation update commit. A checked item denotes delivered code, not merely a proposed design.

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
- [x] Drivable-area point containment.
- [x] Reusable oval preset.
- [x] Ray/segment intersection and stateless measurement orchestration.
- [x] Regression tests and CI.
- [ ] Define final Gymnasium observation/action/reward contracts (Phase 3).

## Phase 2 — Custom Racing Simulator
**Status: Headless simulator, classical baseline, visualization components and application scheduling foundation implemented; interactive application pending.**

### Simulation and classical baseline
- [x] Fixed-step headless `RacingSimulator`.
- [x] Immutable simulation snapshots and off-track termination reason.
- [x] Vehicle, track containment, progress and sensor integration.
- [x] Oval preset.
- [x] Pure Pursuit steering and proportional speed controller.
- [x] Combined classical racing agent.
- [x] Headless classical baseline script.

### Visualization and application foundation
- [x] Immutable camera transformations and overview framing.
- [x] `CameraRig` overview/follow framing, bounded zoom, cursor-anchored zoom and viewport resizing.
- [x] Immutable semantic visual theme (palette, typography and spacing).
- [x] Track, vehicle and trajectory drawing.
- [x] Pure Pursuit target diagnostics.
- [x] Sensor-ray rendering from supplied sensor readings.
- [x] `SimulationRenderer` composition and defined draw order.
- [x] `HUDRenderer` for speed, lap progress, time, step count, modes, lifecycle status and optional FPS.
- [x] Validated application/timing configuration and application lifecycle/mode state.
- [x] Fixed-step wall-time scheduler with frame-delta clamping, catch-up limit, dropped-step accounting, pause handling and interpolation alpha.
- [x] Stateless keyboard-state translation to normalized `VehicleControl` (WASD and arrow-key aliases; opposing steering keys cancel).
- [ ] Interactive Pygame application/window and event loop.
- [ ] Application runner/session orchestration connecting input, scheduler, simulator, agent and renderer.
- [ ] Pause/resume/reset and display controls wired into the application.
- [ ] Live classical-agent demonstration and complete telemetry presentation.
- [ ] Additional hand-designed circuits.
- [ ] Repeatability runs and recorded baseline series.
- [ ] Consider transactional exception safety for simulator step.

**Architecture constraint:** the scheduler does not own or advance the simulator; the future runner must execute each scheduled physics step. Rendering remains a read-only operation over snapshots and presentation diagnostics.

**Exit criterion:** complete visual simulation with manual and classical-agent operation, repeatable classical-agent lap and documented baseline.

## Phase 3 — Gymnasium Environment Integration
**Status: Not started**
- [ ] Finalize observation feature order, dtype, normalization and bounds.
- [ ] Define continuous action space and mapping to `VehicleControl`.
- [ ] Define reward terms and anti-exploitation checks.
- [ ] Define termination versus time-limit truncation.
- [ ] Implement seeded `reset(seed, options)` and Gymnasium `step()`.
- [ ] Validate with Gymnasium environment checker.
- [ ] Add random-action and heuristic environment baselines.
- [ ] Benchmark headless throughput and memory.

**Exit criterion:** seeded programmatic episodes pass Gymnasium validation without rendering.

## Phase 4 — Reinforcement Learning Training
**Status: Not started**
- [ ] Integrate Stable-Baselines3 PPO.
- [ ] Establish CPU-compatible rollout and batch defaults.
- [ ] Record hyperparameters and training seeds.
- [ ] Configure TensorBoard, checkpoints and resume.
- [ ] Train an initial policy.
- [ ] Evaluate fixed deterministic episodes and analyze learning curves.

**Exit criterion:** repeatable improvement over random policy and loadable evaluation checkpoints.

## Phase 5 — Generalisation and Experimental Evaluation
**Status: Not started**
- [ ] Define training, validation and held-out test track sets.
- [ ] Implement seeded procedural variations with validity constraints.
- [ ] Prevent train/test geometry leakage.
- [ ] Evaluate multiple training and test seeds.
- [ ] Measure completion, lap time, speed and off-track events.
- [ ] Compare random, classical and PPO agents.
- [ ] Compare in-distribution and unseen-track performance.
- [ ] Analyze failures and report aggregate statistics/uncertainty.

**Exit criterion:** research question answered with reproducible evidence.

## Phase 6 — Final Integration and Submission
**Status: Not started**
- [ ] Integrate trained policy with visual application.
- [ ] Add track/model selection and telemetry.
- [ ] Finalize analysis, plots, report and presentation.
- [ ] Verify clean-environment setup and reproducibility.
- [ ] Rehearse final demonstration.

## Milestone Ledger

| Capability | Commit on `develop` |
|---|---|
| Track containment | `2cff719` |
| Headless simulator | `859efcc` |
| Oval preset | `4e447d3` |
| Pure Pursuit | `a10b343` |
| Speed controller/classical agent | `795beb1` |
| Visualization primitives | `5c067e7` |
| Classical baseline script | `6fb630d` |
| CameraRig, theme, renderer, HUD and application foundation | `d247486` |
| Keyboard input translation and HUD lifecycle/validation hardening | `92aedde` |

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
1. Build the application runner/event loop that connects keyboard input, application state, scheduler, simulator, classical agent, camera, renderer and HUD.
2. Wire pause/resume, reset, driving-mode selection, camera mode, zoom and window resize handling.
3. Demonstrate manual and classical driving in the interactive application.
4. Repeat the classical baseline and record variability.
5. Finalize Gymnasium observation, action, reward and episode semantics.
6. Implement and validate Gymnasium before PPO training.
