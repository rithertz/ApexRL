# ApexRL — Project Roadmap

## 1. Project Timeline

**Project period:** December 2026 – April 2027

The roadmap is divided into six development phases. Each phase has
specific deliverables and completion criteria.

## 2. Development Phases

### Phase 0 — Repository and Environment Foundation

**Status:** Completed

- [x] Establish Python 3.12 environment.
- [x] Install core project dependencies.
- [x] Initialize Git repository.
- [x] Establish source package structure.
- [x] Configure pytest and Ruff.
- [x] Configure GitHub Actions CI.
- [x] Create initial project charter.
- [x] Push repository to GitHub.
- [x] Add teammate as collaborator.

### Phase 1 — Technical Foundations

**Status:** Core foundations implemented; integration design continues

Tasks:

- [ ] Finalize project roadmap.
- [x] Define and implement vehicle state, configuration and kinematic bicycle dynamics.
- [x] Define and implement validated closed-track geometry and derived boundaries.
- [x] Implement stateless projection and stateful progress tracking.
- [x] Specify ray sensors and implement configuration, result models and ray/segment intersection primitives.
- [ ] Define observation space.
- [ ] Define continuous action space.
- [ ] Design reward function.
- [ ] Define episode termination conditions.
- [ ] Finalize software architecture.
- [ ] Define module interfaces.
- [ ] Establish experimental protocol.

Completion criteria:

- Technical specification documented.
- Major architectural decisions recorded.
- Initial implementation tasks identified.

### Phase 2 — Custom Racing Simulator

**Target:** January 2027

Tasks:

- [ ] Implement track geometry.
- [ ] Implement vehicle state and dynamics.
- [ ] Implement steering, throttle and braking.
- [ ] Implement track boundary detection.
- [ ] Implement track-relative progress calculation.
- [ ] Implement ray-based sensors.
- [ ] Implement Pygame rendering.
- [ ] Create initial hand-designed circuits.
- [ ] Add unit and integration tests.

Completion criteria:

- A vehicle can be controlled in the simulator.
- The vehicle can complete a racing circuit.
- Track boundaries and sensors function correctly.
- Simulation can run without RL training.

### Phase 3 — Gymnasium Environment Integration

**Target:** Late January – February 2027

Tasks:

- [ ] Implement Gymnasium environment.
- [ ] Define observation and action spaces.
- [ ] Implement reward calculation.
- [ ] Implement episode termination and truncation.
- [ ] Validate environment using Gymnasium tools.
- [ ] Implement random-action baseline.
- [ ] Implement a simple heuristic baseline.
- [ ] Benchmark simulation performance.

Completion criteria:

- Environment passes validation.
- Episodes can be executed programmatically.
- Baseline agents can interact with the environment.

### Phase 4 — Reinforcement Learning Training

**Target:** February 2027

Tasks:

- [ ] Integrate Stable-Baselines3 PPO.
- [ ] Establish reproducible training configurations.
- [ ] Configure TensorBoard monitoring.
- [ ] Train initial agent.
- [ ] Evaluate trained checkpoints.
- [ ] Analyse learning curves.
- [ ] Tune hyperparameters where necessary.

Completion criteria:

- PPO agent demonstrates learned racing behaviour.
- Training and evaluation are reproducible.
- Model checkpoints can be loaded and visualised.

### Phase 5 — Generalisation and Experimental Evaluation

**Target:** February – March 2027

Tasks:

- [ ] Establish training track distribution.
- [ ] Generate procedural track variations.
- [ ] Establish unseen evaluation tracks.
- [ ] Measure completion rate and lap time.
- [ ] Measure average speed and off-track events.
- [ ] Compare training and unseen-track performance.
- [ ] Investigate robustness to changed conditions.
- [ ] Analyse and document experimental results.

Completion criteria:

- Generalisation experiments completed.
- Results are reproducible.
- Research question can be addressed using experimental evidence.

### Phase 6 — Final Integration and Submission

**Target:** March – April 2027

Tasks:

- [ ] Integrate trained agent with visual application.
- [ ] Implement track and model selection.
- [ ] Improve demonstration interface.
- [ ] Finalize experimental analysis.
- [ ] Complete project documentation.
- [ ] Prepare final report.
- [ ] Prepare final demonstration.

Completion criteria:

- Complete standalone demonstration.
- Final experimental results documented.
- Project repository is organized and reproducible.
- Final academic submission is ready.

## 3. Team Responsibilities

### Simulation and Integration Lead

- Vehicle dynamics.
- Track system and generation.
- Sensor implementation.
- Gymnasium environment.
- Simulator testing and integration.
- Visualization and standalone application.
- Repository and documentation maintenance.

### RL Training and Experimentation Lead

- PPO training pipeline.
- GPU configuration.
- Hyperparameter experiments.
- Checkpoint management.
- Training and evaluation execution.
- Experimental analysis.

### Joint Responsibilities

- Technical decisions.
- Observation and reward design.
- Algorithm understanding.
- Code reviews.
- Experimental interpretation.
- Final report and demonstration.

## 4. Development Principles

- Complete and validate individual components before integration.
- Keep training separate from visual rendering.
- Support CPU-based development and GPU-based training.
- Use configuration files for experiment parameters.
- Maintain automated tests.
- Record significant architectural decisions.
- Preserve reproducibility of experiments.
- Review progress regularly.

## 5. Risk Management

| Risk | Mitigation |
|---|---|
| Vehicle physics instability | Start with a simplified kinematic model |
| Reward exploitation | Analyse trajectories and intermediate rewards |
| Slow training | Use headless simulation and GPU training |
| Poor generalisation | Train across diverse circuits |
| Integration problems | Define interfaces before parallel development |
| Time constraints | Prioritize a complete working PPO demonstration |

## 6. Current Project Status

**Phase 0 completed. Phase 1 foundations implemented; sensor orchestration and simulator integration remain in progress.**

The next priority is to complete and validate the ray-sensor measurement component, then integrate vehicle, track, progress and sensing into a headless fixed-step simulator before Gymnasium environment development.