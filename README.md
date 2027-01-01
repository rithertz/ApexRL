# ApexRL

**Learning Autonomous Racing Through Deep Reinforcement Learning in 2D Simulated Environments**

ApexRL is a two-person academic research and engineering project investigating autonomous racing with Deep Reinforcement Learning. It combines a custom top-down 2D racing simulator, a kinematic bicycle vehicle model, track-relative sensing, a Gymnasium-compatible environment and a planned PPO-based learning pipeline.

## Research objective

Investigate how effectively a Deep RL agent can learn autonomous racing strategies, and how training across diverse track configurations influences generalisation to unseen circuits.

## Current implementation status

### Implemented foundations
- Python 3.12 package structure, dependencies, pytest, Ruff and GitHub Actions CI.
- Immutable vehicle state/control/configuration and deterministic fixed-step kinematic bicycle dynamics.
- Validated closed-track geometry, derived boundaries, centreline projection and stateful progress tracking.
- Drivable-area containment, reusable oval preset and configurable ray sensing.
- Headless RacingSimulator with immutable snapshots and off-track termination.
- Pure Pursuit steering, proportional speed control, combined classical agent and headless baseline script.
- Camera, visual theme, Pygame renderer, HUD and interactive application layers.

### Gymnasium integration status
- **Implemented:** `RacingEnv` with normalized observations, continuous steering/throttle/brake actions, four-physics-step action repeat, progress-led reward with potential-based alignment shaping, one-lap success, off-track termination and time-limit truncation.
- **Implemented:** Gymnasium and Stable-Baselines3 compatibility checks, deterministic/lifecycle tests, random-action smoke tests and classical-controller integration coverage.
- **Implemented:** multi-episode evaluation metrics, policy evaluator and classical evaluation CLI.
- **Not yet implemented:** PPO training, checkpointing, TensorBoard training runs and procedural track generalisation.
- See [Gymnasium Environment Design](docs/03_technical_design/GYMNASIUM_ENVIRONMENT.md) and [Project Roadmap](docs/01_project_definition/PROJECT_ROADMAP.md).

The interactive application remains a manual/classical simulator demonstration; the Gymnasium environment is a separate headless training/evaluation interface.

## Running the interactive application

```powershell
python -m pip install -e ".[dev]"
python scripts/run_interactive.py
```

## Classical baseline

```powershell
python scripts/run_classical_baseline.py
```

The default oval experiment has produced a successful lap in approximately 19.95 seconds of simulated time, with approximately 11.23 m/s average speed and 12 m/s target/maximum speed. This is one initial engineering baseline observation, not a statistically established benchmark or evidence of learning.

## Architecture overview

- RacingSimulator: deterministic, fixed-step, headless episode mechanics.
- ApplicationSession: application lifecycle, scheduler, controller selection and snapshot orchestration without Pygame.
- PygameApplication: window lifecycle, input/event handling, camera presentation and rendering.
- Planned RacingEnv: Gymnasium lifecycle, observations, action conversion, reward and race-level episode semantics layered over RacingSimulator.

The simulator remains independent of Pygame and render cadence. Rendering consumes snapshots and presentation data; it never advances physics.

## Research approach

The initial learning algorithm is PPO through Stable-Baselines3, but PPO training is gated on Gymnasium environment correctness and reward validation. See [Gymnasium Environment Design](docs/03_technical_design/GYMNASIUM_ENVIRONMENT.md).

Evaluation will distinguish training-track performance from held-out and procedurally varied unseen-track performance. Planned metrics include completion rate, lap time, average speed, off-track termination, performance variance and reproducibility.

## Technology stack

Python 3.12, Pygame-ce, NumPy, Gymnasium, PyTorch, Stable-Baselines3, Matplotlib, TensorBoard, Pytest and Ruff. Core simulation is CPU-friendly and does not require CUDA.

## Repository guide

- src/apexrl/: production package.
- tests/: automated tests.
- scripts/: command-line experiments and interactive launcher.
- docs/01_project_definition/: charter and roadmap.
- docs/03_technical_design/: technical specifications.

Key documents: [Project Charter](docs/01_project_definition/PROJECT_CHARTER.md), [Roadmap](docs/01_project_definition/PROJECT_ROADMAP.md), [Simulator Design](docs/03_technical_design/SIMULATOR_DESIGN.md), [Gymnasium Environment Design](docs/03_technical_design/GYMNASIUM_ENVIRONMENT.md), [Agent Baselines](docs/03_technical_design/AGENT_BASELINES.md), [Visualization System](docs/03_technical_design/VISUALIZATION_SYSTEM.md).

## Development checks

```powershell
ruff format --check .
ruff check .
pytest -q
```

The latest user-reported local full-suite result for the Gymnasium/evaluation implementation was 1,428 passed with 41 warnings. GitHub Actions is configured to run on pushes to all branches; confirm the current run before treating the remote branch as CI-green. These are reported results, not a test run performed during this documentation update.

Keep simulation independent of rendering cadence. Record experiment configuration, seed and code revision. Use focused commits and reviewed pull requests. License: to be finalized.
