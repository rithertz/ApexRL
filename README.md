# ApexRL

**Learning Autonomous Racing Through Deep Reinforcement Learning in 2D Simulated Environments**

ApexRL is a two-person academic research and engineering project investigating autonomous racing with Deep Reinforcement Learning. The intended end-to-end system combines a custom top-down 2D racing simulator, a kinematic bicycle vehicle model, track-relative sensing, a Gymnasium environment and PPO-based learning.

## Research objective

Investigate how effectively a Deep Reinforcement Learning agent can learn autonomous racing strategies, and how training across diverse track configurations influences generalisation to unseen circuits.

## Current implementation status (`develop`)

### Implemented foundations
- Python 3.12 package structure, dependencies, pytest, Ruff and GitHub Actions CI.
- Immutable vehicle state/control/configuration and deterministic fixed-step kinematic bicycle dynamics.
- Validated closed-track geometry, derived boundaries, centreline projection and projection candidates.
- Stateful progress tracking with forward/reverse progress, seam continuity, lap indexing, ambiguity and rejection diagnostics.
- Drivable-area point containment and a reusable oval-track preset.
- Stateless ray/segment intersection and configurable ray measurement across both track boundaries.
- Headless `RacingSimulator` composing vehicle, track, progress and sensors into immutable snapshots.
- Pure Pursuit steering, proportional speed control and a combined classical racing agent.
- Headless classical baseline experiment script.
- Visualization camera and Pygame drawing primitives for track, vehicle, trajectory, Pure Pursuit target diagnostics and measured sensor rays.

### Still outstanding
The main interactive Pygame application, Gymnasium environment, final observation/action/reward contracts, PPO training pipeline, procedural track generator and formal generalisation experiments are not yet implemented. Drawing primitives are not a complete interactive simulator application.

The `main` branch may lag behind `develop` until reviewed pull requests are merged. Check the branch and commit before relying on this status.

## Research approach

The initial learning algorithm is PPO through Stable-Baselines3. The planned observation combines vehicle state, track-relative progress and normalized ray distances. The action space is continuous steering, throttle and braking. Observation bounds, reward terms, episode semantics and action-repeat behaviour must be specified and validated during Gymnasium integration; they are not implicit in the current simulator.

Evaluation will distinguish training-track performance from held-out and procedurally varied unseen-track performance. Planned metrics include completion rate, lap time, average speed, off-track termination, performance variance and reproducibility.

## Classical baseline

Run from the repository root:

```powershell
python -m pip install -e ".[dev]"
python scripts/run_classical_baseline.py
```

The default oval experiment has produced a successful lap in approximately 19.95 seconds of simulated time, with approximately 11.23 m/s average speed and 12 m/s target/maximum speed. This is one initial engineering baseline observation, not a statistically established benchmark or evidence of learning. Repeatability and multi-track performance remain to be measured.

## Technology stack

Python 3.12, Pygame-ce, NumPy, Gymnasium, PyTorch, Stable-Baselines3, Matplotlib, TensorBoard, Pytest and Ruff. Core simulation is CPU-friendly and does not require CUDA.

## Repository guide

- `src/apexrl/`: production package.
- `tests/`: automated tests.
- `scripts/`: command-line experiments.
- `docs/01_project_definition/`: charter and roadmap.
- `docs/03_technical_design/`: technical specifications.
- `configs/`, `tracks/`, `experiments/`, `results/`, `checkpoints/`, `logs/`: configuration and experiment assets as their workflows are implemented.

Key documents: [Project Charter](docs/01_project_definition/PROJECT_CHARTER.md), [Roadmap](docs/01_project_definition/PROJECT_ROADMAP.md), [Simulator Design](docs/03_technical_design/SIMULATOR_DESIGN.md), [Agent Baselines](docs/03_technical_design/AGENT_BASELINES.md), [Visualization System](docs/03_technical_design/VISUALIZATION_SYSTEM.md).

## Development checks

```powershell
ruff format --check .
ruff check .
pytest -q
```

Keep simulation independent of rendering cadence. Record experiment configuration, seed and code revision. Use focused commits and reviewed pull requests. License: to be finalized.
