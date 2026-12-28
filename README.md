# ApexRL

**Learning Autonomous Racing Through Deep Reinforcement Learning in 2D Simulated Environments**

ApexRL is a two-person academic research and engineering project investigating autonomous racing with Deep Reinforcement Learning. The intended system combines a custom top-down 2D racing simulator, a kinematic vehicle model, track-relative sensing, a Gymnasium environment and PPO-based learning.

## Research objective

Investigate how effectively a Deep Reinforcement Learning agent can learn autonomous racing strategies, and how training across diverse track configurations influences generalisation to unseen circuits.

## Current implementation status

The repository is being developed incrementally. The following foundations are implemented:

- Python 3.12 project structure, dependency configuration and GitHub Actions CI.
- Immutable vehicle state/control/configuration and deterministic kinematic bicycle dynamics.
- Validated closed-track geometry and derived boundaries.
- Stateless centreline projection with candidate preservation.
- Stateful progress tracking with forward/reverse progress, seam continuity, ambiguity and rejection diagnostics.
- Ray-sensor configuration, immutable result models and ray/segment intersection geometry.

The complete ray-sensor orchestration, integrated racing simulator, Gymnasium environment, PPO training pipeline, procedural track generator and standalone demonstration remain planned work. Specifications describe intended contracts; they do not imply that downstream features are already integrated.

## Technology stack

Python 3.12, Pygame-ce, NumPy, Gymnasium, PyTorch, Stable-Baselines3, Matplotlib, TensorBoard, Pytest and Ruff.

## Repository guide

- `src/apexrl/`: production package.
- `tests/`: automated tests.
- `docs/`: project charter, roadmap and technical specifications.
- `configs/`: environment, track, evaluation and training configuration.
- `tracks/`: hand-designed and generated track assets.
- `experiments/`, `results/`, `checkpoints/`, `logs/`: experiment artefacts.

See [Project Charter](docs/01_project_definition/PROJECT_CHARTER.md), [Project Roadmap](docs/01_project_definition/PROJECT_ROADMAP.md) and the technical specifications in `docs/03_technical_design/`.

## Development checks

```powershell
python -m pip install -e ".[dev]"
ruff format --check .
ruff check .
pytest -v
```

## Team

Two-person academic Reinforcement Learning project.

## License

To be finalised.
