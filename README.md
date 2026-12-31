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
- Immutable camera transformations and a stateful `CameraRig` supporting overview/follow framing, heading-aware follow rotation, smoothing, independent bounded zoom, camera interpolation and viewport resizing.
- Immutable Apex visual theme tokens for semantic palette, typography and spacing.
- Pygame drawing primitives and a `SimulationRenderer` composing track, trajectory, sensor, Pure Pursuit diagnostic and vehicle drawing.
- `HUDRenderer` for live speed, lap progress, elapsed simulation time, step count, application modes, lifecycle status and optional render FPS.
- Application configuration, lifecycle and driving/camera mode state, fixed-step wall-time scheduling and stateless keyboard-to-control translation.
- Headless `ApplicationSession` orchestration for manual/classical control, pause/resume/reset, mode switching, snapshots and bounded trajectory history.
- Interactive `PygameApplication` with event handling, manual/classical driving, camera controls, resize handling, rendering and resource cleanup.
- Desktop launcher at `scripts/run_interactive.py`.

### Still outstanding
- Gymnasium environment and final observation/action/reward contracts.
- PPO training and evaluation pipeline.
- Procedural track generator and formal generalisation experiments.
- Integration of a trained policy into the interactive application.

The current interactive application is a manual/classical simulator demonstration. It is not yet an RL training interface, and no learned policy is claimed.

## Running the interactive application

From the repository root, install the package and development dependencies if needed:

```powershell
python -m pip install -e ".[dev]"
python scripts/run_interactive.py
```

Controls:

| Input | Action |
|---|---|
| W / Up Arrow | Accelerate |
| S / Down Arrow | Brake |
| A / Left Arrow | Steer left |
| D / Right Arrow | Steer right |
| Space | Pause / resume |
| R | Reset simulation and overview camera |
| Tab | Switch manual / classical driving |
| C | Toggle overview / follow camera |
| V | Toggle sensor rays |
| T | Toggle trajectory |
| P | Toggle Pure Pursuit diagnostics |
| Mouse wheel | Zoom active camera |
| Esc | Exit |

The window starts maximized by default and can be resized. The application uses a fixed-step scheduler to keep physics updates separate from render cadence. The desktop loop is capped by the configured render FPS; headless simulator use does not require real-time rendering.

## Classical baseline

Run from the repository root:

```powershell
python scripts/run_classical_baseline.py
```

The default oval experiment has produced a successful lap in approximately 19.95 seconds of simulated time, with approximately 11.23 m/s average speed and 12 m/s target/maximum speed. This is one initial engineering baseline observation, not a statistically established benchmark or evidence of learning. Repeatability and multi-track performance remain to be measured.

## Architecture overview

- `RacingSimulator`: deterministic, fixed-step, headless episode mechanics.
- `ApplicationSession`: application lifecycle, scheduler, controller selection and snapshot orchestration without Pygame.
- `PygameApplication`: window lifecycle, input/event handling, camera presentation and rendering.
- `Camera` / `CameraRig`: immutable coordinate transforms and stateful overview/follow camera management.
- `SimulationRenderer` / `HUDRenderer`: read-only visual presentation.

The simulator remains independent of Pygame and render cadence. The application session executes the scheduled physics steps; rendering consumes the resulting snapshots and presentation data.

## Research approach

The initial learning algorithm is PPO through Stable-Baselines3. The planned observation combines vehicle state, track-relative progress and normalized ray distances. The action space is continuous steering, throttle and braking. Observation bounds, reward terms, episode semantics and action-repeat behaviour must be specified and validated during Gymnasium integration; they are not implicit in the current simulator.

Evaluation will distinguish training-track performance from held-out and procedurally varied unseen-track performance. Planned metrics include completion rate, lap time, average speed, off-track termination, performance variance and reproducibility.

## Technology stack

Python 3.12, Pygame-ce, NumPy, Gymnasium, PyTorch, Stable-Baselines3, Matplotlib, TensorBoard, Pytest and Ruff. Core simulation is CPU-friendly and does not require CUDA.

## Repository guide

- `src/apexrl/`: production package.
- `tests/`: automated tests.
- `scripts/`: command-line experiments and interactive launcher.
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

The latest reported local full-suite result after interactive application integration was **1,261 passed**. GitHub Actions CI also completed successfully for the current `develop` head at the documentation baseline. Re-run these checks after any subsequent code changes.

Keep simulation independent of rendering cadence. Record experiment configuration, seed and code revision. Use focused commits and reviewed pull requests. License: to be finalized.
