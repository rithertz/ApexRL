# ApexRL — Project Charter

## 1. Project Title
**ApexRL: Learning Autonomous Racing Through Deep Reinforcement Learning in 2D Simulated Environments**

## 2. Project Overview
ApexRL is a two-person academic research and engineering project focused on a single-agent autonomous racing system using Deep Reinforcement Learning. The intended end-to-end system consists of a custom top-down 2D racing simulator, simplified vehicle dynamics, track geometry and sensing, a Gymnasium-compatible environment, PPO training, controlled evaluation and a visual demonstration.

The project is developed in layers. Deterministic simulation foundations, a classical controller baseline and an interactive Pygame application now exist on `develop`; the learning environment and training pipeline remain future work.

## 3. Research Question
How effectively can a Deep Reinforcement Learning agent learn autonomous racing strategies, and how does training across diverse track configurations influence its ability to generalise to unseen circuits?

## 4. Objectives
1. Develop a deterministic custom 2D racing simulator.
2. Implement and validate a computationally inexpensive vehicle model.
3. Represent closed circuits, drivable boundaries and track-relative progress.
4. Provide vehicle-state and ray-based observations.
5. Establish a reproducible classical controller baseline.
6. Develop a Gymnasium environment with explicit observation, action, reward and episode contracts.
7. Train an autonomous racing agent using PPO.
8. Evaluate learning with measurable, reproducible metrics.
9. Investigate generalisation to held-out and procedurally varied circuits.
10. Deliver a visual demonstration and technical report.

## 5. Scope
**Included:** single-agent top-down 2D racing; kinematic bicycle dynamics; hand-designed circuits and later procedural variation; continuous steering/throttle/braking; state and ray observations; PPO as initial learning algorithm; classical and random baselines; held-out track evaluation.

**Excluded initially:** 3D, multiplayer/opponent racing, real-world deployment, image-based RL, high-fidelity tyre/suspension/aerodynamic simulation.

## 6. Technical Direction and Status

| Component | Direction | Current state on `develop` |
|---|---|---|
| Vehicle | Kinematic bicycle | Implemented/tested |
| Track | Closed centreline and boundaries | Implemented/tested |
| Progress | Temporal projection and lap index | Implemented/tested |
| Sensor | Configurable boundary rays | Implemented/tested |
| Simulator | Fixed-step 2D engine | Headless simulator implemented |
| Classical control | Pure Pursuit + speed control | Implemented; baseline script |
| Visualization | Pygame-ce | Renderer, HUD, interactive application and launcher implemented |
| Application orchestration | Session + fixed-step scheduler | Implemented; manual/classical control and lifecycle operations |
| RL interface | Gymnasium | Not implemented |
| Learning | PPO / Stable-Baselines3 | Training pipeline not implemented |
| Evaluation | Reproducible multi-track protocol | Planned |

## 7. Evaluation
Planned metrics include episode completion rate, lap time, average/maximum speed, off-track termination rate, progress, variance across seeds and held-out track performance. Formal comparisons must use fixed evaluation conditions and multiple seeds. A single successful lap is an engineering smoke test, not evidence of robust learning.

## 8. Team Responsibilities
**Simulation and Integration:** vehicle, track, sensing, simulator, Gymnasium integration, visualization, tests and documentation.

**RL Training and Experimentation:** PPO pipeline, configurations, checkpoints, monitoring, evaluation and learning/generalisation analysis.

**Joint:** observation/reward design, algorithm understanding, architecture reviews, experimental interpretation and final report/demo.

## 9. Development Principles
- Keep simulation deterministic and independent of rendering cadence.
- Keep geometry/physics independent of Pygame and RL libraries.
- Separate environment semantics from simulator mechanics.
- Use explicit experiment configuration.
- Test components and integration boundaries.
- Record seeds, configuration, code revision and results.
- Maintain reviewed Git history.
- Keep CPU-only development viable; do not assume CUDA.

## 10. Project Status
On `develop`, repository foundation, vehicle dynamics, track geometry/containment, projection, progress tracking, ray measurement, headless simulator, oval preset, classical controller, baseline script, visualization components, application session and interactive Pygame application are implemented.

The Gymnasium environment, final observation/action/reward specification, PPO training, procedural generation and formal generalisation experiments remain outstanding. The [Project Roadmap](PROJECT_ROADMAP.md) is the operational status source of truth.
