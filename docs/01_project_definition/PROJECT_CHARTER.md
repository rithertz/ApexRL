# ApexRL — Project Charter

## 1. Project Title

ApexRL: Learning Autonomous Racing Through Deep Reinforcement Learning in 2D Simulated Environments

## 2. Project Overview

ApexRL is a two-person academic research and engineering project focused on developing an autonomous racing agent using Deep Reinforcement Learning.

The project will implement a custom 2D top-down racing simulator, integrate it with the Gymnasium interface, train an autonomous agent using Proximal Policy Optimization (PPO), and evaluate its racing performance across different circuit configurations.

## 3. Research Question

How effectively can a Deep Reinforcement Learning agent learn autonomous racing strategies, and how does training across diverse track configurations influence its ability to generalise to unseen circuits?

## 4. Objectives

- Develop a custom 2D racing simulator.
- Implement a suitable simplified vehicle dynamics model.
- Design track geometry and track-generation mechanisms.
- Implement vehicle observations using state information and ray-based sensors.
- Develop a Gymnasium-compatible racing environment.
- Train an autonomous racing agent using PPO.
- Evaluate racing performance using measurable metrics.
- Investigate generalisation to previously unseen tracks.
- Develop a visual demonstration of the trained agent.

## 5. Core Scope

### Included

- Single-agent autonomous racing.
- Top-down 2D simulation.
- Kinematic bicycle vehicle model.
- Hand-designed racing circuits.
- Procedurally generated track variations.
- Continuous steering, throttle and braking actions.
- State-based and ray-sensor observations.
- PPO as the initial reinforcement learning algorithm.
- Evaluation on training and unseen circuits.

### Excluded from the initial scope

- 3D simulation.
- Multiplayer racing.
- Competing autonomous vehicles.
- Real-world vehicle deployment.
- Advanced image-based reinforcement learning.

These may be reconsidered as optional extensions if time and resources permit.

## 6. Initial Technical Direction

| Component | Planned approach |
|---|---|
| Simulator | Custom 2D simulator |
| Vehicle model | Kinematic bicycle |
| Rendering | Pygame-ce |
| Numerical operations | NumPy |
| RL interface | Gymnasium |
| Initial algorithm | PPO |
| RL framework | Stable-Baselines3 |
| Deep learning | PyTorch |
| Experiment tracking | TensorBoard |
| Testing | Pytest |
| Code quality | Ruff |

Detailed parameters and implementation decisions will be documented separately in the technical specification.

## 7. Evaluation

The project will investigate:

- Episode completion rate.
- Lap completion time.
- Average racing speed.
- Off-track events.
- Collision count, if applicable.
- Performance on unseen track configurations.

The experimental protocol and final metrics will be documented before formal training experiments.

## 8. Team Responsibilities

### Simulation and Integration Lead

- Vehicle physics.
- Track system and generation.
- Sensor implementation.
- Gymnasium environment.
- Integration and smoke testing.
- Visualisation and standalone demonstration.
- Repository maintenance and documentation.

### RL Training and Experimentation Lead

- PPO training pipeline.
- Hyperparameter configuration.
- GPU-based training.
- Checkpoint management.
- Evaluation runs.
- Learning-curve analysis.
- Generalisation and robustness experiments.

### Joint Responsibilities

- Reward and observation design.
- Algorithm understanding.
- Architecture decisions.
- Code reviews.
- Experimental interpretation.
- Final report and demonstration.

## 9. Development Principles

- Maintain reproducible experiments.
- Keep simulation independent of GPU availability.
- Separate training from visual rendering.
- Use configuration files instead of hardcoded experiment parameters.
- Test components independently.
- Document significant architectural decisions.
- Use Git branches and pull requests for collaboration.
- All commits are controlled by the project team.

## 10. Project Status\n\nThe repository foundation, vehicle model, track geometry/projection, progress tracker and ray-intersection foundations are implemented. Sensor orchestration, integrated simulator, Gymnasium environment, training and experimental evaluation remain future milestones. The roadmap is the status source of truth.\n