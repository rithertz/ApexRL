# ApexRL — Vehicle Dynamics Specification

**Project:** ApexRL — Learning Autonomous Racing Through Deep Reinforcement Learning in 2D Simulated Environments
**Document:** Vehicle Dynamics Specification
**Version:** 0.1
**Status:** Initial implementation specification

## 1. Purpose

This document defines the initial vehicle dynamics model, vehicle state, control inputs, physical parameters, coordinate convention and numerical integration approach used by ApexRL.

The vehicle model must be deterministic, computationally inexpensive and independent of the rendering system. It must support both headless RL training and interactive simulation.

The initial implementation uses a kinematic bicycle model.

## 2. Coordinate convention

ApexRL uses a conventional two-dimensional Cartesian world coordinate system.

- Positive X points right.
- Positive Y points up.
- Heading zero points along positive X.
- Positive heading is counterclockwise.
- All internal angles are represented in radians.
- Vehicle position represents the midpoint of the rear axle.

Pygame screen coordinates are handled exclusively by the rendering layer.

The renderer converts world coordinates to screen coordinates using a configurable pixels-per-metre scale and vertical-axis inversion.

## 3. Vehicle state

The vehicle state is:

\[
s_t = [x_t, y_t, \theta_t, v_t, \delta_t]
\]

Where:

| Variable | Description | Unit |
|---|---|---|
| \(x\) | Rear axle midpoint X coordinate | m |
| \(y\) | Rear axle midpoint Y coordinate | m |
| \(\theta\) | Vehicle heading | rad |
| \(v\) | Forward velocity | m/s |
| \(\delta\) | Front-wheel steering angle | rad |

The steering angle is part of the physical state because steering changes are rate-limited.

The vehicle is forward-only. Velocity must remain nonnegative.

Heading is normalised to the interval \([-\pi,\pi)\).

## 4. Vehicle configuration

Initial parameters:

| Parameter | Symbol | Initial value |
|---|---|---:|
| Wheelbase | \(L\) | 2.5 m |
| Maximum steering angle | \(\delta_{\max}\) | 30° |
| Maximum steering rate | \(\dot{\delta}_{\max}\) | 120°/s |
| Maximum speed | \(v_{\max}\) | 25 m/s |
| Maximum acceleration | \(a_{\max}\) | 5 m/s² |
| Maximum braking deceleration | \(b_{\max}\) | 9 m/s² |
| Physics frequency | \(f\) | 60 Hz |
| Physics timestep | \(\Delta t\) | 1/60 s |

These are configurable simulation parameters and are not calibrated specifications for a real vehicle.

Angular parameters must be converted to radians when used by the dynamics calculations.

## 5. Control inputs

The vehicle accepts three continuous controls:

\[
u = [u_s, u_{\text{throttle}}, u_{\text{brake}}]
\]

Their valid ranges are:

| Input | Range |
|---|---|
| Steering | [-1, 1] |
| Throttle | [0, 1] |
| Brake | [0, 1] |

Steering maps to a target steering angle:

\[
\delta_{\text{target}} = u_s \delta_{\max}
\]

Throttle and brake determine longitudinal acceleration:

\[
a = u_{\text{throttle}}a_{\max} - u_{\text{brake}}b_{\max}
\]

Simultaneous throttle and brake inputs are initially permitted.

## 6. Steering dynamics

Steering cannot change instantaneously.

The maximum permitted steering change per timestep is:

\[
\Delta\delta_{\max} = \dot{\delta}_{\max}\Delta t
\]

The steering update is:

\[
\delta_{t+1} =
\operatorname{clip}\left(
\delta_t +
\operatorname{clip}\left(
\delta_{\text{target}}-\delta_t,
-\Delta\delta_{\max},
\Delta\delta_{\max}
\right),
-\delta_{\max},
\delta_{\max}
\right)
\]

This ensures that steering remains within its configured limits and respects the maximum steering rate.

## 7. Kinematic bicycle model

The continuous equations are:

\[
\dot{x}=v\cos\theta
\]

\[
\dot{y}=v\sin\theta
\]

\[
\dot{\theta}=\frac{v}{L}\tan\delta
\]

\[
\dot{v}=a
\]

The model assumes no lateral tyre slip and does not explicitly simulate tyre forces.

## 8. Numerical integration

The initial implementation uses explicit Forward Euler integration.

Position:

\[
x_{t+1}=x_t+v_t\cos\theta_t\Delta t
\]

\[
y_{t+1}=y_t+v_t\sin\theta_t\Delta t
\]

Heading:

\[
\theta_{t+1}=
\theta_t+\frac{v_t}{L}\tan\delta_t\Delta t
\]

Velocity:

\[
v_{t+1}=
\operatorname{clip}(v_t+a_t\Delta t,0,v_{\max})
\]

Steering:

\[
\delta_{t+1}=
\operatorname{clip}\left(
\delta_t+
\operatorname{clip}(
\delta_{\text{target}}-\delta_t,
-\dot{\delta}_{\max}\Delta t,
\dot{\delta}_{\max}\Delta t),
-\delta_{\max},\delta_{\max}
\right)
\]

All position and heading updates use the state at the beginning of the timestep. The new velocity and steering angle are stored for the next update.

## 9. Update sequence

Each physics update must:

1. Validate the control input and timestep.
2. Clamp controls to their valid ranges.
3. Calculate target steering angle.
4. Calculate rate-limited steering change.
5. Calculate longitudinal acceleration.
6. Calculate new position using current velocity and heading.
7. Calculate new heading using current velocity and steering angle.
8. Calculate new velocity and enforce speed limits.
9. Store the new steering angle.
10. Normalise heading.
11. Update the vehicle state.

The integration sequence must remain consistent between implementations.

## 10. Initial assumptions and limitations

The initial model:

- Supports forward motion only.
- Does not model reverse driving.
- Does not model tyre slip.
- Does not model aerodynamic drag.
- Does not model suspension.
- Does not model individual wheel dynamics.
- Does not inherently enforce realistic lateral grip limits.

A simple speed-dependent lateral acceleration or grip constraint may be considered in a later extension.

Any such extension must be documented and evaluated separately from the initial baseline model.

## 11. Software architecture

The initial vehicle package is organised as:

```text
apexrl/
└── vehicle/
    ├── __init__.py
    ├── vehicle_config.py
    ├── dynamics.py
    └── vehicle.py
```

Responsibilities:

- `vehicle_config.py`: configurable vehicle parameters and validation.
- `dynamics.py`: mathematical state-transition calculations.
- `vehicle.py`: vehicle state and public update interface.
- `__init__.py`: public package exports.

The vehicle package must not depend on Pygame, Gymnasium or Stable-Baselines3.

## 12. Verification requirements

The implementation must pass tests for:

1. Vehicle initialisation.
2. Straight-line movement.
3. Positive and negative steering.
4. Zero-speed behaviour.
5. Throttle acceleration.
6. Braking deceleration.
7. Maximum speed enforcement.
8. Maximum steering-angle enforcement.
9. Maximum steering-rate enforcement.
10. Heading normalisation.
11. Invalid input handling.
12. Deterministic state transitions.

The physics implementation must be tested independently before integration with the track system or RL environment.
