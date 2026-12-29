# ApexRL — Vehicle Dynamics Specification

**Status:** Implemented and unit-tested.  
**Implementation:** `src/apexrl/vehicle/`  
**Tests:** `tests/vehicle/`

## 1. Purpose
Defines the implemented deterministic, forward-only kinematic bicycle model. It is computationally inexpensive and independent of rendering; it is not a high-fidelity tyre model.

## 2. Coordinate Convention
World +X right, +Y up; heading zero along +X; positive heading counterclockwise; angles in radians. Vehicle position is the rear-axle midpoint. Screen-coordinate inversion belongs to visualization.

## 3. State
[
s_t=[x_t,y_t,	heta_t,v_t,delta_t]
]
Position is metres, heading/steering radians, speed m/s. `VehicleState` is immutable; speed is nonnegative; heading is normalized to [-π,π).

## 4. Default VehicleConfig

| Parameter | Default |
|---|---:|
| Wheelbase | 2.5 m |
| Maximum steering angle | 30° |
| Maximum steering rate | 120°/s |
| Maximum speed | 25 m/s |
| Maximum acceleration | 5 m/s² |
| Maximum braking deceleration | 9 m/s² |
| Physics frequency | 60 Hz |
| Timestep | 1/60 s |

These are configurable simulation values, not calibrated real-vehicle specifications.

## 5. Controls
[
u=[u_s,u_{mathrm{throttle}},u_{mathrm{brake}}]
]
Steering lies in [-1,1], throttle/brake in [0,1]. Steering maps to target angle (u_sdelta_{max}). Longitudinal acceleration is (a=u_ta_{max}-u_bb_{max}). Low-level dynamics clamps inputs; simultaneous throttle and brake are permitted. The classical speed controller does not issue both.

## 6. Steering Rate Limit
[
Deltadelta_{max}=dot{delta}_{max}Delta t
]
The target steering change is clamped to this interval, and resulting steering is clamped to configured angle limits.

## 7. Kinematic Bicycle Equations
[
dot{x}=vcos	heta,quad dot{y}=vsin	heta,quad
dot{	heta}=rac{v}{L}	andelta,quad dot{v}=a
]
No tyre slip or tyre-force model is included.

## 8. Numerical Integration
The implementation uses explicit Forward Euler:
[
x_{t+1}=x_t+v_tcos	heta_tDelta t
]
[
y_{t+1}=y_t+v_tsin	heta_tDelta t
]
[
	heta_{t+1}=operatorname{normalize}(	heta_t+rac{v_t}{L}	andelta_tDelta t)
]
[
v_{t+1}=operatorname{clip}(v_t+a_tDelta t,0,v_{max})
]
Position and heading use the beginning-of-step speed, heading and steering angle. The newly calculated speed and rate-limited steering are stored for the next step. This ordering is part of the reproducibility contract.

## 9. Software Architecture
- `vehicle_config.py`: immutable physical parameters/validation.
- `dynamics.py`: pure transition function and state/control models.
- `vehicle.py`: stateful update/reset wrapper.
- `__init__.py`: exports.

No Pygame, Gymnasium or Stable-Baselines3 dependency belongs in this package.

## 10. Verification
Tests cover initialization, straight motion, steering signs, zero speed, acceleration/braking, speed/steering/rate limits, heading normalization, invalid inputs and deterministic transitions. The model is also exercised through simulator and baseline integration.

## 11. Limitations
Forward-only; no reverse, tyre slip/forces, suspension, drag, lateral grip constraint, or collision footprint. A future grip model must be a separately documented model revision and evaluated against the baseline.
