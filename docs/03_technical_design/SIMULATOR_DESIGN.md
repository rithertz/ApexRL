# ApexRL — Headless Racing Simulator Design

**Status:** Headless simulator and interactive application integration implemented; Gymnasium wrapper remains future work.  
**Implementation:** `src/apexrl/core/simulator.py`, `src/apexrl/models/simulation.py`, `src/apexrl/application/session.py`  
**Tests:** `tests/core/test_simulator.py`, `tests/models/test_simulation.py`, `tests/application/test_session.py`

## 1. Purpose and Boundary
`RacingSimulator` composes vehicle dynamics, track containment, stateful progress and stateless ray sensing into a deterministic fixed-step episode. It is the simulation engine for classical experiments and the Gymnasium environment.

It is deliberately headless. It does not create windows, process input, select a controller, calculate reward, define Gymnasium spaces or depend on an RL algorithm.

The interactive application is layered above it. `ApplicationSession` owns application-facing scheduling and controller selection, then calls the simulator for each scheduled physics step. `PygameApplication` owns the desktop event loop and rendering. Neither the simulator nor its physics timestep depends on the render cadence.

## 2. Responsibilities

| Component | Responsibility |
|---|---|
| `Track` | Immutable circuit geometry, boundaries, projection and containment |
| `Vehicle` | Stateful wrapper over vehicle state transitions |
| `ProgressTracker` | Temporal route progress and geometric lap index |
| `RaySensor` | Stateless boundary range measurements |
| `RacingSimulator` | Episode lifecycle and fixed-step orchestration |
| `SimulationSnapshot` | Immutable public view of a simulation instant |
| Agent | Produces `VehicleControl`; caller owns it |
| `ApplicationSession` | Schedules and executes simulation steps, selects manual/classical control and retains presentation history |
| `PygameApplication` | Window/input/event loop and rendering integration |
| Renderer | Read-only observer; never advances physics |

## 3. Construction
The constructor accepts a validated `Track` and optional `VehicleConfig`, `RaySensorConfig` and `ProgressConfig`. Omitted configurations receive defaults. Progress maximum speed must be at least the vehicle maximum speed. `dt` is derived from the vehicle physics frequency.

## 4. Reset Contract
`reset(initial_state=None, segment_index_hint=None)` starts an episode. Default spawn is the first centreline point, facing the first centreline segment, with zero speed and steering. A supplied state must be valid and its reference point must be inside the drivable region.

Reset builds replacement vehicle and progress objects locally, initializes progress, measures sensors and creates the initial snapshot before publishing the new episode. Thus a failed reset preserves the previous episode.

The initial snapshot has zero step count/time, is on-track, and has no termination reason.

## 5. Step Contract
`step(control)` advances exactly one physics timestep:
1. Validate control and initialized/non-terminated episode.
2. Check next elapsed time is finite.
3. Advance vehicle dynamics.
4. Check reference-point containment.
5. Update progress if on-track; otherwise preserve last accepted progress.
6. Measure sensors at the new state.
7. Increment step count/time and construct snapshot.
8. Publish the new snapshot.

Leaving the drivable region terminates with `TerminationReason.OFF_TRACK`. The final snapshot retains vehicle state and sensor readings; progress remains the last accepted state. A terminated episode must be reset before another step.

## 6. Snapshot Contract
The immutable `SimulationSnapshot` contains `step_count`, `elapsed_time`, `vehicle_state`, `progress_state`, `sensor_readings`, `on_track`, `terminated` and `termination_reason`. Consumers should use the snapshot rather than reach into mutable simulator internals.

## 7. Off-Track Semantics
Containment currently tests the vehicle reference point with `Track.contains_point()`. It does not test the full visual vehicle footprint, wheels, swept volume or collision geometry. A rendered body can overlap a boundary while its reference point remains within the road polygon. This is a known simplification, not full collision detection.

The simulator does not define race completion. ProgressTracker's lap index is a geometric wrap index, not a validated race-manager decision.

## 8. Determinism and Rendering
The simulator advances only when `step()` is called. A renderer must never call step or mutate simulator state. The application session schedules fixed physics updates independently of render frequency. Record track geometry/identity, configs, initial state, controller/policy revision and random seed for reproducible runs.

The interactive Pygame application is a presentation and control shell for manual and classical driving. It does not make the simulator real-time dependent; the same headless simulator can be driven without opening a window.

## 9. Exception Atomicity Limitation
Reset is staged before commit; step is not fully transactional. Vehicle and progress objects may be mutated before sensor measurement and snapshot construction complete. An unexpected downstream exception could leave internal state ahead of the last published snapshot. This is a robustness improvement to address before long training runs, with a regression test proving failed steps do not partially advance state.

## 10. Gymnasium Integration
The Gymnasium environment wraps this simulator rather than duplicating physics. The approved environment contract is documented in [Gymnasium Environment Design](GYMNASIUM_ENVIRONMENT.md). The wrapper owns observation normalization, reward, action repeat, time-limit truncation and race-level completion. `reset(seed, options)` and `step(action)` follow Gymnasium semantics; these responsibilities remain outside the simulator.

The initial environment uses the simulator's deterministic default spawn and fixed track. Four physics ticks are grouped into one agent decision. The wrapper interprets accepted signed progress for one-lap completion and uses the simulator's off-track termination as the authoritative boundary event. No Pygame component is part of this dependency path.

## 11. Verification
Current tests cover initialization, default/custom reset, invalid starts, reset atomicity, fixed-step advancement, progress/sensor integration, off-track termination, snapshot semantics and post-termination rejection. The classical baseline script exercises a complete oval lap. Application-session tests separately cover frame scheduling, controller selection, pause/resume/reset, mode changes and bounded trajectory history.
