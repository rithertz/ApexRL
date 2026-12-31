# ApexRL — Gymnasium Racing Environment

**Status:** Implemented and locally validated; GitHub Actions verification is in progress.  
**Target module:** `src/apexrl/environment/`  
**Primary wrapper:** `RacingEnv`  
**Simulator dependency:** `RacingSimulator`  
**Learning compatibility:** Gymnasium and Stable-Baselines3; no Pygame dependency.

## 1. Purpose and architecture

The environment adapts the existing headless simulator to the Gymnasium API. It owns race-level lifecycle, observation construction, action conversion, action repeat, reward calculation, time limits and episode metrics. The implementation is in `src/apexrl/environment/`; policy evaluation and the classical baseline CLI are in `src/apexrl/evaluation/`.

It must reuse the existing implementation of vehicle dynamics, track geometry, progress tracking, sensors and off-track detection. It must not duplicate physics or import Pygame.

The dependency direction is:

```text
Gymnasium agent
    |
    v
RacingEnv
    |-- observation construction
    |-- action validation and conversion
    |-- four-tick action repeat
    |-- reward and episode metrics
    |-- lap/time-limit decisions
    |
    v
RacingSimulator
    |-- vehicle dynamics
    |-- track containment
    |-- progress tracking
    |-- ray sensing
    v
SimulationSnapshot
```

The initial implementation uses a fixed track and deterministic default starting pose. Seeded variation of track and spawn configuration is a later generalisation feature, not part of the initial environment.

## 2. Configuration defaults

Initial defaults (subject to named configuration fields, not hard-coded into transition logic):

| Parameter | Initial value |
|---|---:|
| Physics frequency | 60 Hz (from `VehicleConfig`) |
| Physics timestep | 1/60 s |
| Physics steps per agent action | 4 |
| Agent decision frequency | 15 Hz |
| Episode time limit | 60 simulated seconds |
| Observation dtype | `numpy.float32` |
| Action dtype | `numpy.float32` |
| Progress reward coefficient | 2.0 |
| Potential-shaping coefficient | 0.2 |
| Lap-completion bonus | +5.0 |
| Off-track penalty | -5.0 |
| Decision discount used by shaping | 0.99 (must match the SB3 discount configuration) |

The decision discount is explicitly configurable. If the training algorithm uses another discount, the environment shaping configuration must use the same value. The value 0.99 is an initial convention, not a tuned result.

A 60-second time limit corresponds to 3,600 physics ticks or 900 agent decisions when every repeat executes four ticks. Early terminal events can shorten an action repeat.

## 3. Observation space

### 3.1 Feature vector

For the default seven-ray sensor configuration, the observation has 13 elements:

[
o_t = [v_n,delta_n,e_y,cos(e_psi),sin(e_psi),p_n,r_1,ldots,r_7]
]

| Index | Feature | Definition | Bounds |
|---:|---|---|---|
| 0 | Normalized speed | (v_n=v/v_{max}) | [0, 1] |
| 1 | Normalized steering angle | (delta_n=delta/delta_{max}) | [-1, 1] |
| 2 | Signed lateral offset | (e_y=\operatorname{clip}(d_y/(w/2),-1,1)) | [-1, 1] |
| 3 | Heading cosine | (cos(e_psi)) | [-1, 1] |
| 4 | Heading sine | (sin(e_psi)) | [-1, 1] |
| 5 | Normalized progress velocity | (p_n=\operatorname{clip}(\Delta s_{\mathrm{tick}}/(v_{\max}dt),-1,1)) | [-1, 1] |
| 6–12 | Normalized ray distances | (r_i=d_i/d_{\max}) | [0, 1] |

Here:
- (v) is vehicle speed and (v_{\max}) is the configured vehicle maximum speed.
- (delta) is the physical steering angle and (delta_{\max}) is the configured maximum steering angle.
- (d_y) is signed lateral displacement from the projected centreline point. Its sign is determined consistently from the local centreline tangent and the vehicle-to-projection displacement.
- (w) is track width.
- (e_\psi=\operatorname{wrap}(\psi_{vehicle}-\psi_{track})) is heading error relative to the local projected track direction.
- (\Delta s_{\mathrm{tick}}) is the latest accepted signed progress change from the existing progress tracker for one physics tick.
- (dt) is the simulator physics timestep.
- (d_i) is a ray's measured distance and (d_{\max}) is sensor maximum range.

The observation is a one-dimensional NumPy array with dtype `float32`. The observation space shape is derived from the configured ray count: six vehicle/track features plus one value per ray. The default configuration has seven rays, hence shape `(13,)`.

### 3.2 Construction rules

- Use the simulator snapshot and existing track projection/progress/sensor results. Do not implement a second projection or sensor algorithm.
- Derive a local track tangent consistently at segment transitions; use the projected segment and its local geometry.
- A no-hit ray is normalized to 1.0 (the sensor maximum range).
- Clip normalized lateral offset and progress velocity to declared bounds.
- Ensure every observation is finite. Invalid internal state must raise a diagnostic error rather than silently emit NaN/Inf.
- Do not expose absolute world coordinates, lap index or accumulated progress in the initial observation. This keeps the initial policy's input local and reduces direct route-position memorization.
- After off-track termination, the simulator may preserve its last accepted progress projection. The final observation can therefore combine the terminal vehicle pose/sensor readings with the last accepted projection; lateral offset is clipped. No further action is accepted until reset.

## 4. Continuous action space

The action is:

[
a_t=[a_s,a_{throttle},a_{brake}]
]

with:

[
a_s\in[-1,1],\quad a_{throttle}\in[0,1],\quad a_{brake}\in[0,1]
]

Gymnasium space:

`Box(low=[-1,0,0], high=[1,1,1], dtype=float32)`

Mapping to existing `VehicleControl` is direct:
- `steering = float(a[0])`
- `throttle = float(a[1])`
- `brake = float(a[2])`

Before conversion, require exact shape `(3,)` and finite values. Finite out-of-range values are clipped to the declared bounds and reported in `info` as `action_clipped`. Wrong shape and NaN/Inf values raise `ValueError`. Do not silently replace invalid actions with zero controls.

Simultaneous throttle and brake are allowed by the continuous interface. Existing vehicle dynamics determine their net longitudinal effect. The environment does not add a hidden priority rule. Validation will inspect whether learned/random control sequences exploit simultaneous input; any future action redesign must be documented as a contract change.

## 5. Action repeat and transition duration

Each call to `RacingEnv.step(action)` applies the same converted `VehicleControl` for up to four simulator physics steps.

- Stop the repeat immediately if the simulator terminates off-track.
- Stop immediately if the successful-lap condition is reached.
- Do not execute additional physics ticks after either terminal event.
- The actual transition duration is the number of executed physics ticks multiplied by simulator `dt`.
- Aggregate accepted progress over the executed ticks.
- Calculate one progress reward and one potential-shaping reward for the agent transition, not one shaping reward per internal physics tick.

The action-repeat count is configurable for tests, but the project default is four.

## 6. Reward

The scalar reward is the sum of progress, potential-based alignment shaping and a one-time terminal outcome:

[
r_t=2.0r_{progress}+0.2r_{shape}+r_{terminal}
]

The coefficients are initial hyperparameters to be validated, not optimality claims.

### 6.1 Accepted signed progress

Let (\Delta s_t) be the sum of accepted signed progress changes over the physics ticks executed by this agent action. Let (\Delta\tau_t) be the actual simulated duration of those ticks.

[
r_{progress}=\operatorname{clip}\left(
\frac{\Delta s_t}{v_{\max}\Delta\tau_t},-1,1
\right)
]

This term rewards accepted forward progress, penalizes accepted reverse progress and gives zero for stationary movement. If the progress tracker reports ambiguous/rejected movement, its documented progress delta is zero; the environment must not substitute raw displacement to manufacture progress.

The use of actual transition duration makes the normalization valid when a repeat ends early. A positive reward is not awarded merely for speed; the vehicle must make accepted forward progress.

### 6.2 Potential-based alignment shaping

Define a bounded state potential from normalized lateral and heading errors:

[
e_y=\operatorname{clip}\left(\frac{d_y}{w/2},-1,1\right)
]

[
e_\psi=\operatorname{wrap}(\psi_{vehicle}-\psi_{track})
]

[
\Phi(s)=-0.5|e_y|-0.5(1-\cos(e_\psi))
]

Therefore (\Phi(s)\in[-1,0]). The shaping term is:

[
r_{shape}=\gamma_{decision}\Phi(s_{t+1})-\Phi(s_t)
]

`gamma_decision` is the RL discount factor per Gymnasium decision, not per physics tick. Four internal physics steps form one transition, so shaping is applied exactly once per call to `step()`. The configured value must match the learner's discount factor.

For true terminal transitions (successful lap or off-track), define the next-state potential as zero. This is the absorbing terminal-state convention. For time-limit truncation, use the actual final-state potential because truncation is not a true terminal state and the learner should be able to bootstrap from it. The time-limit transition remains marked `truncated=True`.

Potential-based shaping is a discounted potential difference, not a standing reward for being centred. A closed oscillation returning to the same potential cannot repeatedly collect a positive shaping payout; discounting and bounded potential prevent unbounded accumulation from cycling between states.

### 6.3 Terminal outcome

[
r_{terminal}=\begin{cases}
+5 & \text{successful forward lap}\\
-5 & \text{off-track termination}\\
0 & \text{ordinary transition or time-limit truncation}
\end{cases}
]

### 6.4 Exploit-resistance expectations

- **Reverse driving:** accepted reverse progress is negative; only net accepted forward progress can complete a lap.
- **Oscillation:** signed progress cancels over forward/reverse movement. Potential shaping is a bounded difference and does not pay repeatedly for occupying a particular state.
- **Stationary behaviour:** progress reward is zero and there is no speed-maintenance bonus.
- **Boundary crossing:** off-track is terminal using the simulator's containment result; the episode cannot repeatedly cross and collect rewards.
- **Ambiguous progress:** no raw-displacement fallback is permitted.
- **Repeated alignment changes:** shaping is potential-based and bounded; it is not a per-step centreline bonus.

These are design expectations to be tested with controlled action sequences and exact reward-component assertions. They are not a substitute for empirical validation.

## 7. Episode semantics

### 7.1 Reset

`reset(seed=None, options=None)` must:
1. Call `super().reset(seed=seed)`.
2. Reset the existing simulator to its deterministic default starting configuration (unless a future explicitly supported option selects another validated configuration).
3. Reset elapsed/decision counters, accumulated metrics, reward-component totals, lap-completion state and episode flags.
4. Store the initial accepted total progress as the episode progress reference.
5. Construct and return the initial observation and reset `info`.

For the initial fixed-track/fixed-start environment, a fixed seed and configuration must produce identical reset observations and subsequent transitions for identical action sequences. The seed initializes Gymnasium's RNG; until randomization is introduced, it does not alter the fixed starting state. Future randomized tracks/spawns must draw only from this RNG and be reproducible under fixed seeds.

### 7.2 Successful lap

Let (s_{total,0}) be accepted total progress at reset and (s_{total,t}) the current accepted total progress. Define:

[
s_{net,t}=s_{total,t}-s_{total,0}
]

A successful lap occurs when:

[
s_{net,t}\geq L
]

where (L) is the track length. The threshold is based on accepted signed progress, not raw displacement, speed or the geometric lap-index field. Reverse movement reduces net progress. On success return `terminated=True`, `truncated=False`.

### 7.3 Off-track

If the simulator snapshot reports `terminated=True` with `TerminationReason.OFF_TRACK`, the environment returns `terminated=True`, `truncated=False`. Do not duplicate containment logic.

### 7.4 Time limit

The episode time limit is measured in simulated time. If it is reached without success or off-track termination, return `terminated=False`, `truncated=True`. If success and the time limit are reached on the same repeated action, successful completion takes priority.

### 7.5 Post-episode calls

Calling `step()` after either termination or truncation must raise `RuntimeError` until `reset()` is called.

## 8. Metrics and info

The scalar reward is not a replacement for experiment metrics. Maintain cumulative episode metrics and expose useful per-step values through `info`.

| Metric | Definition |
|---|---|
| `lap_completed` | True only when the accepted net-forward-progress threshold is reached |
| `lap_time` | Simulated elapsed time at successful completion; otherwise `None` |
| `elapsed_time` | Simulated episode duration |
| `net_progress` | Accepted total progress relative to reset |
| `progress_status` | Existing progress tracker status |
| `average_speed` | Physical distance travelled divided by elapsed simulated time; do not use net progress because reverse movement can cancel it |
| `off_track` | True if off-track termination occurred |
| `off_track_events` | Off-track event count for the episode (0 or 1) |
| `reward_progress_raw` | Unweighted progress component for the current decision |
| `reward_progress_weighted` | Weighted progress component for the current decision |
| `reward_shaping_raw` | Unweighted potential-shaping component for the current decision |
| `reward_shaping_weighted` | Weighted shaping component for the current decision |
| `reward_terminal` | Terminal outcome component for the current decision |
| `reward_progress_total` | Cumulative weighted progress component |
| `reward_shaping_total` | Cumulative weighted shaping component |
| `reward_terminal_total` | Cumulative terminal outcome component |
| `episode_return` | Sum of scalar rewards returned by the environment |
| `progress_delta` | Sum of accepted signed progress deltas over the current decision |
| `physics_steps` | Number of simulator physics ticks executed by the current decision |
| `terminated`, `truncated` | Current Gymnasium episode-end flags |
| `termination_reason` | `off_track`, `lap_completed`, `time_limit`, or `None` |

Per-step `info` includes the current reward components, raw accepted progress delta, actual repeated physics-step count, action-clipping flag, elapsed time, net progress and termination/truncation reason. `lap_time` is the elapsed simulated time on successful completion and `None` otherwise. Episode-end summaries include cumulative weighted reward components and the episode return.

Report both raw and weighted cumulative progress and shaping components using the explicit field names above. `reward_terminal` is already the terminal contribution (no additional coefficient). Per-step `info` should expose the same raw/weighted split.

Average speed must use actual path distance travelled. The implementation should derive it from a documented simulator quantity or accumulate per-tick physical displacement; do not infer it from net progress.

## 9. Determinism and reset integrity

- The simulator's existing fixed-step execution remains authoritative.
- The same seed, track/configuration and action sequence must reproduce observations, rewards, flags and metrics.
- Reset must replace/reset all relevant simulator internals through the simulator reset API and clear every environment-owned counter/accumulator.
- No wall-clock time, Pygame frame cadence or global random generator may affect transitions.
- Record track identity, vehicle/sensor/progress/environment configs, seed and code revision in experiment metadata.
- Simulator step exception atomicity is a known limitation documented in the simulator design; address it before long training runs if tests show it can compromise state integrity.

## 10. Implemented layout

Initial proposed files:

```text
src/apexrl/environment/
    __init__.py
    config.py
    observations.py
    rewards.py
    racing_env.py

tests/environment/
    test_observations.py
    test_rewards.py
    test_racing_env_reset.py
    test_racing_env_actions.py
    test_racing_env_episodes.py
    test_racing_env_determinism.py
    test_reward_anti_exploitation.py
    test_gymnasium_compatibility.py
```

Pure observation and reward helpers should be independently testable. `RacingEnv` should remain a thin orchestration layer over those helpers and `RacingSimulator`.

## 11. Validation gates before PPO

1. Observation shape, dtype, finiteness and bounds tests pass for default and non-default ray counts.
2. Action range, shape, finiteness, clipping and conversion tests pass.
3. Reset determinism and complete reset-state tests pass.
4. Action-repeat and early-stop semantics pass.
5. Lap success, off-track termination, time-limit truncation and post-done lifecycle tests pass.
6. Reward tests cover forward, reverse, stationary, ambiguous/rejected progress, oscillation, alignment transitions and terminal/truncation potential handling.
7. Random-action smoke rollouts remain finite and respect declared spaces.
8. Gymnasium `check_env` passes.
9. Stable-Baselines3 environment checker passes.
10. The existing `ClassicalRacingAgent` completes/evaluates through the wrapper without changing its controller implementation; compare lap time, average speed, progress and off-track outcome with the existing headless baseline.

PPO training remains gated on the final CI pass, telemetry-contract audit, headless throughput profiling and a documented classical wrapper baseline.

## 12. Implemented validation and current follow-up

1. Freeze this design document and update the repository roadmap/README references.
2. Inspect exact current model/projection/sensor APIs and implement pure observation and reward helpers.
3. Add focused unit tests for normalization, potential shaping, progress signs, terminal conventions and reward edge cases.
4. Implement the Gymnasium wrapper and its reset/action-repeat/episode lifecycle.
5. Add determinism, lifecycle and compatibility tests.
6. Run random rollouts and the existing classical controller through the environment.
7. Profile headless throughput and memory on the target CPU.
8. Only after all validation gates pass, open a separate PPO implementation milestone.

## 13. Known design caveats to validate

- The source audit confirmed that `TrackProjection` already exposes `lateral_offset` (signed by the segment-tangent cross product) and `heading` (the projected segment heading). The observation helper should consume these fields directly; it must not duplicate projection or tangent calculations.
- The progress tracker may report zero progress during ambiguous/rejected updates. This is intentional; diagnostics must make such events visible.
- The simulator's current off-track check uses the vehicle reference point, not full vehicle footprint or swept-volume collision.
- The current fixed start is suitable for deterministic environment correctness, not generalisation claims. Controlled seeded variation is a later experiment.
- Reward coefficients, time limit and decision discount require empirical sensitivity checks before final experimental claims.
