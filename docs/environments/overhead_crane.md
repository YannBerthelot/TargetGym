# Overhead crane

No clip yet: the crane's renderer is wired in at the task's next version, because wiring the renderer changes the files that fingerprint `overhead_crane-v1`.

Move the load across the bay to its set-down spot and hold it there steady, so the slinger can land it: every 50 ms the agent sets the trolley drive's speed reference. Every step the load is not landed costs a step of the crane's time, and a swing past 0.5 m or the end stop trips the move.

```python
import target_gym as tg

env, params = tg.make("overhead_crane")
```

| | |
|---|---|
| Action space | `Box((1,))`, all actions in [-1, 1] |
| Observation space | `Box((5,))` |
| Tracked variable(s) | trolley x (m) |
| Episode length | 1200 steps of 0.05 s (60 s) |
| Cite as | `TargetGym/overhead_crane-v1`, with the package version |
| Status | Scored |
| Physics | [contract](https://github.com/YannBerthelot/TargetGym/blob/main/src/target_gym/overhead_crane/PHYSICS.md) |

## Action space

Actions are normalised to `[-1, 1]` and mapped onto the plant's real
actuator range inside the environment.

| # | meaning | min | max |
|---|---|---|---|
| 0 | the drive's speed reference | -1 | 1 |

## Observation space

5 values in the plant's own units. The space declares no bounds (it spans the float32 range), so scale them before training. The reward scores `obs[0]` against `obs[4]`.

| # | meaning |
|---|---|
| 0 | trolley position from the laser range sensor (m) |
| 1 | the drive's speed (m/s) |
| 2 | rope length from the hoist encoder (m) |
| 3 | rope angle from the sway camera (rad) |
| 4 | the set-down spot (m) |

## Rewards

See the environment's `compute_reward`.

Every environment in this suite scores on one contract. The reward is
minus the sum of non-negative costs: a tracking cost where the task
holds a target, a running cost for what the plant consumes or fails to
deliver, and a failure cost for trips out of the operating envelope.
This task's terms are `crane_time`, `failure`, reported
each step in `info["reward_terms"]`.
The reward is never positive, and its scale differs
by orders of magnitude between plants. Some plants are
priced in dollars or euros and the rest are dimensionless; the
[per-plant summary](../reward-shaping.md#per-plant-summary) says which.
See [Reward shaping](../reward-shaping.md) for how each cost is built.

## Starting state

`reset` samples the initial condition and the target; state has 12 fields.

## Episode end

**Termination.** None by default. Leaving the operating envelope trips the plant: the step that leaves it is charged the trip cost and sets `info["tripped"]` and `info["trip_cost"]`, and the plant restarts as `reset_env` would while the episode clock keeps running. Episodic use is optional: with `continuing = False` the plant is lost and `terminated` is raised on that step instead. See [Reward shaping](../reward-shaping.md#failure).

**Truncation.** After 1200 steps.

## Baselines

The reference is the task's shipped expert, `tg.make_expert`, frozen as data.

Recorded on the scoring seeds, 200 to 209 of each scenario, at commit `de2e1172b2` (overhead_crane-dev2). The interval is 95 %, over seeds, and over runs too for the learned agents. A scenario's column is the line's saving on that scenario alone. MPC on the observation ran on seeds 200 to 203 of each scenario alone, against the expert on the same windows. There the expert's J is 0.0001432. The Trips column counts the episodes in which a line tripped at least once, of 30 for a line on every seed (3 scenarios of 10 seeds), of 12 for MPC on the observation (its 4 seeds) and of 900 for PPO and SAC (30 runs on every seed).

| Baseline | J (USD a step) | Saving | Interval | `long_move` | `short_move` | `off_centre` | Trips |
|---|---|---|---|---|---|---|---|
| Doing nothing (actuators held) | 0.0004546 | -220.9 % | [-253.0 %, -194.2 %] | -173.9 % | -298.5 % | -190.6 % | 0 |
| Expert (the frozen reference) | 0.0001417 | +0.0 % | [+0.0 %, +0.0 %] | +0.0 % | +0.0 % | +0.0 % | 0 |
| MPC on the observation | 0.0001184 (seeds 200 to 203) | +17.3 % | [+13.5 %, +23.4 %] | +22.1 % | +11.3 % | +14.0 % | 0 |
| PPO, 30 runs | 0.02848 | -20,001.7 % | [-25,240.3 %, -14,625.2 %] | -3,882.1 % | -44,546.1 % | -16,422.8 % | 701 |
| SAC, 30 runs | 0.002992 | -2,011.9 % | [-2,633.2 %, -1,517.4 %] | -1,756.9 % | -2,362.4 % | -2,079.4 % | 384 |

PPO trained 30 runs of 204,800 steps in 101 s on 16 CPUs allotted by labd, of the 16 it could run on (cpu, JAX 0.11.2, ajax 0.5.0).

SAC trained 30 runs of 204,800 steps in 9668.6 s on 16 CPUs allotted by labd, of the 16 it could run on (cpu, JAX 0.11.2, ajax 0.5.0).

The PPO and SAC lines are a preliminary slice, not a protocol result: they trained on the measured reward but on `tg.make`'s single default configuration rather than the score's scenario mix, over whole episodes with no edge charge, at gamma 0.99 on agent seeds 0 to 29. PPO normalised observations and rewards; SAC normalised neither.

Every line was recorded on Python 3.14.10 and JAX 0.11.2.

The room, the best line's saving over the expert, is +17.3 % [+13.5 %, +23.4 %], from the MPC on the observation line. It is an upper bound on what a deployed controller would gain: the MPC plans on the task's own model, estimating only the state, and no plant's controller has its model exact.

The [task card](../cards/overhead_crane.md) also gives the prices and what the task does not model.

## Arguments

The scored configuration, which `tg.make` returns. A keyword argument changes one field, as in `tg.make("overhead_crane", max_steps_in_episode=...)`.

| parameter | value | unit |
|---|---|---|
| `delta_t` | 0.05 | s |
| `max_steps_in_episode` | 1200 | steps |
| `sensor_noise_scale` | 1 | - |
| `actuator_dead_band` | 0 | fraction of span |
| `actuator_stiction` | 0 | fraction of span |
| `action_noise` | 0 | fraction of span |
| `actuator_rate` | 0.42 | fraction of span per delta_t unit |
| `actuator_lag` | 0 | delta_t units |
| `g` | 9.81 | m/s^2 |
| `v_max` | 0.75 | m/s |
| `drive_freq` | 3.7 | rad/s |
| `drive_damping` | 0.75 | - |
| `damping_ratio` | 0.01 | - |
| `x_start` | 1 | m |
| `band` | 0.04 | m |
| `speed_band` | 0.02 | m/s |
| `crane_hour` | 32.7308 | $/h |
| `trip_distance` | 0.5 | m |
| `failure_cost` | 0.000454594 | $ |
| `restart_steps` | 7200 | steps |
| `reward_version` | 2 | - |

