# CSTR

<p align="center"><img src="../../videos/cstr/pid_output.gif" width="480px"/></p>

Run a jacketed exothermic reactor for what it makes, with two moves: the cooling water and the feed. Each step is charged the production lost against the reactor's nameplate, and all of it while the temperature is more than 1 K from its setpoint, where the product is off spec. The policy reads the reactor and jacket temperatures, its two flows and the setpoint, and never the composition. A reactor that reaches 75 C trips its interlock, charged as 4 h of lost production. The reference keeps the band on the normal day and through a setpoint move, but not in the three upsets (catalyst loss, a richer feed, a short loss of cooling): there it leaves the band on every seed, and their rooms are reported as measured.

```python
import target_gym as tg

env, params = tg.make("cstr")
```

| | |
|---|---|
| Action space | `Box((2,))`, all actions in [-1, 1] |
| Observation space | `Box((5,))` |
| Tracked variable(s) | T (K) |
| Episode length | 960 steps of 15 s (4 h) |
| Cite as | `TargetGym/cstr-v1`, with the package version |
| Status | Scored |
| Physics | [contract](https://github.com/YannBerthelot/TargetGym/blob/main/src/target_gym/pc_gym/cstr/PHYSICS.md) |

## Action space

Actions are normalised to `[-1, 1]` and mapped onto the plant's real
actuator range inside the environment.

| # | meaning | min | max |
|---|---|---|---|
| 0 | cooling water | -1 | 1 |
| 1 | feed | -1 | 1 |

## Observation space

5 values in the plant's own units. The space declares no bounds (it spans the float32 range), so scale them before training. The reward scores `obs[0]` against `obs[4]`.

| # | meaning |
|---|---|
| 0 | `T`, reactor temperature (K) |
| 1 | `T_j`, jacket temperature (K), 2 min late |
| 2 | cooling water flow, percent of its 40 to 136 g/s range |
| 3 | feed flow, percent of its 40 to 110 g/s range |
| 4 | reactor temperature setpoint (K) |

## Rewards

See the environment's `compute_reward`.

Every environment in this suite scores on one contract. The reward is
minus the sum of non-negative costs: a tracking cost where the task
holds a target, a running cost for what the plant consumes or fails to
deliver, and a failure cost for trips out of the operating envelope.
This task's terms are `lost_production`, `off_spec`, `failure`, reported
each step in `info["reward_terms"]`.
The reward is never positive, and its scale differs
by orders of magnitude between plants. Some plants are
priced in dollars or euros and the rest are dimensionless; the
[per-plant summary](../reward-shaping.md#per-plant-summary) says which.
See [Reward shaping](../reward-shaping.md) for how each cost is built.

## Starting state

`reset` samples the initial condition and the target; state has 15 fields.

## Episode end

**Termination.** None by default. Leaving the operating envelope trips the plant: the step that leaves it is charged the trip cost and sets `info["tripped"]` and `info["trip_cost"]`, and the plant restarts as `reset_env` would while the episode clock keeps running. Episodic use is optional: with `continuing = False` the plant is lost and `terminated` is raised on that step instead. The interlock: high reactor temperature cuts the feed [S3]. See [Reward shaping](../reward-shaping.md#failure).

**Truncation.** After 960 steps.

## Baselines

The reference is the reference ladder's `pi` rung, frozen as data: the ladder keeps the cheapest rung on its seeds, so its cost picked it. It differs from the shipped expert, `tg.make_expert`; on this card, "expert" names the reference.

Recorded on the scoring seeds, 200 to 209 of each scenario, at commit `f754ba6973` (cstr-dev8). The interval is 95 %, over seeds, and over runs too for the learned agents. A scenario's column is the line's saving on that scenario alone. The Trips column counts the episodes in which a line tripped at least once, of 50 for a line on every seed (5 scenarios of 10 seeds) and of 1500 for PPO and SAC (30 runs on every seed).

| Baseline | J (shares of a step's nameplate production a step) | Saving | Interval | `normal` | `setpoint_move` | `catalyst_loss` | `feed_buildup` | `cooling_loss` | Trips |
|---|---|---|---|---|---|---|---|---|---|
| Doing nothing (actuators held) | 0.5083 | -51.7 % | [-76.4 %, -29.5 %] | -77.4 % | -65.2 % | -6.8 % | +0.1 % | -6.2 % | 0 |
| Expert (the frozen reference) | 0.3352 | +0.0 % | [+0.0 %, +0.0 %] | +0.0 % | +0.0 % | +0.0 % | +0.0 % | +0.0 % | 0 |
| MPC on the observation | 0.2878 | +14.1 % | [+10.2 %, +17.7 %] | +0.7 % | +7.8 % | +48.9 % | +28.4 % | +27.2 % | 0 |
| PPO, 30 runs | 0.8127 | -142.5 % | [-158.5 %, -129.0 %] | -188.6 % | -199.9 % | -49.3 % | -38.1 % | -70.3 % | 15 |
| SAC, 30 runs | 0.6693 | -99.7 % | [-124.8 %, -72.5 %] | -134.1 % | -109.5 % | -30.3 % | -46.2 % | -49.3 % | 31 |

PPO trained 30 runs of 204,800 steps in 95.4 s on 48 cores (cpu, JAX 0.11.2, ajax 0.5.0).

SAC trained 30 runs of 204,800 steps in 21934.4 s on 48 cores (cpu, JAX 0.11.2, ajax 0.5.0).

The PPO and SAC lines are a preliminary slice, not a protocol result: they trained on the measured reward but on `tg.make`'s single default configuration rather than the score's scenario mix, over whole episodes with no edge charge, at gamma 0.99 on agent seeds 0 to 29. PPO normalised observations and rewards; SAC normalised neither.

The record does not name the Python and the JAX its lines ran on.

The room, the best line's saving over the expert, is +14.1 % [+10.2 %, +17.7 %], from the MPC on the observation line. It is an upper bound on what a deployed controller would gain: the MPC plans on the task's own model, estimating only the state, and no plant's controller has its model exact.

The [task card](../cards/cstr.md) also gives the prices and what the task does not model.

## Arguments

The scored configuration, which `tg.make` returns. A keyword argument changes one field, as in `tg.make("cstr", max_steps_in_episode=...)`.

| parameter | value | unit |
|---|---|---|
| `delta_t` | 0.25 | min |
| `max_steps_in_episode` | 960 | steps |
| `sensor_noise_scale` | 1 | - |
| `actuator_dead_band` | 0 | fraction of span |
| `actuator_stiction` | 0 | fraction of span |
| `action_noise` | 0 | fraction of span |
| `actuator_rate` | 0 | fraction of span per delta_t unit |
| `actuator_lag` | 0 | delta_t units |
| `k0` | 1.2e+13 | 1/min |
| `EA_over_R` | 10700 | K |
| `deltaHr` | -200000 | J/mol |
| `Caf` | 1.5 | mol/L |
| `q` | 5.4 | L/min |
| `q_min` | 2.4 | L/min |
| `q_max` | 6.6 | L/min |
| `V` | 183.6 | L |
| `rho` | 1000 | g/L |
| `C` | 4.18 | J/(g*K) |
| `UA` | 46717 | J/(min*K) |
| `Fw_min` | 2400 | g/min |
| `Fw_max` | 8160 | g/min |
| `Tw_in` | 303.08 | K |
| `M_j` | 36720 | g |
| `feed_T_period` | 1440 | min |
| `T_setpoint` | 331.15 | K |
| `T_band` | 1 | K |
| `setpoint_ramp` | 60 | min |
| `valve_rest` | 0.95 | fraction of span |
| `T_trip` | 348.15 | K |
| `time_unit_seconds` | 60 | s |
| `setpoint_step` | 0 | K |
| `k0_drop` | 0 | - |
| `k0_decay` | 0 | min |
| `feed_rise` | 0 | - |
| `cooling_loss` | 0 | min |
| `event_hold` | 1e+09 | min |
| `reward_version` | 3 | - |
| `e_floor` | 0.1 | K |
| `failure_cost` | 1 | reward |
| `restart_steps` | 960 | steps |
| `rho_floor` | 0 | reward |
| `precision_floor` | 0.1 | K |

