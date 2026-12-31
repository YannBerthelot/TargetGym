# Unstable CSTR

<p align="center"><img src="../../videos/unstable_cstr/pid_output.gif" width="480px"/></p>

Hold the temperature of an LDPE autoclave at its setpoint with the initiator feed, at an operating point that is unstable without control. The policy reads the temperature, its own initiator feed and the setpoint. Conversion and the initiator in the reactor are hidden. Each second the zone is more than 1 K from its setpoint is charged that second's design production, 0.959 kg of polymer, whether the polymer is made off grade or, the reactor gone cold, not made at all. A reactor that reaches 573 K trips, which is charged a day of design production, the restart's 82.9 t.

```python
import target_gym as tg

env, params = tg.make("unstable_cstr")
```

| | |
|---|---|
| Action space | `Box((1,))`, all actions in [-1, 1] |
| Observation space | `Box((3,))` |
| Tracked variable(s) | T (K) |
| Episode length | 1800 steps of 1 s (30 min) |
| Cite as | `TargetGym/unstable_cstr-v2`, with the package version |
| Status | Scored |
| Physics | [contract](https://github.com/YannBerthelot/TargetGym/blob/main/src/target_gym/pc_gym/unstable_cstr/PHYSICS.md) |

## Action space

Actions are normalised to `[-1, 1]` and mapped onto the plant's real
actuator range inside the environment.

| # | meaning | min | max |
|---|---|---|---|
| 0 | initiator in the feed | -1 | 1 |

## Observation space

3 values in the plant's own units. The space declares no bounds (it spans the float32 range), so scale them before training. The reward scores `obs[0]` against `obs[2]`.

| # | meaning |
|---|---|
| 0 | `T`, reactor temperature (K) |
| 1 | initiator feed, percent of its 0 to 1e-3 kmol/m3 range |
| 2 | reactor temperature setpoint (K) |

## Rewards

See the environment's `compute_reward`.

Every environment in this suite scores on one contract. The reward is
minus the sum of non-negative costs: a tracking cost where the task
holds a target, a running cost for what the plant consumes or fails to
deliver, and a failure cost for trips out of the operating envelope.
This task's terms are `off_grade`, `failure`, reported
each step in `info["reward_terms"]`.
The reward is never positive, and its scale differs
by orders of magnitude between plants. Some plants are
priced in dollars or euros and the rest are dimensionless; the
[per-plant summary](../reward-shaping.md#per-plant-summary) says which.
See [Reward shaping](../reward-shaping.md) for how each cost is built.

## Starting state

`reset` samples the initial condition and the target; state has 14 fields.

## Episode end

**Termination.** None by default. Leaving the operating envelope trips the plant: the step that leaves it is charged the trip cost and sets `info["tripped"]` and `info["trip_cost"]`, and the plant restarts as `reset_env` would while the episode clock keeps running. Episodic use is optional: with `continuing = False` the plant is lost and `terminated` is raised on that step instead. The high-temperature trip: decomposition's protection [L2; L3]. See [Reward shaping](../reward-shaping.md#failure).

**Truncation.** After 1800 steps.

## Baselines

The reference is the reference ladder's `feedforward` rung, frozen as data: the ladder keeps the cheapest rung on its seeds, so its cost picked it. It differs from the shipped expert, `tg.make_expert`; on this card, "expert" names the reference.

Recorded on the scoring seeds, 200 to 209 of each scenario, at commit `33215a9cd3` (unstable_cstr-dev9). The interval is 95 %, over seeds, and over runs too for the learned agents. A scenario's column is the line's saving on that scenario alone. MPC on the observation ran on seeds 200 to 203 of each scenario alone, against the expert on the same windows. There the expert's J is 0.007789. The Trips column counts the episodes in which a line tripped at least once, of 50 for a line on every seed (5 scenarios of 10 seeds), of 20 for MPC on the observation (its 4 seeds) and of 1500 for PPO and SAC (30 runs on every seed).

| Baseline | J (kg of polymer a step (1 s) a step) | Saving | Interval | `normal` | `feed_temperature` | `initiator_efficiency` | `throughput_step` | `grade_change` | Trips |
|---|---|---|---|---|---|---|---|---|---|
| Doing nothing (actuators held) | 77.68 | -1,003,383.9 % | [-1,446,164.6 %, -564,314.3 %] | n.m. | -769,113.1 % | -29,549.0 % | -38,774.5 % | -248,325.3 % | 28 |
| Expert (the frozen reference) | 0.007741 | +0.0 % | [+0.0 %, +0.0 %] | n.m. | +0.0 % | +0.0 % | +0.0 % | +0.0 % | 0 |
| MPC on the observation | 0.001322 (seeds 200 to 203) | +83.0 % | [+76.6 %, +89.1 %] | n.m. | +82.1 % | +84.6 % | +80.9 % | +92.3 % | 0 |
| PPO, 30 runs | 0.957 | -12,262.2 % | [-12,511.8 %, -12,040.3 %] | n.m. | -3,028.2 % | -1,830.5 % | -2,368.3 % | -1,598.6 % | 0 |
| SAC, 30 runs | 2.794 | -35,998.5 % | [-76,419.0 %, -11,484.8 %] | n.m. | -2,971.4 % | -1,806.9 % | -2,400.4 % | -610,774.3 % | 20 |

PPO trained 30 runs of 204,800 steps in 188.7 s on 8 CPUs allotted by labd, of the 8 it could run on (cpu, JAX 0.11.2, ajax 0.9.0). On the seed pairs where neither PPO nor the reference tripped, PPO saves -12,262.2 % (descriptive: those pairs are chosen by the outcome). PPO moved the actuators 85.6 times as far as the reference and changed direction 0.983 times as often.

SAC trained 30 runs of 204,800 steps in 13819.8 s on 8 CPUs allotted by labd, of the 8 it could run on (cpu, JAX 0.11.2, ajax 0.9.0). On the seed pairs where neither SAC nor the reference tripped, SAC saves -11,893.2 % (descriptive: those pairs are chosen by the outcome). SAC moved the actuators 27.7 times as far as the reference and changed direction 1.08 times as often.

PPO trained with reward: measured; scenarios: the score's weights, one draw per episode; window: scored, with its edge charge. PPO's gamma is 0.99, a fallback, since section 6 gives the task no time constant, and PPO ran agent seeds 10 to 39. SAC trained with reward: measured; scenarios: the score's weights, one draw per episode; window: scored, with its edge charge. SAC's gamma is 0.99, a fallback, since section 6 gives the task no time constant, and SAC ran agent seeds 10 to 39. PPO normalised observations and rewards; SAC normalised observations and rewards.

The lines were recorded on Python 3.13.18 and JAX 0.6.2 (PPO, 30 runs: Python 3.14.10 and JAX 0.11.2; SAC, 30 runs: Python 3.14.10 and JAX 0.11.2).

The room, the best line's saving over the expert, is +83.0 % [+76.6 %, +89.1 %], from the MPC on the observation line. It is an upper bound on what a deployed controller would gain: the MPC plans on the task's own model, estimating only the state, and no plant's controller has its model exact.

The [task card](../cards/unstable_cstr.md) also gives the prices and what the task does not model.

## Arguments

The scored configuration, which `tg.make` returns. A keyword argument changes one field, as in `tg.make("unstable_cstr", max_steps_in_episode=...)`.

| parameter | value | unit |
|---|---|---|
| `delta_t` | 1 | s |
| `max_steps_in_episode` | 1800 | steps |
| `sensor_noise_scale` | 1 | - |
| `actuator_dead_band` | 0 | fraction of span |
| `actuator_stiction` | 0 | fraction of span |
| `action_noise` | 0 | fraction of span |
| `actuator_rate` | 0 | fraction of span per delta_t unit |
| `actuator_lag` | 0 | delta_t units |
| `V` | 0.498 | m^3 |
| `feed_mass` | 8 | kg/s |
| `rho` | 499 | kg/m^3 |
| `mw` | 28.05 | kg/kmol |
| `T_feed` | 353 | K |
| `feed_T_wander` | 1 | K |
| `feed_T_wander_period` | 600 | s |
| `P` | 1.6212e+08 | Pa |
| `kp0` | 1e+06 | m^3/(kmol*s) |
| `Ep` | 27100 | J/mol |
| `Vp` | -2.31e-05 | m^3/mol |
| `kt0` | 6e+08 | m^3/(kmol*s) |
| `Et` | 16500 | J/mol |
| `kd0` | 4.2e+15 | 1/s |
| `Ed` | 153500 | J/mol |
| `f_eff` | 0.5 | - |
| `dH` | -9.36e+07 | J/kmol |
| `cp` | 2500 | J/(kg*K) |
| `I_f_min` | 0 | kmol/m^3 |
| `I_f_max` | 0.001 | kmol/m^3 |
| `T_setpoint` | 513 | K |
| `T_trip` | 573 | K |
| `setpoint_step` | 0 | K |
| `feed_T_step` | 0 | K |
| `efficiency_drop` | 0 | - |
| `feed_flow_step` | 0 | - |
| `event_hold` | 1e+09 | s |
| `reward_version` | 4 | - |
| `T_band` | 1 | K |
| `e_floor` | 1 | K |
| `failure_cost` | 0.958974 | kg |
| `restart_steps` | 86400 | steps |
| `rho_floor` | 0 | reward |
| `precision_floor` | 1 | K |

