# Cement Kiln

<p align="center"><img src="../../videos/cement_kiln/pid_output.gif" width="480px"/></p>

Hold the free lime in the clinker leaving a 3000 t/day rotary kiln under the day's limit with the least coal, using fuel and kiln speed. Free lime answers a fuel change only as material travels the kiln, half of it after about one residence time; kiln speed moves that delay itself; and eight readings stand in for 64 dynamic states. Overheating the kiln or letting it go cold trips it.

```python
import target_gym as tg

env, params = tg.make("cement_kiln")
```

| | |
|---|---|
| Action space | `Box((2,))`, all actions in [-1, 1] |
| Observation space | `Box((8,))` |
| Tracked variable(s) | discharge free lime (%) |
| Episode length | 700 steps of 30 s (5.83 h) |
| Cite as | `TargetGym/cement_kiln-v2`, with the package version |
| Status | Scored |
| Physics | [contract](https://github.com/YannBerthelot/TargetGym/blob/main/src/target_gym/cement_kiln/PHYSICS.md) |

## Action space

Actions are normalised to `[-1, 1]` and mapped onto the plant's real
actuator range inside the environment.

| # | meaning | min | max |
|---|---|---|---|
| 0 | fuel | -1 | 1 |
| 1 | kiln_speed | -1 | 1 |

## Observation space

8 values in the plant's own units. The space declares no bounds (it spans the float32 range), so scale them before training. The reward scores `obs[0]` against `obs[7]`.

| # | meaning |
|---|---|
| 0 | free lime at discharge (%) |
| 1 | burning-zone temperature, the hottest charge the pyrometer sees (K) |
| 2 | gas temperature at the kiln inlet (K) |
| 3 | material temperature at the back end (K) |
| 4 | `raw_meal` feed rate (kg/s), the disturbance |
| 5 | fuel, percent of its range |
| 6 | kiln speed, percent of its range |
| 7 | the day's free-lime limit (%), drawn in 1.0 to 2.0 % a window |

## Rewards

See the environment's `compute_reward`.

Every environment in this suite scores on one contract. The reward is
minus the sum of non-negative costs: a tracking cost where the task
holds a target, a running cost for what the plant consumes or fails to
deliver, and a failure cost for trips out of the operating envelope.
This task's terms are `fuel`, `carbon`, `off_spec`, `failure`, reported
each step in `info["reward_terms"]`.
The reward is never positive, and its scale differs
by orders of magnitude between plants. Some plants are
priced in dollars or euros and the rest are dimensionless; the
[per-plant summary](../reward-shaping.md#per-plant-summary) says which.
See [Reward shaping](../reward-shaping.md) for how each cost is built.

## Starting state

`reset` samples the initial condition and the target; state has 14 fields.

## Episode end

**Termination.** None by default. Leaving the operating envelope trips the plant: the step that leaves it is charged the trip cost and sets `info["tripped"]` and `info["trip_cost"]`, and the plant restarts as `reset_env` would while the episode clock keeps running. Episodic use is optional: with `continuing = False` the plant is lost and `terminated` is raised on that step instead. Both failure modes are irrecoverable in practice. See [Reward shaping](../reward-shaping.md#failure).

**Truncation.** After 700 steps.

## Baselines

The reference is the task's shipped expert, `tg.make_expert`, frozen as data.

Recorded on the scoring seeds, 200 to 209 of each scenario, at commit `1d876d5a07` (cement_kiln-dev7). The interval is 95 %, over seeds, and over runs too for the learned agents. A scenario's column is the line's saving on that scenario alone. The Trips column counts the episodes in which a line tripped at least once, of 10 for a line on every seed (1 scenarios of 10 seeds) and of 300 for PPO and SAC (30 runs on every seed).

| Baseline | J (EUR a step) | Saving | Interval | `normal` | Trips |
|---|---|---|---|---|---|
| Doing nothing (actuators held) | 47.38 | -194.4 % | [-248.1 %, -140.0 %] | -194.4 % | 0 |
| Expert (the frozen reference) | 16.09 | +0.0 % | [+0.0 %, +0.0 %] | +0.0 % | 0 |
| MPC on the observation | 14.11 | +12.3 % | [+6.4 %, +17.6 %] | +12.3 % | 0 |
| PPO, 30 runs | 14.46 | +10.1 % | [+5.3 %, +15.9 %] | +10.1 % | 0 |
| SAC, 30 runs | 14.92 | +7.3 % | [+1.8 %, +13.2 %] | +7.3 % | 0 |

PPO trained 30 runs of 204,800 steps in 221.8 s on 8 CPUs allotted by labd, of the 8 it could run on (cpu, JAX 0.11.2, ajax 0.9.0). On the seed pairs where neither PPO nor the reference tripped, PPO saves +10.1 % (descriptive: those pairs are chosen by the outcome). PPO moved the actuators 2.5 times as far as the reference and changed direction 0.672 times as often.

SAC trained 30 runs of 204,800 steps in 13755.6 s on 8 CPUs allotted by labd, of the 8 it could run on (cpu, JAX 0.11.2, ajax 0.9.0). On the seed pairs where neither SAC nor the reference tripped, SAC saves +7.3 % (descriptive: those pairs are chosen by the outcome). SAC moved the actuators 4.35 times as far as the reference and changed direction 1.4 times as often.

PPO trained with reward: measured; scenarios: the score's weights, one draw per episode; window: scored, with its edge charge. PPO's gamma is 0.983333, by section 6's rule of the RL protocol, and PPO ran agent seeds 10 to 39. SAC trained with reward: measured; scenarios: the score's weights, one draw per episode; window: scored, with its edge charge. SAC's gamma is 0.983333, by section 6's rule of the RL protocol, and SAC ran agent seeds 10 to 39. PPO normalised observations and rewards; SAC normalised observations and rewards.

The lines were recorded on Python 3.13.18 and JAX 0.6.2 (PPO, 30 runs: Python 3.14.10 and JAX 0.11.2; SAC, 30 runs: Python 3.14.10 and JAX 0.11.2).

The room, the best line's saving over the expert, is +12.3 % [+6.4 %, +17.6 %], from the MPC on the observation line. It is an upper bound on what a deployed controller would gain: the MPC plans on the task's own model, estimating only the state, and no plant's controller has its model exact.

The [task card](../cards/cement_kiln.md) also gives the prices and what the task does not model.

## Arguments

The scored configuration, which `tg.make` returns. A keyword argument changes one field, as in `tg.make("cement_kiln", max_steps_in_episode=...)`.

| parameter | value | unit |
|---|---|---|
| `delta_t` | 30 | s |
| `max_steps_in_episode` | 700 | steps |
| `sensor_noise_scale` | 1 | - |
| `actuator_dead_band` | 0 | fraction of span |
| `actuator_stiction` | 0 | fraction of span |
| `action_noise` | 0 | fraction of span |
| `actuator_rate` | 0 | fraction of span per delta_t unit |
| `actuator_lag` | 0 | delta_t units |
| `reward_version` | 2 | - |
| `e_floor` | 0.0005 | - |
| `e_tol` | 0 | - |
| `tracking_exponent` | 2 | - |
| `c_hold` | 1.824 | kg/s |
| `running_weight` | 1 | - |
| `failure_cost` | 61.938 | EUR |
| `restart_steps` | 2880 | steps |
| `rho_floor_tracking` | 0.00956484 | reward |
| `rho_floor` | 0.00956484 | reward |
| `diameter` | 4 | m |
| `length` | 60 | m |
| `slope` | 0.035 | - |
| `n_zones` | 16 | - |
| `w_bed_gas` | 2.906 | m |
| `w_wall_gas` | 9.313 | m |
| `w_wall_bed` | 3.253 | m |
| `refractory_thickness` | 0.2 | m |
| `rho_refractory` | 2200 | kg/m^3 |
| `cp_refractory` | 900 | J/(kg K) |
| `U_shell` | 4 | W/(m^2 K) |
| `raw_meal_nominal` | 53.82 | kg/s |
| `caco3_fraction` | 0.79 | - |
| `calcination_upstream` | 0.92 | - |
| `cp_solid` | 1000 | J/(kg K) |
| `cp_gas` | 1150 | J/(kg K) |
| `bulk_density` | 1400 | kg/m^3 |
| `angle_of_repose` | 35 | deg |
| `h_calcination` | 1.78e+06 | J/kg |
| `h_clinkerisation` | 420000 | J/kg |
| `A_calcination` | 151990 | 1/s |
| `E_calcination` | 170000 | J/mol |
| `A_clinker` | 4.7308e+06 | 1/s |
| `E_clinker` | 280000 | J/mol |
| `fuel_lhv` | 2.6e+07 | J/kg |
| `air_fuel_ratio` | 10.5 | - |
| `excess_air` | 1.15 | - |
| `flame_length` | 15 | m |
| `emissivity_gas` | 0.25 | - |
| `h_convective` | 30 | W/(m^2 K) |
| `h_wall_bed` | 500 | W/(m^2 K) |
| `T_feed` | 1073 | K |
| `T_secondary_air` | 1373 | K |
| `T_ambient` | 300 | K |
| `fuel_min` | 1.2 | kg/s |
| `precision_floor` | 0.0005 | - |
| `fuel_max` | 2.4 | kg/s |
| `rpm_min` | 2 | rpm |
| `rpm_max` | 4.5 | rpm |
| `fuel_nominal` | 1.78 | kg/s |
| `rpm_nominal` | 3 | rpm |
| `feed_noise_std` | 2 | kg/s |
| `lime_band` | 0.006 | - |
| `T_bz_max` | 1900 | K |
| `T_bz_min` | 1620 | K |
| `lime_max` | 0.05 | - |
| `fuel_weight` | 0 | - |
| `coal_price_usd` | 113 | USD/t |
| `coal_price_basis` | 2.51208e+10 | J/t |
| `usd_per_eur` | 1.0824 | USD/EUR |
| `co2_factor` | 9.46e-11 | t/J |
| `co2_price` | 64.8 | EUR/t |
| `clinker_value` | 58.8 | EUR/t |
| `off_spec_value` | 58.8 | EUR/t |
| `off_spec_per_percent` | 0 | EUR/t per % |

