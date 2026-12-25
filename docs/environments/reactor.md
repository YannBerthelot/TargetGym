# Reactor

<p align="center"><img src="../../videos/reactor/pid_output.gif" width="480px"/></p>

Run a day of a pressurized water reactor somewhere in the first 90 % of its fuel cycle, with control rods, soluble boron and the turbine's loading rate, knowing the day's load plan: take as much of the plan as the core can carry, hold the average coolant temperature within 1.6 K of its program on either side and the flux difference within 5 % of its target, keep the rods above their insertion limit, and dilute for the fuel's burnup, at the least cost in lost output and effluent. A scored run is charged at its end the boron its core then owes, against what it owed at the reset. Six scenarios weigh baseload days against five kinds of load-follow day (REALITY.md sections 6 and 7).

```python
import target_gym as tg

env, params = tg.make("reactor")
```

| | |
|---|---|
| Action space | `Box((3,))`, all actions in [-1, 1] |
| Observation space | `Box((16,))` |
| Tracked variable(s) | Tavg (K) |
| Episode length | 2880 steps of 30 s (24 h) |
| Cite as | `TargetGym/reactor-v1`, with the package version |
| Status | Scored |
| Physics | [contract](https://github.com/YannBerthelot/TargetGym/blob/main/src/target_gym/reactor/PHYSICS.md) |

## Action space

Actions are normalised to `[-1, 1]` and mapped onto the plant's real
actuator range inside the environment.

| # | meaning | min | max |
|---|---|---|---|
| 0 | rod demand | -1 | 1 |
| 1 | boron flow | -1 | 1 |
| 2 | turbine loading rate | -1 | 1 |

## Observation space

16 values in the plant's own units. The space declares no bounds (it spans the float32 range), so scale them before training. The reward scores `obs[4]` against `obs[5]`.

| # | meaning |
|---|---|
| 0 | `n`, power relative to rated |
| 1 | hot-leg temperature (K) |
| 2 | rod position, +1 fully out, -1 fully in |
| 3 | turbine load: the plan's, or while the turbine reloads after a trip's restart, the reload's |
| 4 | `T_avg` (K) |
| 5 | `T_ref` (K) |
| 6 | `delta_I`, top minus bottom, a fraction of rated |
| 7 | boron in the core (ppm), as the boronmeter read it 20 min ago |
| 8 | hours until the planned ramp down starts, 0 once it has, 24 at most (the dispatch is day-ahead) |
| 9 | hours until the planned ramp up starts, 0 once it has, 24 at most |
| 10 | the recent power the starting xenon is balanced with (rule 16: operators know their power history); after a trip's restart, the power whose balance is the restart's xenon, 1 when it is above full power's |
| 11 | the day's ramp rate, % of rated load a minute, as the dispatch gives it |
| 12 | the day's minimum load, a fraction of rated, as the dispatch gives it |
| 13 | the fraction of its cycle the core has burnt, which the operator's curve book is indexed by |
| 14 | the dispatch plan's load now, a fraction of rated: what the turbine may take, where observation 3 is what it takes |
| 15 | the offset's penalty deviation time over the last 24 h, in hours, as the process computer keeps it (NUREG-1431, B 3.2.3A) |

## Rewards

See the environment's `compute_reward`.

Every environment in this suite scores on one contract. The reward is
minus the sum of non-negative costs: a tracking cost where the task
holds a target, a running cost for what the plant consumes or fails to
deliver, and a failure cost for trips out of the operating envelope.
This task's terms are `tracking`, `running`, `failure`, reported
each step in `info["reward_terms"]`.
The reward is never positive, and its scale differs
by orders of magnitude between plants. Some plants are
priced in dollars or euros and the rest are dimensionless; the
[per-plant summary](../reward-shaping.md#per-plant-summary) says which.
See [Reward shaping](../reward-shaping.md) for how each cost is built.

## Starting state

`reset` samples the initial condition and the target; state has 49 fields.

## Episode end

**Termination.** None by default. Leaving the operating envelope trips the plant: the step that leaves it is charged the trip cost and sets `info["tripped"]` and `info["trip_cost"]`, and the plant restarts as `reset_env` would while the episode clock keeps running. Episodic use is optional: with `continuing = False` the plant is lost and `terminated` is raised on that step instead. See [Reward shaping](../reward-shaping.md#failure).

**Truncation.** After 2880 steps.

## Baselines

The reference is the task's shipped expert, `tg.make_expert`, frozen as data.

Recorded on the scoring seeds, 200 to 209 of each scenario, at commit `c8289a8bbd` (reactor-dev10). The interval is 95 %, over seeds, and over runs too for the learned agents. A scenario's column is the line's saving on that scenario alone. The Trips column counts the episodes in which a line tripped at least once, of 40 for a line on every seed (4 scenarios of 10 seeds) and of 1200 for PPO and SAC (30 runs on every seed).

| Baseline | J (USD a step) | Saving | Interval | `baseload` | `edf_daily` | `krsko_slow` | `fast_return` | Trips |
|---|---|---|---|---|---|---|---|---|
| Doing nothing (actuators held) | 43.22 | -9,333.6 % | [-36,086.6 %, -3,907.3 %] | -21,043.9 % | -5,717.9 % | -45,262.1 % | -4,503.5 % | 30 |
| Expert (the frozen reference) | 0.4582 | +0.0 % | [+0.0 %, +0.0 %] | +0.0 % | +0.0 % | +0.0 % | +0.0 % | 0 |
| MPC on the observation | 0.1438 | +68.6 % | [+53.2 %, +71.7 %] | +5.3 % | +75.8 % | +36.1 % | +77.3 % | 0 |
| PPO, 30 runs | 1.274e+05 | -27,814,126.5 % | [-88,024,491.7 %, -6,959,900.9 %] | -373,622,395.7 % | -2,219,638.1 % | -16,990,727.6 % | -2,345,280.8 % | 1198 |
| SAC, 30 runs | 9416 | -2,055,199.6 % | [-6,575,449.6 %, -804,485.1 %] | -26,832,868.5 % | -209,802.8 % | -1,674,846.6 % | -159,109.8 % | 1173 |

PPO trained 30 runs of 204,800 steps in 179 s on 24 cores (cpu, JAX 0.11.2, ajax 0.5.0).

SAC trained 30 runs of 204,800 steps in 16936.3 s on 32 cores (cpu, JAX 0.11.2, ajax 0.5.0).

The PPO and SAC lines are a preliminary slice, not a protocol result: they trained on the measured reward but on `tg.make`'s single default configuration rather than the score's scenario mix, over whole episodes with no edge charge, at gamma 0.99 on agent seeds 0 to 29. PPO normalised observations and rewards; SAC normalised neither.

The record does not name the Python and the JAX its lines ran on.

The room, the best line's saving over the expert, is +68.6 % [+53.2 %, +71.7 %], from the MPC on the observation line. It is an upper bound on what a deployed controller would gain: the MPC plans on the task's own model, estimating only the state, and no plant's controller has its model exact.

The [task card](../cards/reactor.md) also gives the prices and what the task does not model.

## Arguments

The scored configuration, which `tg.make` returns. A keyword argument changes one field, as in `tg.make("reactor", max_steps_in_episode=...)`.

| parameter | value | unit |
|---|---|---|
| `delta_t` | 5 | s |
| `max_steps_in_episode` | 2880 | steps |
| `sensor_noise_scale` | 1 | - |
| `actuator_dead_band` | 0 | fraction of span |
| `actuator_stiction` | 0 | fraction of span |
| `action_noise` | 0 | fraction of span |
| `actuator_rate` | 0 | fraction of span per delta_t unit |
| `actuator_lag` | 0 | delta_t units |
| `Lambda_gen` | 0.0001 | s |
| `alpha_fuel` | -3e-05 | 1/K |
| `alpha_coolant` | -0.00012 | 1/K |
| `alpha_tilt` | -0.0003 | 1/K |
| `T_fuel_ref` | 1051.4 | K |
| `T_coolant_ref` | 580.2 | K |
| `rho_ext_min` | -0.015 | - |
| `rho_ext_max` | 0 | - |
| `rod_speed` | 0.00526316 | 1/s |
| `rod_stroke_steps` | 228 | steps |
| `rod_park` | 0.0131579 | - |
| `boron_ref` | 1690 | ppm |
| `boron_worth` | -8e-05 | 1/ppm |
| `dilution_flow` | 10 | kg/s |
| `boration_flow` | 3 | kg/s |
| `boric_acid_ppm` | 7800 | ppm |
| `primary_mass` | 250000 | kg |
| `boron_delay` | 20 | 30 s steps |
| `alpha_coolant_end` | -0.0006 | 1/K |
| `boron_worth_end` | -0.000109 | 1/ppm |
| `turbine_rate` | 0.000833333 | 1/s |
| `valve_margin` | 1.05 | fraction of rated steam flow |
| `steam_slope` | 4618.5 | K |
| `loading_stop` | 5.55556 | K |
| `relief_temperature` | 570 | K |
| `relief_accumulation` | 0.03 | fraction of the set pressure |
| `sigma_x` | 2.72e-18 | cm^2 |
| `D_diffusion` | 4.99301 | cm |
| `alpha_power` | 3.64e-16 | cm^2 s |
| `Sigma_f` | 0.14 | 1/cm |
| `nu_Sigma_f` | 0.3904 | 1/cm |
| `gamma_x` | 0.0046 | - |
| `gamma_I` | 0.061 | - |
| `H_core` | 365.8 | cm |
| `Phi_full` | 2.69333e+13 | 1/cm^2/s |
| `P_thermal_ref` | 3e+09 | W |
| `C_fuel` | 3.3e+07 | J/K |
| `C_coolant` | 4.7e+08 | J/K |
| `C_cold` | 9.3e+08 | J/K |
| `UA` | 6.6e+06 | W/K |
| `m_dot_cp` | 9e+07 | W/K |
| `UA_sg` | 1.36364e+08 | W/K |
| `C_sg` | 1e+09 | J/K |
| `T_avg_no_load` | 564.8 | K |
| `T_avg_full_load` | 580.2 | K |
| `sigma_phi0` | 5.75372e-05 | 1/s |
| `gamma_ratio` | 0.0754098 | - |
| `rho_Xe_full` | 0.025 | - |
| `n_min` | 0.01 | - |
| `precision_floor` | 0.05 | K |
| `n_max` | 1.09 | - |
| `T_fuel_max` | 1473 | K |
| `T_fuel_min` | 500 | K |
| `T_coolant_max` | 610 | K |
| `T_avg_min` | 556 | K |
| `floor_allowed` | 900 | s |
| `rod_motion_weight` | 0.02 | - |
| `load_min` | 0.5 | - |
| `load_ramp_rate` | 0.000333333 | 1/s |
| `demand_theta` | 0.00333333 | 1/s |
| `demand_sigma` | 0.000408 | 1/s^0.5 |
| `P_electric_GW` | 1 | GW |
| `spot_price_per_MWh` | 80 | $/MWh |
| `initial_tilt_share` | 0.108147 | - |
| `reward_version` | 2 | - |
| `e_floor` | 0.05 | K |
| `e_tol` | 1.6 | K |
| `tracking_exponent` | 1 | - |
| `imbalance_multiple` | 0.0023 | 1/K |
| `rod_step_price` | 0 | $/step |
| `ao_band` | 0.05 | - |
| `ao_ref` | 0 | - |
| `ao_allowed` | 3600 | s |
| `ao_half_power` | 0.5 |  |
| `ao_free_power` | 0.15 |  |
| `derate_to` | 0.5 |  |
| `derate_price_per_MWh` | 80 | $/MWh |
| `ao_strict_power` | 0.9 |  |
| `ao_strict_allowed` | 1800 | s |
| `ao_limit_high` | 0.11 | - |
| `ao_limit_low` | 0.31 | - |
| `ao_limit_allowed` | 1800 | s |
| `ril_full` | 0.22 |  |
| `ril_half` | 0.78 |  |
| `ril_restore` | 7200 | s |
| `ril_allowed` | 28800 | s |
| `dnb_margin` | 2.83333 | K |
| `dnb_restore` | 7200 | s |
| `dnb_allowed` | 28800 | s |
| `mode_2_load` | 0.05 | - |
| `effluent_price` | 0.0628 | $/kg |
| `failure_cost` | 666.667 | reward |
| `restart_steps` | 5760 | steps |
| `standby_steps` | 720 | steps |
| `restart_load` | 0.15 | fraction of rated load |
| `reload_knee` | 0.5 | fraction of rated load |
| `reload_fast_rate` | 4.16667e-05 | 1/s |
| `reload_rate` | 8.33333e-06 | 1/s |
| `rho_floor_tracking` | 0.0766667 | reward |
| `rho_floor` | 0.0766667 | reward |

