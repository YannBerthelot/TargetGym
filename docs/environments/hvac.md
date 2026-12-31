# Building HVAC

<p align="center"><img src="../../videos/hvac/pid_output.gif" width="480px"/></p>

Heat an office through a concrete slab by choosing the supply water temperature, so the room stays in its 21 to 26 C comfort band during occupied hours at the least electricity cost. The slab takes hours to respond, so the policy has to act ahead: it reads the room, slab and water temperatures, the outdoor temperature with its last-24 h mean and next-24 h forecast, the clock, and the tariff with the hours to its next change. Each step is charged, in euros, the heat pump's electricity at the tariff, each occupied kelvin-hour of room outside the band or of floor above its limit. The evaluation also charges, once, any heat the building's store is short at the end of the scored days against their start, at the dearest price heat can cost; a fuller store earns nothing. Nothing trips.

```python
import target_gym as tg

env, params = tg.make("hvac")
```

| | |
|---|---|
| Action space | `Box((1,))`, all actions in [-1, 1] |
| Observation space | `Box((12,))` |
| Tracked variable(s) | zone air temperature (deg C) |
| Episode length | 1152 steps of 900 s (12 days) |
| Cite as | `TargetGym/hvac-v2`, with the package version |
| Status | Scored |
| Physics | [contract](https://github.com/YannBerthelot/TargetGym/blob/main/src/target_gym/hvac/PHYSICS.md) |

## Action space

Actions are normalised to `[-1, 1]` and mapped onto the plant's real
actuator range inside the environment.

| # | meaning | min | max |
|---|---|---|---|
| 0 | supply water temperature | -1 | 1 |

## Observation space

12 values in the plant's own units. The space declares no bounds (it spans the float32 range), so scale them before training. The reward scores `obs[0]` against `obs[8]`.

| # | meaning |
|---|---|
| 0 | room air temperature (C) |
| 1 | outdoor air temperature (C) |
| 2 | mean outdoor temperature over the last 24 h (C) |
| 3 | slab core temperature (C) |
| 4 | return water temperature (C) |
| 5 | supply water temperature (C) |
| 6 | sine of the hour of day |
| 7 | cosine of the hour of day |
| 8 | centre of the comfort band (C) |
| 9 | forecast mean outdoor temperature over the next 24 h (C) |
| 10 | electricity price now (EUR/kWh) |
| 11 | hours until the tariff next changes (a weekend's valle runs on to Monday 08:00) |

## Rewards

See the environment's `compute_reward`.

Every environment in this suite scores on one contract. The reward is
minus the sum of non-negative costs: a tracking cost where the task
holds a target, a running cost for what the plant consumes or fails to
deliver, and a failure cost for trips out of the operating envelope.
This task's terms are `comfort`, `electricity`, `failure`, reported
each step in `info["reward_terms"]`.
The reward is never positive, and its scale differs
by orders of magnitude between plants. Some plants are
priced in dollars or euros and the rest are dimensionless; the
[per-plant summary](../reward-shaping.md#per-plant-summary) says which.
See [Reward shaping](../reward-shaping.md) for how each cost is built.

## Starting state

`reset` samples the initial condition and the target; state has 17 fields.

## Episode end

**Termination.** None: nothing trips this plant. See [Reward shaping](../reward-shaping.md#failure).

**Truncation.** After 1152 steps.

## Baselines

The reference is the reference ladder's `pi` rung, frozen as data: the ladder keeps the cheapest rung on its seeds, so its cost picked it. It differs from the shipped expert, `tg.make_expert`; on this card, "expert" names the reference.

Recorded on the scoring seeds, 200 to 209 of each scenario, at commit `d00fe0bfc7` (hvac-dev7). The interval is 95 %, over seeds, and over runs too for the learned agents. A scenario's column is the line's saving on that scenario alone. MPC on the observation ran on seeds 200 to 203 of each scenario alone, against the expert on the same windows. There the expert's J is 0.007041. The Trips column counts the episodes in which a line tripped at least once, of 30 for a line on every seed (3 scenarios of 10 seeds), of 12 for MPC on the observation (its 4 seeds) and of 900 for PPO and SAC (30 runs on every seed).

| Baseline | J (EUR a step) | Saving | Interval | `normal` | `shoulder_season` | `cold_snap` | Trips |
|---|---|---|---|---|---|---|---|
| Doing nothing (actuators held) | 0.009306 | -29.1 % | [-67.6 %, +11.1 %] | -26.5 % | -55.2 % | -18.4 % | 0 |
| Expert (the frozen reference) | 0.007208 | +0.0 % | [+0.0 %, +0.0 %] | +0.0 % | +0.0 % | +0.0 % | 0 |
| MPC on the observation | 0.005466 (seeds 200 to 203) | +22.4 % | [+14.3 %, +31.6 %] | +19.7 % | +45.1 % | +14.4 % | 0 |
| PPO, 30 runs | 0.8601 | -11,832.6 % | [-16,447.5 %, -8,476.6 %] | -8,334.4 % | -18,064.0 % | -17,625.4 % | 0 |
| SAC, 30 runs | 1.168 | -16,105.1 % | [-29,738.9 %, -5,221.7 %] | -5,324.3 % | -82,245.3 % | -1,220.3 % | 0 |

PPO trained 30 runs of 204,800 steps in 312.2 s on 8 CPUs allotted by labd, of the 8 it could run on (cpu, JAX 0.11.2, ajax 0.9.0). On the seed pairs where neither PPO nor the reference tripped, PPO saves -11,832.6 % (descriptive: those pairs are chosen by the outcome). PPO moved the actuators 0.309 times as far as the reference and changed direction 0.139 times as often.

SAC trained 30 runs of 204,800 steps in 14524.3 s on 8 CPUs allotted by labd, of the 8 it could run on (cpu, JAX 0.11.2, ajax 0.9.0). On the seed pairs where neither SAC nor the reference tripped, SAC saves -16,105.1 % (descriptive: those pairs are chosen by the outcome). SAC moved the actuators 5.72 times as far as the reference and changed direction 1.99 times as often.

PPO trained with reward: measured; scenarios: the score's weights, one draw per episode; window: scored, with its edge charge. PPO's gamma is 0.998958, by section 6's rule of the RL protocol, and PPO ran agent seeds 10 to 39. SAC trained with reward: measured; scenarios: the score's weights, one draw per episode; window: scored, with its edge charge. SAC's gamma is 0.998958, by section 6's rule of the RL protocol, and SAC ran agent seeds 10 to 39. PPO normalised observations and rewards; SAC normalised observations and rewards.

The lines were recorded on Python 3.13.18 and JAX 0.6.2 (PPO, 30 runs: Python 3.14.10 and JAX 0.11.2; SAC, 30 runs: Python 3.14.10 and JAX 0.11.2).

The room, the best line's saving over the expert, is +22.4 % [+14.3 %, +31.6 %], from the MPC on the observation line. It is an upper bound on what a deployed controller would gain: the MPC plans on the task's own model, estimating only the state, and no plant's controller has its model exact.

The [task card](../cards/hvac.md) also gives the prices and what the task does not model.

## Arguments

The scored configuration, which `tg.make` returns. A keyword argument changes one field, as in `tg.make("hvac", max_steps_in_episode=...)`.

| parameter | value | unit |
|---|---|---|
| `delta_t` | 900 | s |
| `max_steps_in_episode` | 1152 | steps |
| `sensor_noise_scale` | 1 | - |
| `actuator_dead_band` | 0 | fraction of span |
| `actuator_stiction` | 0 | fraction of span |
| `action_noise` | 0 | fraction of span |
| `actuator_rate` | 0 | fraction of span per delta_t unit |
| `actuator_lag` | 0 | delta_t units |
| `A_floor` | 150 | m^2 |
| `lambda_at` | 4.5 | - |
| `f_class` | 2.5 | - |
| `cm_per_area` | 110000 | J/(K m^2) |
| `h_is` | 3.45 | W/(m^2 K) |
| `h_ms` | 9.1 | W/(m^2 K) |
| `A_wall` | 120 | m^2 |
| `U_wall` | 0.28 | W/(m^2 K) |
| `A_roof` | 150 | m^2 |
| `U_roof` | 0.18 | W/(m^2 K) |
| `A_window` | 25 | m^2 |
| `U_window` | 1.3 | W/(m^2 K) |
| `g_window` | 0.55 | - |
| `air_changes_per_hour` | 0.5 | 1/h |
| `room_height` | 2.6 | m |
| `slab_thickness` | 0.25 | m |
| `tabs_covering` | 0.8 | - |
| `R_t` | 0.08 | m^2 K/W |
| `water_flow` | 15 | kg/(h m^2) |
| `R_flooring` | 0.125 | m^2 K/W |
| `concrete_density` | 2400 | kg/m^3 |
| `concrete_heat_capacity` | 1000 | J/(kg K) |
| `concrete_conductivity` | 2 | W/(m K) |
| `h_floor` | 10.8 | W/(m^2 K) |
| `h_ceiling` | 6.5 | W/(m^2 K) |
| `c_water` | 4186 | J/(kg K) |
| `T_supply_max` | 49 | degC |
| `T_supply_min` | 15 | degC |
| `source_capacity` | 38 | W/m^2 |
| `cop_carnot_fraction` | 0.52 | - |
| `T_brine` | 0 | degC |
| `frost_on` | 4.4 | degC |
| `frost_off` | 7.2 | degC |
| `T_out_mean` | 5 | degC |
| `T_out_amplitude` | 5 | K |
| `T_out_noise_std` | 3 | K |
| `T_out_mean_tau` | 21600 | s |
| `solar_peak` | 175 | W/m^2 |
| `gain_occupied` | 8 | W/m^2 |
| `gain_unoccupied` | 2 | W/m^2 |
| `occupied_start_h` | 8 | h |
| `occupied_end_h` | 18 | h |
| `band_low` | 21 | degC |
| `band_high` | 26 | degC |
| `floor_surface_max` | 29 | degC |
| `comfort_tolerance` | 2.5 | K |
| `precision_floor` | 0.1 | K |
| `reward_version` | 5 | - |
| `price_valle` | 0.139 | EUR/kWh |
| `price_llano` | 0.184 | EUR/kWh |
| `price_punta` | 0.263 | EUR/kWh |
| `productivity_per_K` | 0.02 | 1/K |
| `occupants_per_m2` | 0.1 | 1/m^2 |
| `labour_cost` | 31.8 | EUR/h |
| `restart_steps` | 0 | steps |
| `failure_cost` | 0 | EUR per step |

