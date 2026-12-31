# 3D holding pattern

<p align="center"><img src="../../videos/plane3d_racetrack/pid_output.gif" width="480px"/></p>

Fly a holding pattern, two straight legs joined by half circles, at a target altitude with the 3D airliner. The observation gives the signed cross-track error, the tangent heading and the curvature at the nearest point of the pattern, so the work is in the transitions between straight and turning flight. What the hold costs is the fuel it burns, at whatever speed the aircraft flies under the maximum holding airspeed.

```python
import target_gym as tg

env, params = tg.make("plane3d_racetrack")
```

| | |
|---|---|
| Action space | `Box((3,))`, all actions in [-1, 1] |
| Observation space | `Box((25,))` |
| Tracked variable(s) | altitude (m) |
| Episode length | 1200 steps of 1 s (20 min) |
| Cite as | `TargetGym/plane3d_racetrack-v2`, with the package version |
| Status | Scored |
| Physics | [contract](https://github.com/YannBerthelot/TargetGym/blob/main/src/target_gym/plane3d/PHYSICS.md) |

## Action space

Actions are normalised to `[-1, 1]` and mapped onto the plant's real
actuator range inside the environment.

| # | meaning | min | max |
|---|---|---|---|
| 0 | throttle | -1 | 1 |
| 1 | pitch demand | -1 | 1 |
| 2 | bank demand | -1 | 1 |

## Observation space

25 values in the plant's own units. The space declares no bounds (it spans the float32 range), so scale them before training. The reward scores `obs[2]` against `obs[10]`.

| # | meaning |
|---|---|
| 0-9 | the aircraft's state, as in `plane3d_heading` |
| 10 | target altitude (m) |
| 11 | x offset from the pattern's centre (m) |
| 12 | y offset from the pattern's centre (m) |
| 13 | turn radius of the pattern (m) |
| 14 | direction of the legs (rad) |
| 15 | throttle, 0 to 1 |
| 16 | elevator deflection (rad) |
| 17 | aileron deflection (rad) |
| 18 | cross-track error to the nearest point, positive outside the pattern (m) |
| 19 | heading of the pattern at the nearest point (rad) |
| 20 | signed curvature at the nearest point, 0 on the legs (1/m) |
| 21 | the hold's half leg (m) |
| 22 | the speed the aircraft holds at, green dot for its mass, as a true airspeed (m/s) |
| 23 | airspeed, against the wind and gust (m/s) |
| 24 | normal load factor (g) |

## Rewards

See the environment's `compute_reward`.

Every environment in this suite scores on one contract. The reward is
minus the sum of non-negative costs: a tracking cost where the task
holds a target, a running cost for what the plant consumes or fails to
deliver, and a failure cost for trips out of the operating envelope.
This task's terms are `tracking`, `running`, `economy`, `failure`, reported
each step in `info["reward_terms"]`.
The reward is never positive, and its scale differs
by orders of magnitude between plants. Some plants are
priced in dollars or euros and the rest are dimensionless; the
[per-plant summary](../reward-shaping.md#per-plant-summary) says which.
See [Reward shaping](../reward-shaping.md) for how each cost is built.

## Starting state

`reset` samples the initial condition and the target; state has 42 fields.

## Episode end

**Termination.** None by default. Leaving the operating envelope trips the plant: the step that leaves it is charged the trip cost and sets `info["tripped"]` and `info["trip_cost"]`, and the plant restarts as `reset_env` would while the episode clock keeps running. Episodic use is optional: with `continuing = False` the plant is lost and `terminated` is raised on that step instead. See [Reward shaping](../reward-shaping.md#failure).

**Truncation.** After 1200 steps.

## Baselines

The reference is the task's shipped expert, `tg.make_expert`, frozen as data.

Recorded on the scoring seeds, 200 to 209 of each scenario, at commit `34a6f6b816` (plane3d_racetrack-dev12). The interval is 95 %, over seeds, and over runs too for the learned agents. A scenario's column is the line's saving on that scenario alone. MPC on the observation ran on seeds 200 to 203 of each scenario alone, against the expert on the same windows. There the expert's J is 0.6458. The Trips column counts the episodes in which a line tripped at least once, of 70 for a line on every seed (7 scenarios of 10 seeds), of 28 for MPC on the observation (its 4 seeds) and of 2100 for PPO and SAC (30 runs on every seed).

| Baseline | J (kg of fuel a second a step) | Saving | Interval | `normal` | `calm` | `moderate_wind` | `high_hold_wind` | `low_hold_wind` | `worst_zone` | `design_wind_low` | Trips |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Doing nothing (actuators held) | 4673 | -719,072.0 % | [-773,989.9 %, -663,679.6 %] | -731,635.4 % | -732,571.7 % | -707,901.6 % | -744,843.8 % | -615,929.6 % | -730,246.8 % | -618,704.8 % | 0 |
| Expert (the frozen reference) | 0.6498 | +0.0 % | [+0.0 %, +0.0 %] | +0.0 % | +0.0 % | +0.0 % | +0.0 % | +0.0 % | +0.0 % | +0.0 % | 0 |
| MPC on the observation | 0.6272 (seeds 200 to 203) | +2.9 % | [+2.6 %, +3.2 %] | +3.3 % | +3.2 % | +2.7 % | +2.3 % | +0.8 % | +3.5 % | +0.5 % | 0 |
| PPO, 30 runs | 1.42e+05 | -21,848,493.0 % | [-40,381,453.8 %, -7,330,166.8 %] | -21,618,547.3 % | -21,646,828.0 % | -18,232,061.9 % | -9,625,908.4 % | -43,751,694.6 % | -21,334,280.5 % | -41,348,681.8 % | 397 |
| SAC, 30 runs | 8453 | -1,300,777.1 % | [-3,600,704.4 %, -261,476.8 %] | -1,222,713.1 % | -1,224,350.8 % | -1,221,757.0 % | -289,823.8 % | -2,296,528.3 % | -1,221,619.3 % | -5,639,639.5 % | 41 |

PPO trained 30 runs of 204,800 steps in 2188.9 s on 8 CPUs allotted by labd, of the 8 it could run on (cpu, JAX 0.11.2, ajax 0.9.0). On the seed pairs where neither PPO nor the reference tripped, PPO saves -601,664.6 % (descriptive: those pairs are chosen by the outcome). PPO moved the actuators 1.72 times as far as the reference and changed direction 0.417 times as often.

SAC trained 30 runs of 204,800 steps in 19829.4 s on 8 CPUs allotted by labd, of the 8 it could run on (cpu, JAX 0.11.2, ajax 0.9.0). On the seed pairs where neither SAC nor the reference tripped, SAC saves -243,133.1 % (descriptive: those pairs are chosen by the outcome). SAC moved the actuators 6.9 times as far as the reference and changed direction 1.98 times as often.

PPO trained with reward: measured; scenarios: the score's weights, one draw per episode; window: scored, with its edge charge. PPO's gamma is 0.99, a fallback, since section 6 gives the task no time constant, and PPO ran agent seeds 10 to 39. SAC trained with reward: measured; scenarios: the score's weights, one draw per episode; window: scored, with its edge charge. SAC's gamma is 0.99, a fallback, since section 6 gives the task no time constant, and SAC ran agent seeds 10 to 39. PPO normalised observations and rewards; SAC normalised observations and rewards.

The lines were recorded on Python 3.13.18 and JAX 0.6.2 (PPO, 30 runs: Python 3.14.10 and JAX 0.11.2; SAC, 30 runs: Python 3.14.10 and JAX 0.11.2).

The room, the best line's saving over the expert, is +2.9 % [+2.6 %, +3.2 %], from the MPC on the observation line. It is an upper bound on what a deployed controller would gain: the MPC plans on the task's own model, estimating only the state, and no plant's controller has its model exact.

The [task card](../cards/plane3d_racetrack.md) also gives the prices and what the task does not model.

## Arguments

The scored configuration, which `tg.make` returns. A keyword argument changes one field, as in `tg.make("plane3d_racetrack", max_steps_in_episode=...)`.

| parameter | value | unit |
|---|---|---|
| `delta_t` | 1 | s |
| `max_steps_in_episode` | 1200 | steps |
| `sensor_noise_scale` | 1 | - |
| `actuator_dead_band` | 0 | fraction of span |
| `actuator_stiction` | 0 | fraction of span |
| `action_noise` | 0 | fraction of span |
| `actuator_rate` | 0 | fraction of span per delta_t unit |
| `actuator_lag` | 0 | delta_t units |
| `gravity` | 9.81 | m/s^2 |
| `initial_mass` | 73500 | kg |
| `thrust_output_at_sea_level` | 197840 | N |
| `air_density_at_sea_level` | 1.225 | kg/m^3 |
| `frontal_surface` | 12.6 | m^2 |
| `wings_surface` | 122.6 | m^2 |
| `C_x0` | 0.095 | - |
| `C_z0` | 0.9 | - |
| `initial_fuel_quantity` | 19088 | kg |
| `specific_fuel_consumption` | 0.0175 | kg/(kN.s) |
| `fuel_static` | 1.04e-05 | kg/(N.s) |
| `fuel_speed_slope` | 3.38e-08 | kg/(N.m) |
| `power_response_rate` | 0.588235 | 1/s |
| `idle_power` | 0.05 | - |
| `stick_response_rate` | 16.6667 | 1/s |
| `aileron_response_rate` | 16.6667 | 1/s |
| `surface_rate_limit` | 0.523599 | rad/s |
| `load_factor_max` | 2.5 | g |
| `load_factor_min` | -1 | g |
| `ap_load_increment` | 0.2 | g |
| `vmo_eas` | 180.056 | m/s |
| `mmo` | 0.82 | - |
| `buffet_mach` | 0.3 | - |
| `buffet_slope` | 1.4 | - |
| `bank_limit` | 1.0472 | rad |
| `aspect_ratio` | 9.48 | - |
| `aileron_effectiveness` | 0.4 | - |
| `cl_alpha` | 0.08378 | 1/deg |
| `sweep_half_chord` | 0.38186 | rad |
| `cl0` | 0.2 | - |
| `cd0` | 0.02 | - |
| `k` | 0.045 | - |
| `aoa_stall` | 15.5 | deg |
| `CL_max` | 1.5 | - |
| `CL_min` | -1 | - |
| `aoa_stall_width` | 3 | deg |
| `M_crit` | 0.8 | - |
| `k_shock_stall` | 4 | - |
| `shock_stall_floor` | 0.25 | - |
| `k_drag` | 5 | - |
| `pitch_gyration_radius` | 8.666 | m |
| `roll_gyration_radius` | 5.039 | m |
| `moment_arm_stabilizer` | 13.36 | m |
| `moment_arm_wings` | 0.822 | m |
| `stabilizer_surface` | 31 | m^2 |
| `tail_cl_alpha` | 0.07021 | 1/deg |
| `tail_aspect_ratio` | 5 | - |
| `tail_sweep_half_chord` | 0.411 | rad |
| `tail_k` | 0.0796 | - |
| `tail_CL_max` | 1 | - |
| `tail_aoa_stall` | 15 | deg |
| `tail_efficiency` | 0.9 | - |
| `elevator_effectiveness` | 0.5 | - |
| `downwash_ratio` | 1 | - |
| `stabilizer_setting` | 0.02417 | rad |
| `wingspan` | 34.1 | m |
| `aileron_surface` | 6 | m^2 |
| `moment_arm_aileron` | 14 | m |
| `C_lp` | -0.4 | - |
| `min_alt` | 0 | m |
| `max_alt` | 12191.4 | m |
| `precision_floor` | 1 | m |
| `heading_precision_floor` | 0.0087 | rad |
| `position_precision_floor` | 3 | m |
| `reward_version` | 2 | - |
| `e_floor_altitude` | 30.48 | m |
| `e_tol_altitude` | 30.48 | m |
| `e_floor_heading` | 0.174533 | rad |
| `e_floor_path` | 1389 | m |
| `tracking_exponent` | 2 | - |
| `failure_cost` | 159201 | reward |
| `restart_steps` | 3600 | steps |
| `rho_floor_tracking` | 0 | reward |
| `rho_floor` | 0 | reward |
| `figure8_altitude_amplitude` | 200 | m |
| `initial_z_dot` | 0 | m/s |
| `initial_x_dot` | 200 | m/s |
| `initial_y_dot` | 0 | m/s |
| `initial_theta_dot` | 0 | deg/s |
| `initial_theta` | 0 | deg |
| `initial_phi` | 0 | deg |
| `initial_phi_dot` | 0 | deg/s |
| `initial_heading` | 0 | rad |
| `initial_power` | 1 | - |
| `initial_stick` | 0 | deg |
| `initial_aileron` | 0 | deg |
| `wind_x` | 0 | m/s |
| `wind_y` | 0 | m/s |
| `wind_z` | 0 | m/s |
| `turbulence_sigma` | 0.564 | m/s |
| `turbulence_theta` | 0.2 | 1/s |
| `turbulence_scale_length` | 533.4 | m |
| `gust_roll_rate` | 0 | rad/s |
| `wind_shear_x` | 0 | 1/s |
| `wind_shear_y` | 0 | 1/s |
| `shear_ref_alt` | 0 | m |
| `target_cas` | 149.189 | m/s |
| `target_mach` | 0.78 | - |
| `speed_band` | 5.14444 | m/s |
| `mach_band` | 0.02 | - |
| `e_tol_heading` | 0.174533 | rad |
| `e_tol_path` | 1389 | m |
| `assigned_speed_mode` | 1 | - |
| `holding_rate` | 0.0523599 | rad/s |
| `holding_bank` | 0.523599 | rad |
| `hold_design_bank` | 0.436332 | rad |
| `cost_index` | 0 | kg/min |
| `economy_weight` | 1 | - |
| `economy_scale` | 1 | kg/s |
| `heading_clearance_period` | 0 | s |
| `protected_bank` | 0.523599 | rad |
| `holding_split_altitude` | 4267.2 | m |
| `holding_leg_low` | 60 | s |
| `holding_leg_high` | 90 | s |
| `holding_cap_low` | 118.322 | m/s |
| `holding_cap_high` | 136.328 | m/s |
| `wind_tau` | 2010 | s |

