# Altitude hold

<p align="center"><img src="../../videos/plane/pid_output.gif" width="480px"/></p>

Cruise an A320-class airliner at its assigned level and speed for 30 min, through one zone of light turbulence, with throttle and a pitch demand. Redesigned on 2026-11-08 under charter Amendment 2 from REALITY.md and COLD_REVIEW.md; the section *Amendment 2: `plane`* below gives every change and the status of every number it brought in.

```python
import target_gym as tg

env, params = tg.make("plane")
```

| | |
|---|---|
| Action space | `Box((2,))`, all actions in [-1, 1] |
| Observation space | `Box((12,))` |
| Tracked variable(s) | altitude (m) |
| Episode length | 1800 steps of 1 s (30 min) |
| Cite as | `TargetGym/plane-v2`, with the package version |
| Status | Scored |
| Physics | [contract](https://github.com/YannBerthelot/TargetGym/blob/main/src/target_gym/plane/PHYSICS.md) |

## Action space

Actions are normalised to `[-1, 1]` and mapped onto the plant's real
actuator range inside the environment.

| # | meaning | min | max |
|---|---|---|---|
| 0 | throttle | -1 | 1 |
| 1 | pitch demand | -1 | 1 |

## Observation space

12 values in the plant's own units. The space declares no bounds (it spans the float32 range), so scale them before training. The reward scores `obs[1]` against `obs[6]`.

| # | meaning |
|---|---|
| 0 | `x_dot`, horizontal speed (m/s) |
| 1 | `z`, altitude (m) |
| 2 | `z_dot`, vertical speed (m/s) |
| 3 | `theta`, pitch angle (rad) |
| 4 | `theta_dot`, pitch rate (rad/s) |
| 5 | `gamma`, flight-path angle (rad) |
| 6 | target altitude (m) |
| 7 | throttle, 0 to 1 |
| 8 | elevator deflection (rad) |
| 9 | commanded airspeed (m/s) |
| 10 | airspeed, true, against the wind and gust (m/s) |
| 11 | normal load factor at the end of the step (g) |

## Rewards

See the environment's `compute_reward`.

Every environment in this suite scores on one contract. The reward is
minus the sum of non-negative costs: a tracking cost where the task
holds a target, a running cost for what the plant consumes or fails to
deliver, and a failure cost for trips out of the operating envelope.
This task's terms are `tracking`, `running`, `level_off`, `economy`, `failure`, reported
each step in `info["reward_terms"]`.
The reward is never positive, and its scale differs
by orders of magnitude between plants. Some plants are
priced in dollars or euros and the rest are dimensionless; the
[per-plant summary](../reward-shaping.md#per-plant-summary) says which.
See [Reward shaping](../reward-shaping.md) for how each cost is built.

## Starting state

`reset` samples the initial condition and the target; state has 33 fields.

## Episode end

**Termination.** None by default. Leaving the operating envelope trips the plant: the step that leaves it is charged the trip cost and sets `info["tripped"]` and `info["trip_cost"]`, and the plant restarts as `reset_env` would while the episode clock keeps running. Episodic use is optional: with `continuing = False` the plant is lost and `terminated` is raised on that step instead. The aircraft trips only when it reaches the ground. See [Reward shaping](../reward-shaping.md#failure).

**Truncation.** After 1800 steps.

## Baselines

The reference is the task's shipped expert, `tg.make_expert`, frozen as data.

Recorded on the scoring seeds, 200 to 209 of each scenario, at commit `34a6f6b816` (plane-dev9). The interval is 95 %, over seeds, and over runs too for the learned agents. A scenario's column is the line's saving on that scenario alone. MPC on the observation ran on seeds 200 to 203 of each scenario alone, against the expert on the same windows. There the expert's J is 1.011. The Trips column counts the episodes in which a line tripped at least once, of 90 for a line on every seed (9 scenarios of 10 seeds), of 36 for MPC on the observation (its 4 seeds) and of 2700 for PPO and SAC (30 runs on every seed).

| Baseline | J (seconds of the reference cruise's fuel and time a step) | Saving | Interval | `normal` | `calm` | `heavy_high` | `light_low` | `worst_zone` | `long_zone` | `wave_downdraft` | `wave_headwind_loss` | `severe_zone` | Trips |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Doing nothing (actuators held) | 4.401 | -337.2 % | [-442.4 %, -232.3 %] | -311.3 % | -289.7 % | -299.8 % | -368.2 % | -623.8 % | -340.7 % | -1,045.9 % | -821.4 % | -4,064.2 % | 0 |
| Expert (the frozen reference) | 1.006 | +0.0 % | [+0.0 %, +0.0 %] | +0.0 % | +0.0 % | +0.0 % | +0.0 % | +0.0 % | +0.0 % | +0.0 % | +0.0 % | +0.0 % | 0 |
| MPC on the observation | 1.008 (seeds 200 to 203) | +0.3 % | [+0.3 %, +0.4 %] | +0.4 % | +0.3 % | +0.5 % | +0.1 % | +0.4 % | +0.3 % | +0.4 % | +0.2 % | +21.0 % | 0 |
| PPO, 30 runs | 1.89e+05 | -18,778,235.1 % | [-45,205,555.6 %, -99,983.0 %] | -17,411,941.0 % | -19,696,213.7 % | -14,665,751.1 % | -30,268,920.7 % | -13,872,822.3 % | -18,157,707.6 % | -16,804,098.0 % | -18,229,652.2 % | -5,325,277.1 % | 179 |
| SAC, 30 runs | 54.06 | -5,271.2 % | [-8,324.0 %, -2,907.4 %] | -5,191.9 % | -5,106.9 % | -3,064.3 % | -7,671.2 % | -6,557.4 % | -5,012.2 % | -5,880.3 % | -5,575.5 % | -162,152.7 % | 1 |

PPO trained 30 runs of 204,800 steps in 2667.3 s on 8 CPUs allotted by labd, of the 8 it could run on (cpu, JAX 0.11.2, ajax 0.9.0). On the seed pairs where neither PPO nor the reference tripped, PPO saves -255,702.6 % (descriptive: those pairs are chosen by the outcome). PPO moved the actuators 2.2 times as far as the reference and changed direction 0.35 times as often.

SAC trained 30 runs of 204,800 steps in 17059.7 s on 8 CPUs allotted by labd, of the 8 it could run on (cpu, JAX 0.11.2, ajax 0.9.0). On the seed pairs where neither SAC nor the reference tripped, SAC saves -5,245.5 % (descriptive: those pairs are chosen by the outcome). SAC moved the actuators 6.66 times as far as the reference and changed direction 1.77 times as often.

PPO trained with reward: measured; scenarios: the score's weights, one draw per episode; window: scored, with its edge charge. PPO's gamma is 0.99, a fallback, since section 6 gives the task no time constant, and PPO ran agent seeds 10 to 39. SAC trained with reward: measured; scenarios: the score's weights, one draw per episode; window: scored, with its edge charge. SAC's gamma is 0.99, a fallback, since section 6 gives the task no time constant, and SAC ran agent seeds 10 to 39. PPO normalised observations and rewards; SAC normalised observations and rewards.

The lines were recorded on Python 3.13.18 and JAX 0.6.2 (PPO, 30 runs: Python 3.14.10 and JAX 0.11.2; SAC, 30 runs: Python 3.14.10 and JAX 0.11.2).

The room, the best line's saving over the expert, is +0.3 % [+0.3 %, +0.4 %], from the MPC on the observation line. It is an upper bound on what a deployed controller would gain: the MPC plans on the task's own model, estimating only the state, and no plant's controller has its model exact.

The [task card](../cards/plane.md) also gives the prices and what the task does not model.

## Arguments

The scored configuration, which `tg.make` returns. A keyword argument changes one field, as in `tg.make("plane", max_steps_in_episode=...)`.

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
| `gravity` | 9.81 | m/s^2 |
| `initial_mass` | 73500 | kg |
| `thrust_output_at_sea_level` | 197840 | N |
| `air_density_at_sea_level` | 1.225 | kg/m^3 |
| `frontal_surface` | 12.6 | m^2 |
| `wings_surface` | 122.6 | m^2 |
| `C_x0` | 0.095 | - |
| `C_z0` | 0.9 | - |
| `initial_fuel_quantity` | 19088 | kg |
| `fuel_static` | 1.04e-05 | kg/(N.s) |
| `fuel_speed_slope` | 3.38e-08 | kg/(N.m) |
| `cl_alpha` | 0.08378 | 1/deg |
| `sweep_half_chord` | 0.38186 | rad |
| `cl0` | 0.2 | - |
| `cd0` | 0.02 | - |
| `k` | 0.045 | - |
| `aoa_stall` | 15.5 | deg |
| `CL_max` | 1.5 | - |
| `CL_min` | -1 | - |
| `aoa_stall_width` | 3 | deg |
| `aspect_ratio` | 9.48 | - |
| `M_crit` | 0.8 | - |
| `k_shock_stall` | 4 | - |
| `shock_stall_floor` | 0.25 | - |
| `precision_floor` | 1 | m |
| `power_response_rate` | 0.588235 | 1/s |
| `idle_power` | 0.05 | - |
| `stick_response_rate` | 16.6667 | 1/s |
| `surface_rate_limit` | 0.523599 | rad/s |
| `load_factor_max` | 2.5 | g |
| `load_factor_min` | -1 | g |
| `ap_load_increment` | 0.2 | g |
| `vmo_eas` | 180.056 | m/s |
| `mmo` | 0.82 | - |
| `buffet_mach` | 0.3 | - |
| `buffet_slope` | 1.4 | - |
| `k_drag` | 5 | - |
| `pitch_gyration_radius` | 8.666 | m |
| `moment_arm_wings` | 0.822 | m |
| `moment_arm_stabilizer` | 13.36 | m |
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
| `reward_version` | 2 | - |
| `e_floor` | 19.812 | m |
| `e_tol` | 19.812 | m |
| `tracking_exponent` | 2 | - |
| `c_hold` | 5.06 | m/s |
| `running_weight` | 1 | - |
| `failure_cost` | 377468 | reward |
| `restart_steps` | 3600 | steps |
| `rho_floor_tracking` | 0 | reward |
| `rho_floor` | 0 | reward |
| `min_alt` | 0 | m |
| `max_alt` | 11917.7 | m |
| `speed_weight` | 0 | - |
| `target_cas` | 149.189 | m/s |
| `target_mach` | 0.78 | - |
| `speed_precision_floor` | 0.5 | m/s |
| `speed_envelope` | 60 | m/s |
| `target_pattern` | 0 | - |
| `target_amplitude` | 800 | m |
| `target_period` | 240 | s |
| `target_steps` | 4 | - |
| `target_chirp_octaves` | 2 | - |
| `initial_z_dot` | 0 | m/s |
| `initial_x_dot` | 200 | m/s |
| `initial_theta_dot` | 0 | deg/s |
| `initial_theta` | 0 | deg |
| `initial_power` | 1 | - |
| `initial_stick` | 0 | deg |
| `wind_x` | 0 | m/s |
| `wind_z` | 0 | m/s |
| `turbulence_sigma` | 0.684 | m/s |
| `turbulence_theta` | 0.2 | 1/s |
| `gust_scale_length` | 533.4 | m |
| `wave_length` | 25000 | m |
| `speed_band` | 5.14444 | m/s |
| `mach_band` | 0.02 | - |
| `cost_index` | 30 | kg/min |
| `economy_weight` | 1 | - |
| `economy_scale` | 1.231 | kg/s |
| `clearance_period` | 300 | s |
| `level_change_rate_min` | 2.54 | m/s |
| `level_off_height` | 304.8 | m |
| `level_off_rate_max` | 7.62 | m/s |
| `level_off_rate_band` | 2.54 | m/s |
| `clearance_level_share` | 0.6 | - |
| `impulse_prob` | 0 | 1/step |
| `wind_shear_x` | 0 | 1/s |
| `shear_ref_alt` | 0 | m |

