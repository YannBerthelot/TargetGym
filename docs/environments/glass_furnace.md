# Glass Furnace

<p align="center"><img src="../../videos/glass_furnace/pid_output.gif" width="480px"/></p>

Keep a float furnace's glass fined and at forming temperature where it leaves for the bath, at the least cost, by setting the fuel valve, the electric boost, the firing's tilt along the ports and the cullet share drawn from the silo. Quality is read only at the cold end, about 18 minutes after the glass leaves; the melt answers a valve move over about two days; the gas's heating value is read every 4 minutes, and the batch blanket and the sulfate walk unseen. Backing off too far from the defect limit costs fuel, too little loses glass. Every rise of the bath where it touches its hot blocks, and fining pushed past the last port, costs plates.

```python
import target_gym as tg

env, params = tg.make("glass_furnace")
```

| | |
|---|---|
| Action space | `Box((4,))`, all actions in [-1, 1] |
| Observation space | `Box((16,))` |
| Tracked variable(s) | fining share read at the cold end |
| Episode length | 5040 steps of 120 s (7 days) |
| Cite as | `TargetGym/glass_furnace-v1`, with the package version |
| Status | Scored |
| Physics | [contract](https://github.com/YannBerthelot/TargetGym/blob/main/src/target_gym/glass_furnace/PHYSICS.md) |

## Action space

Actions are normalised to `[-1, 1]` and mapped onto the plant's real
actuator range inside the environment.

| # | meaning | min | max |
|---|---|---|---|
| 0 | fuel valve | -1 | 1 |
| 1 | boost | -1 | 1 |
| 2 | port tilt | -1 | 1 |
| 3 | cullet share | -1 | 1 |

## Observation space

16 values in the plant's own units. The space declares no bounds (it spans the float32 range), so scale them before training. The reward scores `obs[4]` against `obs[5]`.

| # | meaning |
|---|---|
| 0 | crown couple in bay 3, K |
| 1 | floor couple under bay 3, K |
| 2 | floor couple at the melter's end, K |
| 3 | canal, K |
| 4 | fining share read at the cold end, 0.3 h late |
| 5 | fining pass mark, 0.5 |
| 6 | refiner cooling, share of its capacity |
| 7 | valve after the crown override, kg/s |
| 8 | pull charged, kg/s |
| 9 | pull planned `pull_notice_h` ahead, kg/s |
| 10 | cullet ratio charged |
| 11 | batch line, m, every 30 min |
| 12 | defects per plate read at the cold end, 0.3 h late |
| 13 | boost power, MW |
| 14 | cullet silo, t |
| 15 | gas heating value read by the plant's chromatograph, MJ/kg, one 4 min cycle late |

## Rewards

See the environment's `compute_reward`.

Every environment in this suite scores on one contract. The reward is
minus the sum of non-negative costs: a tracking cost where the task
holds a target, a running cost for what the plant consumes or fails to
deliver, and a failure cost for trips out of the operating envelope.
This task's terms are `running`, `tracking`, `failure`, reported
each step in `info["reward_terms"]`.
The reward is never positive, and its scale differs
by orders of magnitude between plants. Some plants are
priced in dollars or euros and the rest are dimensionless; the
[per-plant summary](../reward-shaping.md#per-plant-summary) says which.
See [Reward shaping](../reward-shaping.md) for how each cost is built.

## Starting state

`reset` samples the initial condition and the target; state has 23 fields.

## Episode end

**Termination.** None: nothing trips this plant. See [Reward shaping](../reward-shaping.md#failure).

**Truncation.** After 5040 steps.

## Baselines

The reference is the reference ladder's `cascade` rung, frozen as data: the ladder keeps the cheapest rung on its seeds, so its cost picked it. It differs from the shipped expert, `tg.make_expert`; on this card, "expert" names the reference.

Recorded on the scoring seeds, 200 to 209 of each scenario, at commit `d36855b3ea` (glass_furnace-dev7). The interval is 95 %, over seeds, and over runs too for the learned agents. A scenario's column is the line's saving on that scenario alone. The Trips column counts the episodes in which a line tripped at least once, of 50 for a line on every seed (5 scenarios of 10 seeds) and of 1500 for PPO and SAC (30 runs on every seed).

| Baseline | J (EUR a step) | Saving | Interval | `normal` | `gas_rich` | `gas_lean` | `pull_up` | `pull_down` | Trips |
|---|---|---|---|---|---|---|---|---|---|
| Doing nothing (actuators held) | 99.61 | -58.7 % | [-68.1 %, -49.3 %] | -12.5 % | -39.2 % | -298.2 % | -250.2 % | -56.4 % | 0 |
| Expert (the frozen reference) | 62.78 | +0.0 % | [+0.0 %, +0.0 %] | +0.0 % | +0.0 % | +0.0 % | +0.0 % | +0.0 % | 0 |
| MPC on the observation | 61.29 | +2.4 % | [+1.2 %, +3.5 %] | +2.4 % | +1.7 % | +1.2 % | +3.9 % | +3.6 % | 0 |
| PPO, 30 runs | 447.3 | -612.5 % | [-794.0 %, -442.7 %] | -616.9 % | -572.1 % | -696.3 % | -545.0 % | -531.8 % | 0 |
| SAC, 30 runs | 174.5 | -178.0 % | [-261.9 %, -114.6 %] | -178.2 % | -174.3 % | -180.6 % | -169.2 % | -186.1 % | 0 |

PPO trained 30 runs of 204,800 steps in 82.6 s on 8 CPUs allotted by labd, of the 8 it could run on (cpu, JAX 0.11.2, ajax 0.5.0).

SAC trained 30 runs of 204,800 steps in 13467.7 s on 8 CPUs allotted by labd, of the 8 it could run on (cpu, JAX 0.11.2, ajax 0.5.0).

The PPO and SAC lines are a preliminary slice, not a protocol result: they trained on the measured reward but on `tg.make`'s single default configuration rather than the score's scenario mix, over whole episodes with no edge charge, at gamma 0.99 on agent seeds 0 to 29. PPO normalised observations and rewards; SAC normalised neither.

Every line was recorded on Python 3.14.10 and JAX 0.11.2.

The room, the best line's saving over the expert, is +2.4 % [+1.2 %, +3.5 %], from the MPC on the observation line. It is an upper bound on what a deployed controller would gain: the MPC plans on the task's own model, estimating only the state, and no plant's controller has its model exact.

The [task card](../cards/glass_furnace.md) also gives the prices and what the task does not model.

## Arguments

The scored configuration, which `tg.make` returns. A keyword argument changes one field, as in `tg.make("glass_furnace", max_steps_in_episode=...)`.

| parameter | value | unit |
|---|---|---|
| `delta_t` | 120 | s |
| `max_steps_in_episode` | 5040 | steps |
| `sensor_noise_scale` | 1 | - |
| `actuator_dead_band` | 0 | fraction of span |
| `actuator_stiction` | 0 | fraction of span |
| `action_noise` | 0 | fraction of span |
| `actuator_rate` | 0 | fraction of span per delta_t unit |
| `actuator_lag` | 0 | delta_t units |
| `gas_price` | 60.5 | EUR/MWh |
| `lost_glass_price` | 600 | EUR/t |
| `pull` | 5.79 | kg/s |
| `cullet` | 0.25 | - |
| `thickness` | 0.2 | m |
| `sulfate` | 0.01 | - |
| `canal_target` | 1373.15 | K |
| `fining_pass` | 0.5 | - |
| `e_floor` | 0.005 | - |
| `crown_high` | 1903.15 | K |
| `fuel_min` | 0.25 | kg/s |
| `fuel_max` | 0.75 | kg/s |
| `override_margin` | 5 | K |
| `override_gain` | 0.0101 | kg/s per K |
| `override_ti` | 7200 | s |
| `cooling_max` | 1.54e+06 | W |
| `cooling_above` | 1 | K |
| `cooling_gain` | 261900 | W/K |
| `cooling_ti` | 7680 | s |
| `pull_change` | 0 | - |
| `pull_ramp_h` | 2 | h |
| `pull_notice_h` | 8 | h |
| `gas_swing` | 0 | - |
| `gas_swing_h` | 6 | h |
| `event_hold_h` | 1e+09 | h |
| `electricity_price` | 183.7 | EUR/MWh |
| `co2_price` | 74 | EUR/t |
| `gas_co2` | 0.20196 | t/MWh |
| `boost_max` | 2.4e+06 | W |
| `tilt_max` | 0.3 | - |
| `tilt` | 0 | - |
| `cullet_min` | 0.1 | - |
| `cullet_max` | 0.45 | - |
| `silo_start` | 125064 | kg |
| `cullet_saving` | 0.25 | - |
| `crown_campaign_cost` | 3.5e+07 | EUR |
| `crown_campaign_years` | 18 | years |
| `crown_sd_ref` | 9.72272 | K |
| `crown_day_h` | 24 | h |
| `reward_version` | 2 | - |
| `failure_cost` | 0 | reward |
| `restart_steps` | 0 | steps |

