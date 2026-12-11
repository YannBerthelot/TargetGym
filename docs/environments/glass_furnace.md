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
| Cite as | `glass_furnace-v7` |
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

## Reference and ceiling

What an agent is measured against: the expected cost per step over the task's weighted scenarios, on seeds 100 to 109, lower is better. An agent's result is its saving over the reference, `1 - cost_agent / cost_reference`.

| Line | What it is | Cost per step | Trips |
|---|---|---|---|
| Best null policy | the cheapest of the simple policies | not current | |
| Reference | the controller to beat | not current | |
| MPC | plans with the true model and the schedules operators know, without the disturbances ahead | not current | |
| Ceiling | the best known plan with the true model, the true state and the future: an achieved cost, not a bound | not current | |

Recorded on an earlier version of this task, so not shown: the best null policy, reference, MPC and ceiling lines, which show again once re-recorded. The room shows again with the reference and the ceiling.

The ceiling reads what the policy does not observe: the glass's temperature and fining through the tank; the gas's heating value, the blanket's thickness and the sulfate, now and ahead; when the gas swing comes and which way; when the pull changes, past its 8 h notice. Part of the room may be out of reach of a policy that reads only the observations.

## Baselines

The recorded comparison was measured on an earlier version of this task, so it is not shown; it shows again once re-recorded.

The plant was rebuilt (attempt 3: a float melter in two dimensions, scored in money on fuel and lost glass). The PID is the reference ladder's first rung, a PI on the cold-end fining reading two sigma above its pass mark. The oracle plans the valve on the env's own step and reward, with the episode's walks foreseen when given its seed, by SLSQP, which does not converge on this plant: its plans bound the ceiling from above (glass_furnace/oracle.py).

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

