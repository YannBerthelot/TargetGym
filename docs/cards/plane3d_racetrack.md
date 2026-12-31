# 3D holding pattern: the task card

Frozen as `TargetGym/plane3d_racetrack-v2` on 2026-12-30 at commit `2439f1e21b` (development stamp plane3d_racetrack-dev12).

## The job

A crew holds an A320 over a fix while ATC sequences the arrivals, burning as little fuel as the hold allows: at the assigned level within 100 ft, on the published pattern within 0.75 NM and 10 deg of its track, never above the maximum holding airspeed. The time is ATC's, so the job is fuel a second.

**The decision.** Every second the agent sets the thrust lever, a pitch demand and a bank demand, flown by the autopilot's protected inner loops. It reads the flight through its instruments (GNSS position, air data, attitudes, the engine), the pattern and the assigned speed; never the gust, the turbulence zone, the inner loop's integrals or the fuel on board.

## The score

The cost is in kg of fuel a second, averaged over each episode after its first 1 steps, charged once for what the store lost and credited for what it gained (`stored_value`). The score is the saving over the reference, 1 - J / J_reference, where J weights each scenario's mean cost by its share of operating time, on the scoring seeds 200 to 209 (`tg.score`).

| Scenario | Weight | What it is |
|---|---|---|
| `normal` | 0.327 | one light zone, still mean air |
| `calm` | 0.280 | still air |
| `moderate_wind` | 0.187 | a steady 30 kt wind |
| `high_hold_wind` | 0.075 | a high hold, 1.5 min legs, in a 50 kt wind |
| `low_hold_wind` | 0.065 | a low hold, 1 min legs, in a 50 kt wind |
| `worst_zone` | 0.047 | one zone at the recorded worst |
| `design_wind_low` | 0.019 | a low hold, 1 min legs, in the wind its area is built for |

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

The MPC plans two set points of the expert's own loops, the speed it holds (up to 30 kt under the assigned one) and how far outside the pattern it flies (up to 1 200 m, on concentric turns), on the closed loop from the shared estimator's belief, re-planning every 16 s over 96 s. So its saving is a lower bound on what control of the thrust, pitch and bank demands could reach (owner, 2026-12-05).

The room, the best line's saving over the reference, is an upper bound on what a deployed controller would gain: the MPC plans on the task's own model, estimating only the state, and no plant's controller has its model exact.

## Prices

| Price | Value | Unit | Trades | Source |
|---|---|---|---|---|
| `fuel_static` | 1.04e-05 | kg/(N s) | the fuel a newton-second of thrust burns, times sqrt(T/T0), plus fuel_speed_slope times the true airspeed: the A320's fuel law. Over the true airspeed it prices a joule of flight energy, at which the energy (speed and height) the window ends with against what it began with is charged or credited once, so slowing down is not free fuel (owner, 2026-12-05) | Mattingly's law in Roux and Scholz's SI form (Hammami 2021, HAW Hamburg, eq. 2.1 and 2.2) |
| `fuel_speed_slope` | 3.38e-08 | kg/(N m) | the fuel law's rise with true airspeed, in the same energy price | Mattingly's law in Roux and Scholz's SI form (Hammami 2021, HAW Hamburg, eq. 2.1 and 2.2) |
| `e_floor_altitude` | 30.48 | m, the band's width; 1 kg/s per width squared | a level more than 100 ft off the assigned one, the holding tolerance, against the fuel a climb or descent trades: (excess / 100 ft)^2 kg a second. The band's width is cited [ACS IR.III.B.S4]; its price per width is ours. Height is charged at the energy price besides, so leaving the band buys no fuel. | ours, not sourced |
| `e_floor_path` | 1389 | m, the band's width; 1 kg/s per width squared | the pattern flown more than 0.75 NM wide, three quarters of the terminal CDI's 1 NM [ACS, AIM], against the bank a wider turn saves: (excess / 0.75 NM)^2 kg a second, ours. A squared charge starts flat at the band's edge, so a policy sits past it only where widening still pays: 6 to 13 m, if widening saves the 1 to 2 % of the fuel a kilometre that turns 300 m wider showed (plane3d/PHYSICS.md). | ours, not sourced |
| `e_floor_heading` | 0.174533 | rad, the band's width; 1 kg/s per width squared | a track more than 10 deg off the pattern's [ACS IR.III.B.S4]: (excess / 10 deg)^2 kg a second, ours. | ours, not sourced |
| `speed_band` | 5.14444 | m/s, the width; 1 kg/s per width squared | speed over the maximum holding airspeed, 230 KIAS to 14 000 ft and 265 above [AIM 5-3-8, IFH ch. 10]: (excess / 10 kt)^2 kg a second, the width AIM 4-4-12's tolerance, the price ours. Under it nothing: the sources give no minimum, and the room lies under the assigned speed. | ours, not sourced |
| `restart_steps` | 3600 | 1 s steps | the ground, the one trip, at 1 h of flight priced at failure_cost a step: provisional, never reached from the holds' FL100 to FL260 | ours, not sourced |

2 of 7 prices have a published source.
The rest stay unsourced (owner, 2026-12-06: accepted, noted: the band and cap prices are ours; on the hidden plants, the airspeed drift (1 kt in 20 min) and the pitch demand's dead band (1 %) have no source, and the static-port delay (2 s) and the attitude bias (0.05 deg) are weakly sourced; owner, 2026-12-08: the static-port delay accepted again, noted as weak, at 0 to 2 s, after a search found no airliner figure (the certified one would sit in ARINC 706, SAE AS8002 or MIL-P-26292, all paywalled)).

## What it does not model

- The minimum speed. The plant does not hold VLS, 1.23 to 1.28 times the 1 g stall, 192 to 202 kt at 73.5 t [Airbus Safety First 24]; the MPC line stays over 201.5 kt by its bounds and flew about 208 kt.
- Airbus's cruise rule on green dot. Safety First #21 says "The crew should not fly below GD" where the thrust margin is thin near the recommended maximum level; the holds here run at FL100 to FL260 with a wide margin, and no source applies the rule to a clean hold, so the score lets a policy hold under green dot, where most of the room lies (owner, 2026-11-24).
- The turns a crew flies. A crew turns at the AIM's 25 deg or standard rate on the published pattern; the score lets a policy fly the turns up to the 0.75 NM band wide at less bank, which is where part of the room lies (about 22 deg at the 95th percentile against the expert's 30).
- The aircraft's mass in a window: 73.5 t in every scenario; green dot moves with the mass only in a stream. Entries and exits: every window starts established on the inbound leg.
- Little room on the low holds: their reference already flies 225 kt, 5 kt under the 230 kt cap, so the MPC saves 0.5 to 0.8 % there.

## Hidden plants and certified values

- **Hidden plants.** [The plane3d_racetrack catalogue](../transfer/plane3d_racetrack.md) lists how its plants differ from the design model and the reference's record on them; `transfer.evaluate("plane3d_racetrack", policy)` runs a policy on them ([Transfer track](../transfer-track.md)).
- **Certified values.** `certified.value("plane3d_racetrack", policy)` gives a policy's expected cost per step, the J above, with its standard error ([Certified values](../certified-evaluation.md)).

## Use it

```python
import gymnasium
import target_gym

env = gymnasium.make("TargetGym/plane3d_racetrack-v2")
```
