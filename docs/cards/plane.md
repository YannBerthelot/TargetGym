# Altitude hold: the task card

Frozen as `TargetGym/plane-v2` on 2026-12-30 at commit `fd56531bd1` (development stamp plane-dev9).

0.8.0 shipped plane-dev7 before these changes, so they are plane-dev8. It changed on 2026-12-06: the A320-233 plant and fuel law of PRs 239 and 251, the end energy charged both ways (owner, 2026-12-06, protocol item 1), and the actuators starting at trim. The last two moved no step, reward or observation of the design model. On 2026-12-15 its attitude loop's pitch integral gain was re-tuned to 0.0318 by the inner loop's recipe on that airframe (owner, 'Ship 0.0318 now'), and the task was recorded and frozen again on it.

## The job

An airline's autopilot holds an A320 in cruise: at the level ATC assigned, within RVSM's 65 ft, and at the assigned speed, within AIM's 10 kt, through turbulence and mountain waves, for the least fuel and time by the airline's cost index.

**The decision.** Every second the agent sets the thrust lever and a pitch demand, flown by the autopilot's protected inner loop. It reads the flight through its air data and inertial instruments (height, vertical speed, true airspeed, pitch, flight-path angle, load factor), the engine and the stick, and the assigned level and speed; never the aircraft's mass, the gust, the turbulence zone or a mountain wave's draft.

## The score

The cost is in seconds of the reference cruise's fuel and time, averaged over each episode after its first 1 steps, charged once for what the store lost and credited for what it gained (`stored_value`). The score is the saving over the reference, 1 - J / J_reference, where J weights each scenario's mean cost by its share of operating time, on the scoring seeds 200 to 209 (`tg.score`).

| Scenario | Weight | What it is |
|---|---|---|
| `normal` | 0.380 | one light zone, 0.2 g peak to peak, anywhere in 30 min |
| `calm` | 0.350 | still air the whole window |
| `heavy_high` | 0.075 | 78 t at FL320 to 330, the highest it keeps 300 ft/min of climb |
| `light_low` | 0.075 | 60 t at FL290 to 310, the lightest wing loading, most gust response |
| `worst_zone` | 0.050 | one zone at the recorded worst, 0.5 g peak to peak |
| `long_zone` | 0.050 | a 30 min zone covering the whole window |
| `wave_downdraft` | 0.010 | a mountain wave's downdraft, 3.0 to 4.5 m/s over 25 km of track |
| `wave_headwind_loss` | 0.010 | a mountain wave takes 10 to 20 m/s of head wind over 25 km of track |
| `severe_zone` | 0.000 | one zone of severe turbulence, 5.1 m/s |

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

The MPC plans two set points of the expert's own loops, the level and the speed it holds, each within half its band (32.5 ft and 5 kt either side; owner, 2026-12-06), on the closed loop from the shared estimator's belief, re-planning every 16 s over 96 s and pricing the energy a plan ends with at the score's store. So its saving is a lower bound on what control of the thrust lever and the pitch demand could reach. Its noise floor, 2.9 %, comes from the severe zone alone (weight 0.0001; every other scenario stays under 2.5e-5), so the probability of improvement counts the MPC's per-seed gains as ties: read the room from the headline's interval (owner, 2026-12-07).

The room, the best line's saving over the reference, is an upper bound on what a deployed controller would gain: the MPC plans on the task's own model, estimating only the state, and no plant's controller has its model exact.

## Prices

| Price | Value | Unit | Trades | Source |
|---|---|---|---|---|
| `cost_index` | 30 | kg/min | a minute of flight time against its weight in fuel, the airline's own ratio of time-related costs to fuel (the economy term, in seconds of the reference cruise) | ours, not sourced |
| `fuel_static` | 1.04e-05 | kg/(N s) | the flight energy the window ends with against what it began with (speed and height), charged or credited once at the fuel the engines burn for a joule of thrust work, so an end that sheds energy is not free fuel (owner, 2026-12-06) | the A320's fuel per newton-second, 3.38e-8 V + 1.04e-5 sqrt(T/T0) kg/(N s): Mattingly's law in Roux and Scholz's SI form (Hammami 2021, HAW Hamburg, eq. 2.1 and 2.2), over the true airspeed |
| `e_floor` | 19.812 | m | a level more than 65 ft off the assigned one, each second's squared excess in band widths against a second of the reference cruise; the width is RVSM's altitude keeping (A.4.1.4), the price the project's own | ours, not sourced |
| `speed_band` | 5.14444 | m/s | a speed more than 10 kt off the assigned one, each second's squared excess in band widths against a second of the reference cruise; the width is AIM 4-4-12's, the price the project's own | ours, not sourced |
| `failure_cost` | 377468 | squared band widths | a crash, the ground being the one trip, charged as 40 000 ft off the level for each of the restart's steps; never paid by the expert or the MPC (no trip in 36 864 census episodes of the expert); the learned lines trip, and it dominates their J | ours, not sourced |
| `restart_steps` | 3600 | 1 s steps | the hour a crash costs before the next sortie flies | ours, not sourced |

1 of 6 prices have a published source.
The rest stay unsourced (owner, 2026-12-07: accepted, noted: the cost index (30 kg/min), the two band prices, the crash cost and its restart time; on the hidden plants, the airspeed drift and the pitch demand's dead band; owner, 2026-12-08: accepted, noted as weak: the static port's lag on the hidden plants, 0 to 2 s from a lag can, since no airliner figure is public).

## What it does not model

- A source for the cost index. Airbus's 'Getting to Grips with the Cost Index' (Issue II, 1998) has an A320 table, reachable only as unofficial copies; operators fly CI 6 to 40 kg/min (one flies 6 or 12, and one forum user puts the A320 QRH's long-range-cruise CI at 40). The project's 30 sits inside that range, and the room rests on it: it is fuel against time. The owner froze the task with it unsourced (2026-12-07).
- The drag rise high in the envelope, plane's documented deviation: the plant's polar has no lift-dependent drag rise, so above 33 000 ft it meets neither Airbus's ECON curve nor its zero-climb curve (Safety First #21, p. 6), and its drag and thrust margin there differ from the A320-233's (plane/PHYSICS.md, D5; owner, 2026-12-07).
- The minimum speed. The plant does not hold VLS, 1.23 to 1.28 times the 1 g stall (Airbus Safety First #24); the speed band keeps every line far above it.
- The arrival time. A window prices time by the cost index alone; ATC's sequencing and the flight's schedule are outside it.
- The centre of gravity and the fuel's place. A window flies its scenario's mass, which the burn lightens; the centre of gravity stays at 29 % MAC.

## Hidden plants and certified values

- **Hidden plants.** [The plane catalogue](../transfer/plane.md) lists how its plants differ from the design model and the reference's record on them; `transfer.evaluate("plane", policy)` runs a policy on them ([Transfer track](../transfer-track.md)).
- **Certified values.** `certified.value("plane", policy)` gives a policy's expected cost per step, the J above, with its standard error ([Certified values](../certified-evaluation.md)).

## Use it

```python
import gymnasium
import target_gym

env = gymnasium.make("TargetGym/plane-v2")
```
