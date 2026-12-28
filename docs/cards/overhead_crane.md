# Overhead crane: the task card

Frozen as `TargetGym/overhead_crane-v1` on 2026-12-15 at commit `1054859beb` (development stamp overhead_crane-dev2).

## The job

A bridge-crane operator, or the crane's anti-sway automation, moves a load across the bay to its set-down spot and holds it there steady, its swing within 4 cm, so the slinger can land it (Sorensen et al., IFAC 2005 and 2008).

**The decision.** Every 50 ms the agent sets the trolley drive's speed reference, within the drive's 0.75 m/s and its 0.63 m/s^2 ramp. It reads the trolley's position from the laser, the drive's speed, the rope's length, the rope's angle from the sway camera and the set-down spot; never the swing's rate or the drive's acceleration.

## The score

The cost is in USD, averaged over each whole episode. The score is the saving over the reference, 1 - J / J_reference, where J weights each scenario's mean cost by its share of operating time, on the scoring seeds 200 to 209 (`tg.score`).

| Scenario | Weight | What it is |
|---|---|---|
| `long_move` | 0.450 | a short rope carried across the bay |
| `short_move` | 0.450 | a long rope moved a few metres |
| `off_centre` | 0.100 | a load picked off-centre, already swinging |

## Baselines

The reference is the task's shipped expert, `tg.make_expert`, frozen as data.

Recorded on the scoring seeds, 200 to 209 of each scenario, at commit `de2e1172b2` (overhead_crane-dev2). The interval is 95 %, over seeds, and over runs too for the learned agents. A scenario's column is the line's saving on that scenario alone. MPC on the observation ran on seeds 200 to 203 of each scenario alone, against the expert on the same windows. There the expert's J is 0.0001432. The Trips column counts the episodes in which a line tripped at least once, of 30 for a line on every seed (3 scenarios of 10 seeds), of 12 for MPC on the observation (its 4 seeds) and of 900 for PPO and SAC (30 runs on every seed).

| Baseline | J (USD a step) | Saving | Interval | `long_move` | `short_move` | `off_centre` | Trips |
|---|---|---|---|---|---|---|---|
| Doing nothing (actuators held) | 0.0004546 | -220.9 % | [-253.0 %, -194.2 %] | -173.9 % | -298.5 % | -190.6 % | 0 |
| Expert (the frozen reference) | 0.0001417 | +0.0 % | [+0.0 %, +0.0 %] | +0.0 % | +0.0 % | +0.0 % | 0 |
| MPC on the observation | 0.0001184 (seeds 200 to 203) | +17.3 % | [+13.5 %, +23.4 %] | +22.1 % | +11.3 % | +14.0 % | 0 |
| PPO, 30 runs | 0.02848 | -20,001.7 % | [-25,240.3 %, -14,625.2 %] | -3,882.1 % | -44,546.1 % | -16,422.8 % | 701 |
| SAC, 30 runs | 0.002992 | -2,011.9 % | [-2,633.2 %, -1,517.4 %] | -1,756.9 % | -2,362.4 % | -2,079.4 % | 384 |

PPO trained 30 runs of 204,800 steps in 101 s on 16 CPUs allotted by labd, of the 16 it could run on (cpu, JAX 0.11.2, ajax 0.5.0).

SAC trained 30 runs of 204,800 steps in 9668.6 s on 16 CPUs allotted by labd, of the 16 it could run on (cpu, JAX 0.11.2, ajax 0.5.0).

The PPO and SAC lines are a preliminary slice, not a protocol result: they trained on the measured reward but on `tg.make`'s single default configuration rather than the score's scenario mix, over whole episodes with no edge charge, at gamma 0.99 on agent seeds 0 to 29. PPO normalised observations and rewards; SAC normalised neither.

Every line was recorded on Python 3.14.10 and JAX 0.11.2.

The MPC plans every step on the true model on the shared solver, from the shared estimator's belief built on the laser, the drive's speed and the camera; the landed indicator, which has no gradient, is planned through a surrogate (the trolley's distance, the swing's squared amplitude and the trolley's speed past part of their bands) that the scoring replay leaves out.

The room, the best line's saving over the reference, is an upper bound on what a deployed controller would gain: the MPC plans on the task's own model, estimating only the state, and no plant's controller has its model exact.

## Prices

| Price | Value | Unit | Trades | Source |
|---|---|---|---|---|
| `crane_hour` | 32.7308 | USD/h | an hour of the crane and its operator, paid every step the load is not landed, against the swing a faster move leaves | BLS Occupational Outlook Handbook, crane and tower operators: median pay $68,080 a year in May 2025, over 2 080 hours |
| `band` | 0.04 | m | how close the load's whole swing must sit to the spot to count as landed: a tighter band costs more time | Sorensen, Singhose and Dickerson, IFAC 2005: remote positioning at Hanford needed better than 4 cm |
| `speed_band` | 0.02 | m/s | the trolley's speed under which a load in the band counts as landed, so passing over the spot is not a landing | ours, not sourced |
| `trip_distance` | 0.5 | m | the hook's swing from the trolley that trips the move, against a faster move | ours, not sourced |
| `failure_cost` | 0.000454594 | USD | a tripped step, one step of crane time | BLS, as crane_hour, over a 50 ms step |
| `restart_steps` | 7200 | steps | how long a trip's recovery lasts: the window plus 5 min | ours, not sourced |

3 of 6 prices have a published source.
The rest stay unsourced (owner, 2026-12-08, 'Accept all, noted': the 50 ms decision; the landed rule, the swing's envelope inside the 4 cm band with the trolley under 2 cm/s; the 0.5 m trip and the 5 min recovery; the off-centre pick's 0.05 to 0.2 m swing and its 0.1 weight; the rail, the start point and the scenarios' moves and ropes; the camera's angle noise and latency, the drive's speed noise and the hoist encoder's step; the expert's 90 % speed margin, its position gain and its 0.25 swing damping ratio; and the drive's figures, which come from S08's 30-ton crane, larger than the 250 to 5,000 kg Konecranes C-series class the spec named).

## What it does not model

- The bay's other costs: the slinger waiting and the production the crane serves. Crane time is priced at the operator alone, a lower bound.
- The drive's energy: a few kilojoules a move at the US industrial average of 9.14 cents/kWh (EIA Electric Power Monthly, Table 5.3, January to September 2026), under 0.1 % of the time cost.
- A price on the drive's wear and reversals. Moves are free.
- The payload hanging on its rigging below the hook, a double pendulum (US 8,235,229 B2): the hidden-plant catalogue carries it as a test-only deviation.
- Hoisting and rope stretch: the rope is fixed during travel, and no scenario hoists. The bridge's own travel and the trolley's skew are left out too.

## Hidden plants and certified values

- **Hidden plants.** [The overhead_crane catalogue](../transfer/overhead_crane.md) lists how its plants differ from the design model and the reference's record on them; `transfer.evaluate("overhead_crane", policy)` runs a policy on them ([Transfer track](../transfer-track.md)).
- **Certified values.** `certified.value("overhead_crane", policy)` gives a policy's expected cost per step, the J above, with its standard error ([Certified values](../certified-evaluation.md)).

## Use it

```python
import gymnasium
import target_gym

env = gymnasium.make("TargetGym/overhead_crane-v1")
```
