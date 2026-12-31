# Unstable CSTR: the task card

Frozen as `TargetGym/unstable_cstr-v2` on 2026-12-28 at commit `10ffd9cacb` (development stamp unstable_cstr-dev9).

## The job

An LDPE operator holds an adiabatic high-pressure autoclave at its open-loop unstable operating point by the initiator fed into it, so the zone stays within 1 K of its grade's setpoint and the polymer it makes is on grade.

**The decision.** Every second the agent sets the initiator's concentration in the feed, 0 to 1e-3 kmol/m3. It reads the zone's temperature through its thermocouple (0.5 K scatter, a 2 s lag), the initiator pump's rate and the setpoint; never the initiator or the ethylene in the reactor, the feed's temperature or flow, or the initiator's efficiency.

## The score

The cost is in kg of polymer a step (1 s), averaged over each whole episode. The score is the saving over the reference, 1 - J / J_reference, where J weights each scenario's mean cost by its share of operating time, on the scoring seeds 200 to 209 (`tg.score`).

| Scenario | Weight | What it is |
|---|---|---|
| `normal` | 0.795 | the zone held at its grade's setpoint, 513 K in a window |
| `feed_temperature` | 0.100 | the cold feed, the reactor's only cooling, warms 5 K (size ours) |
| `initiator_efficiency` | 0.050 | the initiator yields 20 % fewer radicals (size ours) |
| `throughput_step` | 0.050 | the ethylene feed rises 10 % (size ours) |
| `grade_change` | 0.005 | a grade change moves the zone's setpoint up 24 K; in a stream, to the other grade, held until the next change |

## Baselines

The reference is the reference ladder's `feedforward` rung, frozen as data: the ladder keeps the cheapest rung on its seeds, so its cost picked it. It differs from the shipped expert, `tg.make_expert`; on this card, "expert" names the reference.

Recorded on the scoring seeds, 200 to 209 of each scenario, at commit `33215a9cd3` (unstable_cstr-dev9). The interval is 95 %, over seeds, and over runs too for the learned agents. A scenario's column is the line's saving on that scenario alone. MPC on the observation ran on seeds 200 to 203 of each scenario alone, against the expert on the same windows. There the expert's J is 0.007789. The Trips column counts the episodes in which a line tripped at least once, of 50 for a line on every seed (5 scenarios of 10 seeds), of 20 for MPC on the observation (its 4 seeds) and of 1500 for PPO and SAC (30 runs on every seed).

| Baseline | J (kg of polymer a step (1 s) a step) | Saving | Interval | `normal` | `feed_temperature` | `initiator_efficiency` | `throughput_step` | `grade_change` | Trips |
|---|---|---|---|---|---|---|---|---|---|
| Doing nothing (actuators held) | 77.68 | -1,003,383.9 % | [-1,446,164.6 %, -564,314.3 %] | n.m. | -769,113.1 % | -29,549.0 % | -38,774.5 % | -248,325.3 % | 28 |
| Expert (the frozen reference) | 0.007741 | +0.0 % | [+0.0 %, +0.0 %] | n.m. | +0.0 % | +0.0 % | +0.0 % | +0.0 % | 0 |
| MPC on the observation | 0.001322 (seeds 200 to 203) | +83.0 % | [+76.6 %, +89.1 %] | n.m. | +82.1 % | +84.6 % | +80.9 % | +92.3 % | 0 |
| PPO, 30 runs | 0.957 | -12,262.2 % | [-12,511.8 %, -12,040.3 %] | n.m. | -3,028.2 % | -1,830.5 % | -2,368.3 % | -1,598.6 % | 0 |
| SAC, 30 runs | 2.794 | -35,998.5 % | [-76,419.0 %, -11,484.8 %] | n.m. | -2,971.4 % | -1,806.9 % | -2,400.4 % | -610,774.3 % | 20 |

PPO trained 30 runs of 204,800 steps in 188.7 s on 8 CPUs allotted by labd, of the 8 it could run on (cpu, JAX 0.11.2, ajax 0.9.0). On the seed pairs where neither PPO nor the reference tripped, PPO saves -12,262.2 % (descriptive: those pairs are chosen by the outcome). PPO moved the actuators 85.6 times as far as the reference and changed direction 0.983 times as often.

SAC trained 30 runs of 204,800 steps in 13819.8 s on 8 CPUs allotted by labd, of the 8 it could run on (cpu, JAX 0.11.2, ajax 0.9.0). On the seed pairs where neither SAC nor the reference tripped, SAC saves -11,893.2 % (descriptive: those pairs are chosen by the outcome). SAC moved the actuators 27.7 times as far as the reference and changed direction 1.08 times as often.

PPO trained with reward: measured; scenarios: the score's weights, one draw per episode; window: scored, with its edge charge. PPO's gamma is 0.99, a fallback, since section 6 gives the task no time constant, and PPO ran agent seeds 10 to 39. SAC trained with reward: measured; scenarios: the score's weights, one draw per episode; window: scored, with its edge charge. SAC's gamma is 0.99, a fallback, since section 6 gives the task no time constant, and SAC ran agent seeds 10 to 39. PPO normalised observations and rewards; SAC normalised observations and rewards.

The lines were recorded on Python 3.13.18 and JAX 0.6.2 (PPO, 30 runs: Python 3.14.10 and JAX 0.11.2; SAC, 30 runs: Python 3.14.10 and JAX 0.11.2).

The room, the best line's saving over the reference, is an upper bound on what a deployed controller would gain: the MPC plans on the task's own model, estimating only the state, and no plant's controller has its model exact.

## Prices

| Price | Value | Unit | Trades | Source |
|---|---|---|---|---|
| `T_band` | 1 | K | a second with the zone more than this far from its setpoint, which loses the second's design production (0.959 kg, the feed times the adiabatic conversion at 513 K), made off grade or not made: on-grade polymer against the initiator's effort to hold it | ours, not sourced |
| `restart_steps` | 86400 | 1 s steps | a high-temperature trip, which vents the reactor: a day of design production lost, each 1 s step at a step of design production (failure_cost) | a day: "it takes one day to change the mixer" after a decomposition on a 205 t/d autoclave LDPE line (Hydrocarbon Engineering, 6 Sep 2021) |

1 of 2 prices have a published source.
The rest stay unsourced and are listed here, as the owner's reading of 2026-12-25 accepts for a frozen task (task protocol, items 2 and 3).

## What it does not model

- The polymer's value. No open price for off-grade LDPE against prime was found (ICIS, Argus and Platts are paywalled), so the score counts kilograms, not money (owner, 2026-12-06). A grade-change study's own model prices put off-grade 29 to 40 % below prime (Larsson, Akesson and Andersson, IEEE CDC-ECC 2011, Tables II and III), for a gas-phase reactor and with no source given.
- A published on-grade tolerance on the zone's temperature. The 1 K band is the project's own. A patent brackets it: a zone held to +-0.75 to 1 C kept the melt index to +-0.1 g/10 min, and +-2.5 to 3 C let it move +-0.3 (US 5,965,674, Table 1, Example 3).
- Credit for conversion inside the band. Production rises 0.6 % a kelvin, which the grade, not the score, bounds: inside the band nothing is charged or credited.
- The initiator's cost, the ethylene vented on a trip, and the reactor's other zones: one perfectly mixed zone stands for the autoclave.

## Hidden plants and certified values

- **Hidden plants.** [The unstable_cstr catalogue](../transfer/unstable_cstr.md) lists how its plants differ from the design model and the reference's record on them; `transfer.evaluate("unstable_cstr", policy)` runs a policy on them ([Transfer track](../transfer-track.md)).
- **Certified values.** `certified.value("unstable_cstr", policy)` gives a policy's expected cost per step, the J above, with its standard error ([Certified values](../certified-evaluation.md)).

## Use it

```python
import gymnasium
import target_gym

env = gymnasium.make("TargetGym/unstable_cstr-v2")
```
