# Building HVAC: the task card

Frozen as `TargetGym/hvac-v2` on 2026-12-28 at commit `ba67e49f14` (development stamp hvac-dev7).

## The job

A building energy manager sets the supply water temperature of a heat pump heating an office through a concrete slab, so the room stays in its 21 to 26 C band in occupied hours at the least electricity cost on a three-period tariff.

**The decision.** Every 15 min the agent sets the supply water temperature, 15 to 49 C. It reads the room, slab, water and outdoor temperatures, the outdoor's last-24 h mean and next-24 h forecast, the clock and the tariff, never the building's mass temperature.

## The score

The cost is in EUR, averaged over steps 288 to 960 of each episode, charged once for what the store lost (`stored_value`). The score is the saving over the reference, 1 - J / J_reference, where J weights each scenario's mean cost by its share of operating time, on the scoring seeds 200 to 209 (`tg.score`).

| Scenario | Weight | What it is |
|---|---|---|
| `normal` | 0.500 | a heating fortnight, 5 C mean |
| `shoulder_season` | 0.423 | a mild fortnight, 12 C mean, around the heating limit |
| `cold_snap` | 0.077 | a cold fortnight, -5 C mean, near the -10 C design point |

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

The room, the best line's saving over the reference, is an upper bound on what a deployed controller would gain: the MPC plans on the task's own model, estimating only the state, and no plant's controller has its model exact.

## Prices

| Price | Value | Unit | Trades | Source |
|---|---|---|---|---|
| `price_valle` | 0.139 | EUR/kWh | a kWh of electricity, 00:00 to 08:00 | a Spanish 2.0TD offer (hvac/REALITY.md [19]) |
| `price_llano` | 0.184 | EUR/kWh | a kWh of electricity, 08:00 to 10:00, 14:00 to 18:00 and 22:00 to 24:00 | a Spanish 2.0TD offer (hvac/REALITY.md [19]) |
| `price_punta` | 0.263 | EUR/kWh | a kWh of electricity, 10:00 to 14:00 and 18:00 to 22:00; also, over the heat pump's lowest COP, the price of heat the building's store is short at the scored days' end | a Spanish 2.0TD offer (hvac/REALITY.md [19]) |
| `work_price` | 477 | EUR/h | an occupied hour of the occupants' work, of which the room loses P(edge) - P(T) outside 21 to 26 C, P the published curve of office performance against temperature | curve: Seppanen, Fisk and Lei 2006, LBNL-60946, p. 8, Fig. 2; occupancy 10 m2 a person: Olesen, REHVA Journal 01/2015, Table 5 (prEN 16798-1); labour cost: Eurostat 2024 release |

4 of 4 prices have a published source.

## What it does not model

- A published price for a warm floor. The floor surface's 29 C limit (EN 1264) is a bound: each occupied kelvin-hour above it costs comfort_price, EUR 9.54, ours, set only so that crossing it never pays (owner, 2026-11-28). No controller measured on 2026-11-28 came near it: the expert's floor stayed at or below 24.2 C in occupied hours.
- real weather (a public TMY) with a forecast error of its own: the observation's day-ahead forecast is the weather model's exact conditional mean
- cooling
- a second zone
- a cross-check against BOPTEST's bestest_hydronic_heat_pump

## Hidden plants and certified values

- **Hidden plants.** [The hvac catalogue](../transfer/hvac.md) lists how its plants differ from the design model and the reference's record on them; `transfer.evaluate("hvac", policy)` runs a policy on them ([Transfer track](../transfer-track.md)).
- **Certified values.** `certified.value("hvac", policy)` gives a policy's expected cost per step, the J above, with its standard error ([Certified values](../certified-evaluation.md)).

## Use it

```python
import gymnasium
import target_gym

env = gymnasium.make("TargetGym/hvac-v2")
```
