# Building HVAC: the task card

Frozen as `TargetGym/hvac-v1` on 2026-11-28 at commit `a060e1ff91` (development stamp hvac-dev6).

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

Recorded on the scoring seeds, 200 to 209 of each scenario, at commit `847ed54820` (hvac-dev6). The interval is 95 %, over seeds, and over runs too for the learned agents. A scenario's column is the line's saving on that scenario alone. The Trips column counts the episodes in which a line tripped at least once, of 30 for a line on every seed (3 scenarios of 10 seeds) and of 900 for PPO and SAC (30 runs on every seed).

| Baseline | J (EUR a step) | Saving | Interval | `normal` | `shoulder_season` | `cold_snap` | Trips |
|---|---|---|---|---|---|---|---|
| Doing nothing (actuators held) | 0.009073 | -34.2 % | [-69.4 %, +2.3 %] | -37.3 % | -38.3 % | -23.7 % | 0 |
| Expert (the frozen reference) | 0.006759 | +0.0 % | [+0.0 %, +0.0 %] | +0.0 % | +0.0 % | +0.0 % | 0 |
| MPC on the observation | 0.005374 | +20.5 % | [+16.5 %, +24.4 %] | +18.8 % | +47.8 % | +9.7 % | 0 |
| PPO, 30 runs | 2.299 | -33,913.7 % | [-50,824.2 %, -19,299.1 %] | -4,856.8 % | -204,280.9 % | -17,007.1 % | 0 |
| SAC, 30 runs | 0.08043 | -1,089.9 % | [-2,244.7 %, -396.9 %] | -18.7 % | -6,615.6 % | -889.6 % | 0 |

PPO trained 30 runs of 204,800 steps in 188 s on 32 cores (cpu, JAX 0.11.2, ajax 0.5.0).

SAC trained 30 runs of 204,800 steps in 10303.7 s on 32 cores (cpu, JAX 0.11.2, ajax 0.5.0).

The PPO and SAC lines are a preliminary slice, not a protocol result: they trained on the measured reward but on `tg.make`'s single default configuration rather than the score's scenario mix, over whole episodes with no edge charge, at gamma 0.99 on agent seeds 0 to 29. PPO normalised observations and rewards; SAC normalised neither.

The record does not name the Python and the JAX its lines ran on.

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

env = gymnasium.make("TargetGym/hvac-v1")
```
