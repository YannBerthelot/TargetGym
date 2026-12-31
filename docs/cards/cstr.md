# CSTR: the task card

Frozen as `TargetGym/cstr-v2` on 2026-12-28 at commit `76cc70419f` (development stamp cstr-dev10).

## The job

A production operator runs a jacketed exothermic reactor for what it makes: the reactor's temperature held within 1 K of its setpoint by the cooling water, and the feed carried as far as the cooling allows, cut when the cooling saturates.

**The decision.** Every 15 s the agent sets the fresh cooling water, 40 to 136 g/s, and the feed, 40 to 110 g/s. It reads the reactor's temperature through its thermowell, the jacket outlet's 2 min late, both flows and the setpoint; never the reactant's concentration, the catalyst's activity, the feed's strength or its temperature.

## The score

The cost is in shares of a step's nameplate production, averaged over each whole episode. The score is the saving over the reference, 1 - J / J_reference, where J weights each scenario's mean cost by its share of operating time, on the scoring seeds 200 to 209 (`tg.score`).

| Scenario | Weight | What it is |
|---|---|---|
| `normal` | 0.700 | the setpoint held; the feed at 23 to 25 C by the day |
| `setpoint_move` | 0.100 | the reactor's setpoint moved up 2 K over an hour |
| `catalyst_loss` | 0.100 | S1's 40 % loss of activity as a decay over 90 min (rate ours: the slowest that ends inside the episode) |
| `feed_buildup` | 0.050 | the feed's reactant rises 10 % (size ours) |
| `cooling_loss` | 0.050 | the cooling water fails for 5 min (length ours) |

## Baselines

The reference is the reference ladder's `pi` rung, frozen as data: the ladder keeps the cheapest rung on its seeds, so its cost picked it. It differs from the shipped expert, `tg.make_expert`; on this card, "expert" names the reference.

Recorded on the scoring seeds, 200 to 209 of each scenario, at commit `33215a9cd3` (cstr-dev10). The interval is 95 %, over seeds, and over runs too for the learned agents. A scenario's column is the line's saving on that scenario alone. MPC on the observation ran on seeds 200 to 203 of each scenario alone, against the expert on the same windows. There the expert's J is 0.3397. The Trips column counts the episodes in which a line tripped at least once, of 50 for a line on every seed (5 scenarios of 10 seeds), of 20 for MPC on the observation (its 4 seeds) and of 1500 for PPO and SAC (30 runs on every seed).

| Baseline | J (shares of a step's nameplate production a step) | Saving | Interval | `normal` | `setpoint_move` | `catalyst_loss` | `feed_buildup` | `cooling_loss` | Trips |
|---|---|---|---|---|---|---|---|---|---|
| Doing nothing (actuators held) | 0.5083 | -51.7 % | [-76.4 %, -29.5 %] | -77.4 % | -65.2 % | -6.8 % | +0.1 % | -6.2 % | 0 |
| Expert (the frozen reference) | 0.3352 | +0.0 % | [+0.0 %, +0.0 %] | +0.0 % | +0.0 % | +0.0 % | +0.0 % | +0.0 % | 0 |
| MPC on the observation | 0.2952 (seeds 200 to 203) | +13.1 % | [+4.9 %, +19.6 %] | +0.6 % | +7.5 % | +47.1 % | +26.9 % | +26.7 % | 0 |
| PPO, 30 runs | 64.72 | -19,210.2 % | [-49,027.2 %, -117.1 %] | -23,241.6 % | -24,011.7 % | -11,200.6 % | -9,970.3 % | -12,966.7 % | 128 |
| SAC, 30 runs | 32.68 | -9,651.4 % | [-30,424.0 %, -94.9 %] | -11,687.7 % | -12,058.1 % | -5,597.3 % | -5,009.1 % | -6,504.3 % | 89 |

PPO trained 30 runs of 204,800 steps in 178.6 s on 8 CPUs allotted by labd, of the 8 it could run on (cpu, JAX 0.11.2, ajax 0.9.0). On the seed pairs where neither PPO nor the reference tripped, PPO saves -124.9 % (descriptive: those pairs are chosen by the outcome). PPO's actuator ratios are not finite: a diverged run's NaN actions reach both ratios, and the record predates leaving diverged runs out.

SAC trained 30 runs of 204,800 steps in 14449.9 s on 8 CPUs allotted by labd, of the 8 it could run on (cpu, JAX 0.11.2, ajax 0.9.0). On the seed pairs where neither SAC nor the reference tripped, SAC saves -106.2 % (descriptive: those pairs are chosen by the outcome). SAC's actuator ratios are not finite: a diverged run's NaN actions reach both ratios, and the record predates leaving diverged runs out.

PPO trained with reward: measured; scenarios: the score's weights, one draw per episode; window: scored, with its edge charge. PPO's gamma is 0.99, a fallback, since section 6 gives the task no time constant, and PPO ran agent seeds 10 to 39. SAC trained with reward: measured; scenarios: the score's weights, one draw per episode; window: scored, with its edge charge. SAC's gamma is 0.99, a fallback, since section 6 gives the task no time constant, and SAC ran agent seeds 10 to 39. PPO normalised observations and rewards; SAC normalised observations and rewards.

The lines were recorded on Python 3.13.18 and JAX 0.6.2 (PPO, 30 runs: Python 3.14.10 and JAX 0.11.2; SAC, 30 runs: Python 3.14.10 and JAX 0.11.2).

The room, the best line's saving over the reference, is an upper bound on what a deployed controller would gain: the MPC plans on the task's own model, estimating only the state, and no plant's controller has its model exact.

## Prices

| Price | Value | Unit | Trades | Source |
|---|---|---|---|---|
| `T_band` | 1 | K | product made more than this far from the setpoint, which counts for nothing: on-spec product against the conversion a hotter reactor gives | ours, not sourced |
| `restart_steps` | 960 | 15 s steps | an interlock trip's restart, each 15 s step at a step of nameplate production (failure_cost): 4 h | inside the published 3 to 4.5 h: a trip without depressurisation back to normal operation in 3 h (Ansari, Moonis and Sheikh, IChemE Hazards 31, Symposium Series 168, 2021, Table 4); a continuous nitrobenzene plant's startup in 4.5 h (US 11,136,285 B2, Example 1) |

1 of 2 prices have a published source.
The rest stay unsourced (owner, 2026-11-29: frozen with the band noted).

## What it does not model

- A published tolerance on the reactor's temperature. The 1 K band is the project's own: five searches found none. Published figures bracket it: a suspension PVC process held within 0.3 C, where variations of up to 2 C were unacceptable (US 7,173,095 B2), and a resin plant's objective of 5 C from the setpoint (Emerson, 2014). The owner froze the task with the band unsourced (2026-11-29).
- A charge at the window's end. A policy that counts its steps gains about 0.9 % of J by pushing the feed to its top for the last 15 min, since the reactor overheats only after the window; the same push mid-window costs up to 27 %. The observation has no clock. The score is left as it is (owner, 2026-11-28).
- An expert that holds the upsets. The frozen reference, a PI on the water with the feed held, holds none of the three (owner, 2026-11-24): on the feed build-up doing nothing is 0.13 % cheaper than it on the scoring seeds. Item 6's check is on the weighted score, where doing nothing costs 52 % more.
- A filter built for rare jumps. The MPC's shared estimator walks each upset at its mean rate. Under the MPC on the catalyst loss, with the feed at its top, it reads the 40 % activity loss as a 14 % leaner feed and ends its reactant estimate 18 of its stated spreads off; the band holds on every scoring seed, since production is nearly the same either way.
- Fouling, which acts over weeks and has no measured rate; the feed's turndown below 40 g/s; a price for the product, which a generic A to B reaction has none of.
- A sourced lab interval. Since cstr-dev10 the lab samples the reactor's conversion and the feed's strength once a shift (8 h) and the plant holds each sample until the next, with 0.015 mol/L of lab noise held as long; both figures are the project's own and unsourced (owner, 2026-12-26). A learner's measured reward reads production from that sample, the score from the plant.

## Hidden plants and certified values

- **Hidden plants.** [The cstr catalogue](../transfer/cstr.md) lists how its plants differ from the design model and the reference's record on them; `transfer.evaluate("cstr", policy)` runs a policy on them ([Transfer track](../transfer-track.md)).
- **Certified values.** `certified.value("cstr", policy)` gives a policy's expected cost per step, the J above, with its standard error ([Certified values](../certified-evaluation.md)).

## Use it

```python
import gymnasium
import target_gym

env = gymnasium.make("TargetGym/cstr-v2")
```
