# Cement Kiln: the task card

Frozen as `TargetGym/cement_kiln-v2` on 2026-12-31 at commit `1a7d3ad8cd` (development stamp cement_kiln-dev7).

cement_kiln-dev6 changed in place before any release: the do-nothing line's initial_action (2026-12-06) and the window's edge charge both ways (owner, 2026-12-07). The plant's dynamics did not change.

## The job

A cement plant's kiln operator burns as little coal as the rotary kiln needs while the clinker leaving it stays under the day's free-lime limit, which the plant's lab sets between 1.0 and 2.0 % (US 6,790,034; US 5,650,005).

**The decision.** Every 30 s the agent sets the burner's coal rate and the kiln speed. It reads the burning-zone and back-end pyrometers, the exhaust thermocouple, the feed weigher, the discharge free lime (current every step, its lab noise held for an hour) and the day's limit; never the temperatures, the calcination or the free lime along the kiln, nor the feed's next swing.

## The score

The cost is in EUR, averaged over each episode after its first 120 steps, charged once for what the store lost and credited for what it gained (`stored_value`). The score is the saving over the reference, 1 - J / J_reference, where J weights each scenario's mean cost by its share of operating time, on the scoring seeds 200 to 209 (`tg.score`).

| Scenario | Weight | What it is |
|---|---|---|
| `normal` | 1.000 | the kiln held under the day's free-lime limit as the raw meal swings |

## Baselines

The reference is the task's shipped expert, `tg.make_expert`, frozen as data.

Recorded on the scoring seeds, 200 to 209 of each scenario, at commit `1d876d5a07` (cement_kiln-dev7). The interval is 95 %, over seeds, and over runs too for the learned agents. A scenario's column is the line's saving on that scenario alone. The Trips column counts the episodes in which a line tripped at least once, of 10 for a line on every seed (1 scenarios of 10 seeds) and of 300 for PPO and SAC (30 runs on every seed).

| Baseline | J (EUR a step) | Saving | Interval | `normal` | Trips |
|---|---|---|---|---|---|
| Doing nothing (actuators held) | 47.38 | -194.4 % | [-248.1 %, -140.0 %] | -194.4 % | 0 |
| Expert (the frozen reference) | 16.09 | +0.0 % | [+0.0 %, +0.0 %] | +0.0 % | 0 |
| MPC on the observation | 14.11 | +12.3 % | [+6.4 %, +17.6 %] | +12.3 % | 0 |
| PPO, 30 runs | 14.46 | +10.1 % | [+5.3 %, +15.9 %] | +10.1 % | 0 |
| SAC, 30 runs | 14.92 | +7.3 % | [+1.8 %, +13.2 %] | +7.3 % | 0 |

PPO trained 30 runs of 204,800 steps in 221.8 s on 8 CPUs allotted by labd, of the 8 it could run on (cpu, JAX 0.11.2, ajax 0.9.0). On the seed pairs where neither PPO nor the reference tripped, PPO saves +10.1 % (descriptive: those pairs are chosen by the outcome). PPO moved the actuators 2.5 times as far as the reference and changed direction 0.672 times as often.

SAC trained 30 runs of 204,800 steps in 13755.6 s on 8 CPUs allotted by labd, of the 8 it could run on (cpu, JAX 0.11.2, ajax 0.9.0). On the seed pairs where neither SAC nor the reference tripped, SAC saves +7.3 % (descriptive: those pairs are chosen by the outcome). SAC moved the actuators 4.35 times as far as the reference and changed direction 1.4 times as often.

PPO trained with reward: measured; scenarios: the score's weights, one draw per episode; window: scored, with its edge charge. PPO's gamma is 0.983333, by section 6's rule of the RL protocol, and PPO ran agent seeds 10 to 39. SAC trained with reward: measured; scenarios: the score's weights, one draw per episode; window: scored, with its edge charge. SAC's gamma is 0.983333, by section 6's rule of the RL protocol, and SAC ran agent seeds 10 to 39. PPO normalised observations and rewards; SAC normalised observations and rewards.

The lines were recorded on Python 3.13.18 and JAX 0.6.2 (PPO, 30 runs: Python 3.14.10 and JAX 0.11.2; SAC, 30 runs: Python 3.14.10 and JAX 0.11.2).

The room, the best line's saving over the reference, is an upper bound on what a deployed controller would gain: the MPC plans on the task's own model, estimating only the state, and no plant's controller has its model exact.

## Prices

| Price | Value | Unit | Trades | Source |
|---|---|---|---|---|
| `coal_price_usd` | 113 | USD/t | a tonne of coal burned against clinker made over the free-lime limit | IEA, Coal 2025, Prices and costs: ARA CIF steam coal, USD 113/t in 2024 |
| `coal_price_basis` | 2.51208e+10 | J/t | the heating value the coal's price is quoted at, which turns the price into EUR a joule | IEA, Coal 2025: the ARA marker's 6,000 kcal/kg (25.1208 GJ/t) |
| `usd_per_eur` | 1.0824 | USD/EUR | the coal's price in euros | ECB reference rate, EXR.A.USD.EUR.SP00.A, 2024 average |
| `co2_factor` | 9.46e-11 | t/J | the CO2 each joule of coal emits, charged with the coal | EU 2018/2066, Annex VI, Table 1 (IPCC 2006): other bituminous coal, 94.6 t CO2/TJ |
| `co2_price` | 64.8 | EUR/t | a tonne of the coal's CO2 against clinker made over the limit | EEA, use of auctioning revenues indicator: the EU allowance's 2024 average |
| `off_spec_value` | 58.8 | EUR/t | a tonne of clinker made while free lime is over the day's limit, against the coal that would have kept it under | ours, not sourced |
| `off_spec_per_percent` | 0 | EUR/t per % | the bracket's low end, a tonne of clinker per % of free lime over the limit by the strength it loses (0 as scored) | ZKG 1/2021 (N. Mahmud, from Alsop's handbook, 2019): +1 % free lime, -2 % of 28-day strength, at the clinker's EUR 58.8/t |
| `failure_cost` | 61.938 | EUR | a tripped kiln's step: the clinker it does not make, against the coal saved by running cold | Eurostat Comext DS-045409, extra-EU imports of CN 25231000, EUR 58.8/t in 2024, on the kiln's nominal 35.1 kg/s of clinker |
| `restart_steps` | 2880 | steps | how long a trip's lost clinker lasts: 24 h | ours, not sourced |

7 of 9 prices have a published source.
The rest stay unsourced (owner, 2026-12-05: off-spec clinker at its whole value, frozen because the room held at both ends of the bracket, and the 24 h restart).

## What it does not model

- A price on actuator wear. No published rate limit or wear cost was found for the coal feeder or the kiln drive in operation (2026-12-05), so moves are free.
- When tripping would pay. A trip never pays at the scored 24 h restart, nor at 30 h: its lump, EUR 178,000 at 24 h, is over three times the worst surviving window's cost under random and extreme actions, EUR 50,300. At a 3 h restart (EUR 22,300) it could.
- The window's last minutes. The heat the kiln holds is charged and credited at the coal's price, but part of a cut's coal would have left with the exhaust: a fuel cut over the last 1 to 3 min keeps EUR 0.3 to 6.4 a window (under 0.07 %); longer cuts cost or trip.
- Process CO2 from the feed's carbonate, which no move changes, and the kiln speed, which costs nothing here.
- The hot meal enters at the design model's 800 C; sourced plants run 850 to 900 C, which the hidden-plant catalogue carries as a documented deviation.
- The lab's free-lime sampling interval and delay. A plant samples clinker every 1 to 2 h and reports after its preparation and analysis time; here the free-lime reading is current every 30 s and only its noise is held for an hour (PHYSICS.md, Readings).

## Hidden plants and certified values

- **Hidden plants.** [The cement_kiln catalogue](../transfer/cement_kiln.md) lists how its plants differ from the design model and the reference's record on them; `transfer.evaluate("cement_kiln", policy)` runs a policy on them ([Transfer track](../transfer-track.md)).
- **Certified values.** `certified.value("cement_kiln", policy)` gives a policy's expected cost per step, the J above, with its standard error ([Certified values](../certified-evaluation.md)).

## Use it

```python
import gymnasium
import target_gym

env = gymnasium.make("TargetGym/cement_kiln-v2")
```
