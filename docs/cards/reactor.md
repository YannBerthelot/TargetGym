# Reactor: the task card

Frozen as `TargetGym/reactor-v1` on 2026-11-30 at commit `710a6ea73e` (development stamp reactor-dev10).

## The job

A pressurized water reactor operator follows the day's load plan with the control rods, the soluble boron and the turbine's loading rate, taking as much of the plan as the core can carry while the average coolant temperature, the flux difference and the rod insertion stay inside their limits, at the least lost output and effluent.

**The decision.** Every 30 s the agent sets the rod demand, the boron flow (a dilution or a boration, which reaches the core 10 min later) and the turbine's loading rate.

## The score

The cost is in USD, averaged over a 7-day run of 20160 steps, charged once for what the store lost and credited for what it gained (`stored_value`). The score is the saving over the reference, 1 - J / J_reference, where J weights each scenario's mean cost by its share of operating time, on the scoring seeds 200 to 209 (`tg.score`).

| Scenario | Weight | What it is |
|---|---|---|
| `baseload` | 0.892 | full load all day with the frequency-control wobble |
| `edf_daily` | 0.043 | 100-50-100 at 2 %/min, held 3 to 8 h |
| `krsko_slow` | 0.043 | 100-50-100 at about 8 %/h and straight back |
| `fast_return` | 0.022 | 100-50-100 at 5 %/min, the EUR's fastest, held 3 to 8 h |

## Baselines

The reference is the task's shipped expert, `tg.make_expert`, frozen as data.

Recorded on the scoring seeds, 200 to 209 of each scenario, at commit `c8289a8bbd` (reactor-dev10). The interval is 95 %, over seeds, and over runs too for the learned agents. A scenario's column is the line's saving on that scenario alone. The Trips column counts the episodes in which a line tripped at least once, of 40 for a line on every seed (4 scenarios of 10 seeds) and of 1200 for PPO and SAC (30 runs on every seed).

| Baseline | J (USD a step) | Saving | Interval | `baseload` | `edf_daily` | `krsko_slow` | `fast_return` | Trips |
|---|---|---|---|---|---|---|---|---|
| Doing nothing (actuators held) | 43.22 | -9,333.6 % | [-36,086.6 %, -3,907.3 %] | -21,043.9 % | -5,717.9 % | -45,262.1 % | -4,503.5 % | 30 |
| Expert (the frozen reference) | 0.4582 | +0.0 % | [+0.0 %, +0.0 %] | +0.0 % | +0.0 % | +0.0 % | +0.0 % | 0 |
| MPC on the observation | 0.1438 | +68.6 % | [+53.2 %, +71.7 %] | +5.3 % | +75.8 % | +36.1 % | +77.3 % | 0 |
| PPO, 30 runs | 1.274e+05 | -27,814,126.5 % | [-88,024,491.7 %, -6,959,900.9 %] | -373,622,395.7 % | -2,219,638.1 % | -16,990,727.6 % | -2,345,280.8 % | 1198 |
| SAC, 30 runs | 9416 | -2,055,199.6 % | [-6,575,449.6 %, -804,485.1 %] | -26,832,868.5 % | -209,802.8 % | -1,674,846.6 % | -159,109.8 % | 1173 |

PPO trained 30 runs of 204,800 steps in 179 s on 24 cores (cpu, JAX 0.11.2, ajax 0.5.0).

SAC trained 30 runs of 204,800 steps in 16936.3 s on 32 cores (cpu, JAX 0.11.2, ajax 0.5.0).

The PPO and SAC lines are a preliminary slice, not a protocol result: they trained on the measured reward but on `tg.make`'s single default configuration rather than the score's scenario mix, over whole episodes with no edge charge, at gamma 0.99 on agent seeds 0 to 29. PPO normalised observations and rewards; SAC normalised neither.

The record does not name the Python and the JAX its lines ran on.

Where the saving comes from: each cost term's mean a step, in USD, each scenario weighted as J weights it (each cost term of the env's reward summed over the recorded runs, the reference compiled and the MPC on the host as tg.score runs them, seeds 200 to 209, at commit e2b451b6 on the machine that recorded the MPC line, pinned to the same 90 cores). Each column sums to its line's recorded J, to within 0.5 %.

| Term | Expert (the frozen reference) | MPC on the observation | Share of the saving |
|---|---|---|---|
| Plan not taken | 0.3024 | 0.01597 | +91.1 % |
| Derate | 0.00082 | 0 | +0.3 % |
| Tavg off program | 0.00303 | 0.01611 | -4.2 % |
| Effluent | 0.1486 | 0.1107 | +12.1 % |
| Trips | 0 | 0 | +0.0 % |
| End charge | 0.0033 | 0.00105 | +0.7 % |
| Total | 0.4582 | 0.1438 | +100.0 % |

The room, the best line's saving over the reference, is an upper bound on what a deployed controller would gain: the MPC plans on the task's own model, estimating only the state, and no plant's controller has its model exact.

## Prices

| Price | Value | Unit | Trades | Source |
|---|---|---|---|---|
| `derate_price_per_MWh` | 80 | USD/MWh | an MWh of the plan the turbine does not take, or that the offset's limits take off | PJM's 2022 real-time load-weighted average, $80.14/MWh (IMM report to the Members Committee, January 2023, slide 12) |
| `spot_price_per_MWh` | 80 | USD/MWh | the output Tavg's steam conditions lose past its 1.6 K free band, 0.23 % of it a kelvin (imbalance_multiple, the Carnot slope at 547 K steam and 305 K condenser) | PJM's 2022 real-time load-weighted average, $80.14/MWh (IMM report to the Members Committee, January 2023, slide 12) |
| `effluent_price` | 0.0628 | USD/kg | a kg of water or acid injected, which displaces a kg of coolant to treat | EPRI 1011728 (2005), pp. 3-4 and 3-15: liquid radwaste processing at $0.15 to $0.60 a gallon, typically under $0.25, so $0.040 to $0.159 a kg |
| `restart_steps` | 5760 | 30 s steps | a trip's dead time before the restart, each 30 s step at a step of the plant's whole output (failure_cost) | 48 h, inside APR1400's 22 to 70 h from the scram to the rods' withdrawal for the restart (Castro Monteiro et al., KNS Spring 2020, 20A-065) |
| `standby_steps` | 720 | 30 s steps | a timed limit's overrun: hot standby before the return, at the trip's step price | 6 h, Doel-3's time down before its return (INIS 1ypr9-dk595) |

5 of 5 prices have a published source.

## What it does not model

- The wear of rod stepping: no published price for a rod step was found, so the rods move free (their travel is still counted).
- Grey-rod operation (EDF's Mode G): one black bank holds the offset and the boron holds Tavg.
- Axial damping that changes through the cycle.
- The xenon peak after a scram: 1,419 pcm, under the 1,800 to 3,200 pcm test band.
- Load-follow days drawn from real units' output: each day is its source's standard shape.
- Xenon in the end charge: the stock a run ends with counts Tavg's place in its band, the rods and the boron line.
- The rule against entering a limit's Condition on purpose: Tavg may sit above its DNB limit for its 2 h to restore (STS LCO 3.4.1, Condition A) at no charge past its band price, where the 2 h is time to find and correct an off-normal condition (NUREG-1431 Rev. 5.0, Vol. 2, B 3.4.1, Required Action A.1) and an action statement is not entered for operational convenience (NRC OpESS 2012/02 Rev. 1, section 03.02). The MPC on the observation enters it on a fast drop, for about 40 min, and pays the band price; its planner holds the limit as hard, so the 2 h buys it nothing.

## Hidden plants and certified values

- **Hidden plants.** [The reactor catalogue](../transfer/reactor.md) lists how its plants differ from the design model and the reference's record on them; `transfer.evaluate("reactor", policy)` runs a policy on them ([Transfer track](../transfer-track.md)).
- **Certified values.** `certified.value("reactor", policy)` gives a policy's expected cost per step, the J above, with its standard error ([Certified values](../certified-evaluation.md)).

## Use it

```python
import gymnasium
import target_gym

env = gymnasium.make("TargetGym/reactor-v1")
```
