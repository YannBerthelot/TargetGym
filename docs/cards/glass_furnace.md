# Glass Furnace: the task card

Frozen as `TargetGym/glass_furnace-v1` on 2026-12-14 at commit `a0e8d81e87` (development stamp glass_furnace-dev7).

## The job

An operator runs a 500 t/day float furnace for what it sells: the glass fined and at forming temperature where it leaves for the tin bath, at the least cost in gas, electricity, carbon and crown wear, against unannounced swings in the gas's heating value, planned pull changes and the batch's wander.

**The decision.** Every 2 minutes the agent sets four levers: the gas valve, 0.25 to 0.75 kg/s, under a protected override that holds the hottest crown face 5 K under 1630 C (at 1625 C); the electric boost, 0 to 2.4 MW; the firing's tilt along the ports, -0.3 to 0.3; and the share of cullet charged, 10 to 45 %, drawn from a silo. It reads four couples (the crown, two on the floor, the canal), the fining share and the defects at the cold end, about 18 minutes after the glass leaves, the refiner's cooling, its own valve, the pull charged and the pull planned 8 h ahead, the cullet and the batch line, its boost, the silo's stock and the gas's heating value from the plant's chromatograph, one 4 min cycle late; never the glass's temperature and fining through the tank, the blanket's thickness or the sulfate.

## The score

The cost is in EUR, averaged over each whole episode. The score is the saving over the reference, 1 - J / J_reference, where J weights each scenario's mean cost by its share of operating time, on the scoring seeds 200 to 209 (`tg.score`).

| Scenario | Weight | What it is |
|---|---|---|
| `normal` | 0.700 | established operation: the walks only |
| `gas_rich` | 0.100 | an unannounced 6 % rise in the gas's heating value |
| `gas_lean` | 0.100 | an unannounced 6 % fall in the gas's heating value |
| `pull_up` | 0.050 | a planned 10 % rise in pull, shown ahead by its notice |
| `pull_down` | 0.050 | a planned 10 % fall in pull, shown ahead by its notice |

## Baselines

The reference is the reference ladder's `cascade` rung, frozen as data: the ladder keeps the cheapest rung on its seeds, so its cost picked it. It differs from the shipped expert, `tg.make_expert`; on this card, "expert" names the reference.

Recorded on the scoring seeds, 200 to 209 of each scenario, at commit `d36855b3ea` (glass_furnace-dev7). The interval is 95 %, over seeds, and over runs too for the learned agents. A scenario's column is the line's saving on that scenario alone. The Trips column counts the episodes in which a line tripped at least once, of 50 for a line on every seed (5 scenarios of 10 seeds) and of 1500 for PPO and SAC (30 runs on every seed).

| Baseline | J (EUR a step) | Saving | Interval | `normal` | `gas_rich` | `gas_lean` | `pull_up` | `pull_down` | Trips |
|---|---|---|---|---|---|---|---|---|---|
| Doing nothing (actuators held) | 99.61 | -58.7 % | [-68.1 %, -49.3 %] | -12.5 % | -39.2 % | -298.2 % | -250.2 % | -56.4 % | 0 |
| Expert (the frozen reference) | 62.78 | +0.0 % | [+0.0 %, +0.0 %] | +0.0 % | +0.0 % | +0.0 % | +0.0 % | +0.0 % | 0 |
| MPC on the observation | 61.29 | +2.4 % | [+1.2 %, +3.5 %] | +2.4 % | +1.7 % | +1.2 % | +3.9 % | +3.6 % | 0 |
| PPO, 30 runs | 447.3 | -612.5 % | [-794.0 %, -442.7 %] | -616.9 % | -572.1 % | -696.3 % | -545.0 % | -531.8 % | 0 |
| SAC, 30 runs | 174.5 | -178.0 % | [-261.9 %, -114.6 %] | -178.2 % | -174.3 % | -180.6 % | -169.2 % | -186.1 % | 0 |

PPO trained 30 runs of 204,800 steps in 82.6 s on 8 CPUs allotted by labd, of the 8 it could run on (cpu, JAX 0.11.2, ajax 0.5.0).

SAC trained 30 runs of 204,800 steps in 13467.7 s on 8 CPUs allotted by labd, of the 8 it could run on (cpu, JAX 0.11.2, ajax 0.5.0).

The PPO and SAC lines are a preliminary slice, not a protocol result: they trained on the measured reward but on `tg.make`'s single default configuration rather than the score's scenario mix, over whole episodes with no edge charge, at gamma 0.99 on agent seeds 0 to 29. PPO normalised observations and rewards; SAC normalised neither.

Every line was recorded on Python 3.14.10 and JAX 0.11.2.

The MPC on the observation is a particle filter on the plant (512 copies, weighed on the couples, the cold end's fining and defect readings and the batch line) under the library's planner without foresight: a new plan every 4 h knot, the fining mark priced at the filter's own spread (oracle.observation_only_mpc). Its line runs all ten seeds, 200 to 209, by the owner's pick (2026-12-06): on 200 to 203 alone its interval touched zero. An episode takes 4.3 to 7.3 h on one CPU lane. A signal, not a result: on one hidden plant with generic instrument and actuator errors (s2r/integration's dev plant 1, the normal day, seed 200, one episode a level), the MPC's room was gone at levels 2 and 3, its cost up 0.52 and 0.55 EUR a step against the reference's 0.13 and 0.24; on four such plants the reference's own gap stayed within 0 to 0.53 %, with no trip. The record's one loss, pull_up seed 202 (126.7 EUR a step, 78.4 of it tracking), was the planner's keep rule, not the plant (a trace of the episode, 2026-12-08): every re-plan from 120 h missed a limit row by about 1e-3, and the rule then kept the plan in force, so the plan made at 116 h ran for the last 52 h while its replay on the filter's estimate showed the fining under its mark from 128 h. The levers' build fixes it: a re-plan is weighed against the plan in force on the same state (owner, 2026-12-08). The design recorded here is not recorded again; the levers' redesign replaces it.

The room, the best line's saving over the reference, is an upper bound on what a deployed controller would gain: the MPC plans on the task's own model, estimating only the state, and no plant's controller has its model exact.

## Prices

| Price | Value | Unit | Trades | Source |
|---|---|---|---|---|
| `gas_price` | 60.5 | EUR/MWh | the gas burnt, against glass that leaves unfined, under the canal's 1100 C or with defects | Eurostat, EU non-household gas prices, second half of 2025: 60.5 EUR/MWh (Eurostat news, 8 May 2026, https://ec.europa.eu/eurostat/web/products-eurostat-news/w/ddn-20260508-3; REALITY.md [S21]) |
| `lost_glass_price` | 600 | EUR/t | a tonne of glass lost: the step's whole charged pull when the canal is under 1100 C or the fining share under its pass mark, and the plates the cold end rejects for their defects, against the gas that keeps it | ours, not sourced |
| `electricity_price` | 183.7 | EUR/MWh | a MWh of electric boost, against the gas it replaces | Eurostat, EU non-household electricity prices, second half of 2025, in the gas price's release (Eurostat news, 8 May 2026; REALITY.md [S21]) |
| `co2_price` | 74 | EUR/t | a tonne of CO2 from the gas burnt, at 0.202 t per MWh of gas (IPCC 2006's 56.1 t/TJ for natural gas), against the glass the gas keeps | the EU ETS's 2025 average, 74 EUR/t (ESMA, carbon markets report 2026; REALITY.md [N10], seen in search and not yet re-read) |
| `crown_campaign_cost` | 3.5e+07 | EUR | the crown's wear: a campaign's cost spread over its 18 years, times the square of the crown's swing over a day against that of a 27.5 K peak-to-peak sine, against firing that moves the crown | a float furnace rebuilt for 35 MEUR in 2008, expected to last 18 years (British Glass, REALITY.md [S37]); swings of 25 to 30 K doubled one crown's corrosion (REALITY.md [TR5]); the square law is ours (owner, 2026-12-08, accepted) |
| `cullet_saving` | 0.25 | - | cullet drawn beyond the supply, credited at the gas and CO2 it saves: 2.5 % of the gas per 10 points of cullet share | AGC, cullet and energy (REALITY.md [S22]); Deloitte for Glass for Europe, 2016 (REALITY.md [N4]) |

5 of 6 prices have a published source.
The rest stay unsourced (owner, picker 2026-12-07: lost glass at 600 EUR/t, the owner's pick near a market figure. The only per-tonne quotes found are a market-research aggregator's, not re-fetched: float glass at USD 637 to 690 a tonne in Germany and France through 2025 (IMARC, imarcgroup.com/float-glass-price-trend). Any price from 300 to 700 EUR/t gives the same back-off (PHYSICS.md, cold review 4); hidden plants (owner, 2026-12-07): the fining reading's bias and the batch line's bias, accepted unsourced (docs/transfer/glass_furnace.md); and (owner, 2026-12-08) the couples' local excursions: the crown's 1.1 K, their 30 min decay and one every 2 h, the floor's 1.1 K sourced (Chmelar 2000); the levers (owner, 2026-12-08): the crown wear's square law, (s / 9.72 K)^2 of a campaign, the doubling at a 27.5 K swing sourced and the square ours; the boost's 2.4 MW, a tenth of the design firing, no float figure in MW found).

## What it does not model

- Published defect rates: the defects a kelvin of block rise and a share of reboil give off are ours (PHYSICS.md, cold review 15).
- The batch as a decision, the air preheat and the stack, the level loop, the tweel and the waist coolers (PHYSICS.md, cold review 9 and 10).
- A charge at the window's end. The furnace runs on past the cut, and no reading tells a policy where the cut is; the MPC charges its plans a 24 h tail past it (oracle.TAIL_HOURS).
- The firing reversal: the design model averages it (PHYSICS.md, cold review 9). The hidden plants' crown couple reads its swing, 15 K either way at level 3 after a crown that cycled through 25 to 30 C (Balandis and Nizeviciene 2011, not named as the reversal); the triangle's shape and phase are ours (owner, 2026-12-07).

## Hidden plants and certified values

- **Hidden plants.** [The glass_furnace catalogue](../transfer/glass_furnace.md) lists how its plants differ from the design model and the reference's record on them; `transfer.evaluate("glass_furnace", policy)` runs a policy on them ([Transfer track](../transfer-track.md)).
- **Certified values.** `certified.value("glass_furnace", policy)` gives a policy's expected cost per step, the J above, with its standard error ([Certified values](../certified-evaluation.md)).

## Use it

```python
import gymnasium
import target_gym

env = gymnasium.make("TargetGym/glass_furnace-v1")
```
