# Wind Turbine: the task card

Frozen as `TargetGym/wind_turbine-v1` on 2026-12-06 at commit `c90a4bb081` (development stamp wind_turbine-dev6).

wind_turbine-v1 was first frozen on 2026-12-01. No release shipped that version, so it was frozen again in place on 2026-12-06 on a fixed plant, and every line was recorded again (owner, 2026-12-02 and 2026-12-04). The certified-evaluation study had found the expert's expected cost decided by rare cascades of overspeed trips that the 10 scored seeds a scenario never drew: a reset in a rotor wind over 32.5 m/s started at fine pitch, since the balancing pitch was sought only up to 30 deg, and tripped again at every restart. The reset now balances to feather; a trip keeps the turbine down for its 2 h restart, so a window holds at most one; and a smooth overspeed supervisor from about 1.10 times rated, reading the rotor in the free wind, feathers whatever the controller sends, so no controller tried reaches the trip.

## The job

A wind farm's turbine controller runs a 5 MW turbine above rated wind: it delivers the power the wind makes available, up to the rating or a curtailment's level, and spends as little as it can of the tower's fatigue life and the pitch system's wear doing so.

**The decision.** Every 0.25 s the agent commands the blade pitch and the generator torque, which the actuators follow at up to 8 deg/s and 15 kN m/s. It reads the rotor speed, the pitch, the generator torque, the electrical power, the rating, the nacelle's fore-aft acceleration, the nacelle anemometer and the overspeed supervisor's level; never the wind the rotor sees, the tower's deflection or the window's mean wind.

## The score

The cost is in USD, averaged over each whole episode. The score is the saving over the reference, 1 - J / J_reference, where J weights each scenario's mean cost by its share of operating time, on the scoring seeds 200 to 209 (`tg.score`).

| Scenario | Weight | What it is |
|---|---|---|
| `normal` | 0.494 | above rated, 13 to 25 m/s, IEC class B normal turbulence |
| `near_rated` | 0.288 | the transition at rated wind, where set-point smoothing and peak shaving act |
| `gusty_class_a` | 0.110 | a gusty day: class A turbulence intensity |
| `curtailment` | 0.071 | a 10 % de-rate set point at a time the seed draws |
| `near_cut_out` | 0.036 | high winds below cut-out, the pitch far toward feather |
| `extreme_gust` | 0.000 | one extreme operating gust at a time the seed draws |

## Baselines

The reference is the reference ladder's `published` rung, frozen as data: the ladder keeps the cheapest rung on its seeds, so its cost picked it. That rung is the task's published controller, which is also the shipped expert, `tg.make_expert`.

Recorded on the scoring seeds, 200 to 209 of each scenario, at commit `ce82b336ca` (wind_turbine-dev6). The interval is 95 %, over seeds, and over runs too for the learned agents. A scenario's column is the line's saving on that scenario alone. MPC on the observation ran on seeds 200 to 203 of each scenario alone, against the expert on the same windows. There the expert's J is 6.773e-05. The Trips column counts the episodes in which a line tripped at least once, of 60 for a line on every seed (6 scenarios of 10 seeds), of 24 for MPC on the observation (its 4 seeds) and of 1800 for PPO and SAC (30 runs on every seed).

| Baseline | J (USD a step) | Saving | Interval | `normal` | `near_rated` | `gusty_class_a` | `curtailment` | `near_cut_out` | `extreme_gust` | Trips |
|---|---|---|---|---|---|---|---|---|---|---|
| Doing nothing (actuators held) | 0.002537 | -4,037.5 % | [-5,723.3 %, -2,681.0 %] | -2,251.3 % | -7,210.6 % | -1,939.6 % | -1,679.4 % | -1,776.3 % | -61.4 % | 0 |
| Expert (the frozen reference) | 6.13e-05 | +0.0 % | [+0.0 %, +0.0 %] | +0.0 % | +0.0 % | +0.0 % | +0.0 % | +0.0 % | +0.0 % | 0 |
| MPC on the observation | 2.379e-05 (seeds 200 to 203) | +64.9 % | [+53.1 %, +71.4 %] | +66.4 % | +60.8 % | +69.7 % | +67.9 % | +72.3 % | +96.5 % | 0 |
| PPO, 30 runs | 0.003548 | -5,687.3 % | [-6,892.2 %, -4,729.8 %] | -2,650.8 % | -8,992.5 % | -1,785.8 % | -17,047.3 % | -2,183.5 % | -176.3 % | 0 |
| SAC, 30 runs | 0.02719 | -44,244.3 % | [-116,818.7 %, -15,902.8 %] | -28,799.0 % | -73,493.8 % | -15,447.8 % | -33,113.8 % | -30,025.5 % | -1,237.6 % | 0 |

PPO trained 30 runs of 204,800 steps in 341.4 s on 132 cores (cpu, JAX 0.11.2, ajax 0.5.0).

SAC trained 30 runs of 204,800 steps in 29411.5 s on 132 cores (cpu, JAX 0.11.2, ajax 0.5.0).

The PPO and SAC lines are a preliminary slice, not a protocol result: they trained on the measured reward but on `tg.make`'s single default configuration rather than the score's scenario mix, over whole episodes with no edge charge, at gamma 0.99 on agent seeds 0 to 29. PPO normalised observations and rewards; SAC normalised neither.

Every line was recorded on Python 3.14.10 and JAX 0.11.2.

The MPC on the observation solves every 0.25 s step over 30 s. A window takes it 5 to 11 h on one CPU, so it ran on 4 seeds a scenario (owner, 2026-12-05). A 1 s re-plan, its 30 moves each held for 4 steps, was tried on seed 200 of each scenario and dropped: it cost 1.2 to 27 times the expert's, most of it tower fatigue, and ran no faster, since a stage holding 4 steps makes each solve about 4 to 5 times dearer.

Where the saving comes from: each cost term's mean a step, in USD, each scenario weighted as J weights it (the reference on the host, by scorecard.host_episode, and the MPC's 24 saved windows, at commit ce82b336 on bob, the machine that recorded the MPC line). Each column sums to its line's recorded J, to within 0.5 %. Both columns are on seeds 200 to 203, the ones MPC on the observation ran on.

| Term | Expert (the frozen reference) | MPC on the observation | Share of the saving |
|---|---|---|---|
| Production lost | 3.536e-05 | 6.319e-06 | +66.1 % |
| Tower fatigue | 2.296e-05 | 4.664e-06 | +41.7 % |
| Pitch wear | 9.408e-06 | 1.281e-05 | -7.7 % |
| Trips | 0 | 0 | +0.0 % |
| Total | 6.773e-05 | 2.379e-05 | +100.0 % |

The room, the best line's saving over the reference, is an upper bound on what a deployed controller would gain: the MPC plans on the task's own model, estimating only the state, and no plant's controller has its model exact.

## Prices

| Price | Value | Unit | Trades | Source |
|---|---|---|---|---|
| `energy_price` | 39 | USD/MWh | an MWh of production lost against what the wind makes available, up to the set point, against the tower's fatigue and the pitch's wear | NREL, Cost of Wind Energy Review: 2022 Edition (NREL/TP-5000-88335), slide 62: the land-based reference project's LCOE, 39 $/MWh; inside wind's 2023 market value across regions, 13 to 60 $/MWh (LBNL, Land-Based Wind Market Report 2024, p. 6) |
| `capex_per_kw` | 1750 | USD/kW | the installed cost the tower's and the pitch system's shares are taken of | NREL/TP-5000-88335, slide 60: 1,750 $/kW (2022 dollars) |
| `turbine_share` | 0.553714 | - | the turbine's share of the installed cost, which the tower's and the pitch system's are shares of | NREL/TP-5000-88335, slide 60: the turbine, 969 of the 1,750 $/kW |
| `tower_share` | 0.252838 | - | the tower's cost, $1,225,000, spent over its design damage: its fatigue against production and the pitch's wear | NREL/TP-5000-88335, slide 60: the tower, 245 of the turbine's 969 $/kW |
| `pitch_share` | 0.0123839 | - | the pitch system's cost, $60,000, spent over its design travel: its wear against production and the tower's fatigue | NREL/TP-5000-88335, slide 60: the pitch system, 12 of the turbine's 969 $/kW |
| `tower_damage_design` | 43334.1 | (MN m)^4 a step | the rainflow damage that uses the tower up in 20 years, which sets what a unit of tower-base fatigue costs | Guo, Schlipf and Cheng, Wind Energ. Sci. 8, 149-171, 2023, Fig. 13: the NREL 5 MW under ROSCO, class 1A, a tower-base fore-aft DEL of 86 MN m (the fourth-power mean over 12 to 24 m/s at neutral stability) over 2e6 cycles at slope 4 in 20 years |
| `pitch_travel_design` | 0.19 | deg a step | the pitch travel that wears the pitch system out in 20 years, which sets what a degree of travel costs | Guo, Schlipf and Cheng 2023, Figs. 13 and 14: the top of ROSCO's accumulated pitch travel on the same turbine, 0.41 to 0.77 deg/s, read off the figures (owner's pick of the bracket's top, 2026-11-30); no design travel is published |
| `design_life_years` | 20 | years | the years the tower's and the pitch system's costs are spread over | IRENA, Renewable Energy Technologies: Cost Analysis Series, Wind Power, 2012: the LCOE's 20-year lifetime; Guo, Schlipf and Cheng 2023's DEL basis |
| `restart_steps` | 28800 | 0.25 s steps | an overspeed trip's manual restart, each 0.25 s step at the rated production's price: 2 h | inside a fleet's 1.3 to 2.5 h mean downtime per event (Hines, Ogilvie and Bond, Sandia SAND2013-7288, 2013, Table 1); an overspeed fault waits for a manual reset (AOC 15/50 user manual, p. 78) |
| `reset_callout` | 1000 | USD | the manual reset's callout, charged once a trip, against riding a gust close to the trip | ours, not sourced |

9 of 10 prices have a published source.
The rest stay unsourced (owner, 2026-11-30: the callout, frozen with the bracketed prices picked).

## What it does not model

- A published figure for the callout. The $1,000 is the project's own; no figure was found, and the owner froze the task with it unsourced (2026-11-30). It is charged only with a trip, and the reference trips in none of the 60 scored windows (it tripped once on the extreme gust before the re-freeze).
- A price on the rotor's speed band. The control system's overspeed supervisor acts from about 1.10 times rated (Heier, via US 8,882,460 B2), so a controller that keeps out of it has a band ending about 1.06 times rated at rest, lower while the rotor accelerates. Past it the supervisor feathers and the production it sheds is charged as lost; the supervisor has no price of its own, and nothing under it charges a rotor run fast (no published operating band was found; owner, 2026-11-30: reported, not priced). Until the re-freeze the band ran up to the trip at 1.20 times rated and the MPC used the rotor as a flywheel, to 1.16 times rated on near_rated; keeping under the supervisor costs it about 5 points of saving on the probe's 22 seeds (68.6 % to 63.7 %), most of them on near_rated (71.0 % to 61.3 %).
- A charge at the window's end. A policy that counts its steps gains 0.36 points of the reference's J (0.33 before the re-freeze) beyond what the same move earns mid-window, by holding the torque command at its top for the last 5 s: the converter caps power at the set point, so below it the rotor's speed is drawn into power, and the slower rotor is left after the window. All of it is on near_rated (1.11 % there, against 0.06 % mid-window, on the fixed plant). The observation has no clock. The score is left as it is (owner, 2026-11-30).
- Loads from rotational sampling, wind shear and tower shadow, and blade and drivetrain fatigue: the plant's tower loads sit under the published ones, so on the published design load the tower is about a third of the reference's cost.
- Operation below rated wind (Regions 1.5 and 2) outside the near-rated transition, and a lidar's preview of the wind ahead.
- The turbulence's full spectrum. The hub's turbulence is a first-order fit with the IEC Kaimal integral time scale; under the Kaimal spectrum itself the expert's cost doubles (certified-evaluation study, 2026-12-03). A realism question for the 0.10.0 batch, not a change in this version.
- Doing nothing reproduced across software stacks. With the pitch held, the overspeed supervisor is the only feedback on the rotor, and that loop carries float rounding far: the line's cost moves by up to 17 % between the recording stack (Python 3.14, JAX 0.11.2) and CI's records stack (Python 3.13, JAX 0.6.2), while the expert's moves by 5e-5 at most. CI holds it to its record at the usual 1e-3 on the recording stack, and to its trips on the other (owner, 2026-12-04).

## Hidden plants and certified values

- **Hidden plants.** [The wind_turbine catalogue](../transfer/wind_turbine.md) lists how its plants differ from the design model and the reference's record on them; `transfer.evaluate("wind_turbine", policy)` runs a policy on them ([Transfer track](../transfer-track.md)).
- **Certified values.** `certified.value("wind_turbine", policy)` gives a policy's expected cost per step, the J above, with its standard error ([Certified values](../certified-evaluation.md)).

## Use it

```python
import gymnasium
import target_gym

env = gymnasium.make("TargetGym/wind_turbine-v1")
```
