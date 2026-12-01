# Wind Turbine: the task card

Frozen as `TargetGym/wind_turbine-v1` on 2026-12-01 at commit `9594114783` (wind_turbine-v6).

## The job

A wind farm's turbine controller runs a 5 MW turbine above rated wind: it delivers the power the wind makes available, up to the rating or a curtailment's level, and spends as little as it can of the tower's fatigue life and the pitch system's wear doing so.

**The decision.** Every 0.25 s the agent commands the blade pitch and the generator torque, which the actuators follow at up to 8 deg/s and 15 kN m/s. It reads the rotor speed, the pitch, the generator torque, the electrical power, the rating, the nacelle's fore-aft acceleration and the nacelle anemometer; never the wind the rotor sees, the tower's deflection or the window's mean wind.

## The score

The cost is in USD, averaged over each whole episode. The score is the saving over the expert, 1 - J / J_expert, where J weights each scenario's mean cost by its share of operating time, on the scoring seeds 200 to 209 (`tg.score`).

| Scenario | Weight | What it is |
|---|---|---|
| `normal` | 0.494 | above rated, 13 to 25 m/s, IEC class B normal turbulence |
| `near_rated` | 0.288 | the transition at rated wind, where set-point smoothing and peak shaving act |
| `gusty_class_a` | 0.110 | a gusty day: class A turbulence intensity |
| `curtailment` | 0.071 | a 10 % de-rate set point at a time the seed draws |
| `near_cut_out` | 0.036 | high winds below cut-out, the pitch far toward feather |
| `extreme_gust` | 0.000 | one extreme operating gust at a time the seed draws |

## Baselines

The expert is the reference ladder's `published` rung, frozen as data: the ladder keeps the cheapest rung on its seeds, so its cost picked it.

Recorded on the scoring seeds at commit `b46a848571` (wind_turbine-v6). The interval is 95 %, over seeds, and over runs too for the learned agents. A scenario's column is the line's saving on that scenario alone.

| Baseline | J (USD a step) | Saving | Interval | `normal` | `near_rated` | `gusty_class_a` | `curtailment` | `near_cut_out` | `extreme_gust` | Trips |
|---|---|---|---|---|---|---|---|---|---|---|
| Doing nothing (actuators held) | 20.81 | -30995480.7 % | [-62837029.9 %, -6254246.2 %] | -44902496.9 % | -16315094.9 % | -40885529.8 % | -54421773.1 % | -35661449.9 % | -19521.6 % | 53 |
| Expert (the frozen reference) | 6.713e-05 | +0.0 % | [+0.0 %, +0.0 %] | +0.0 % | +0.0 % | +0.0 % | +0.0 % | +0.0 % | +0.0 % | 1 |
| MPC on the observation | 2.094e-05 | +68.8 % | [+60.0 %, +74.4 %] | +67.5 % | +62.2 % | +69.5 % | +67.9 % | +74.6 % | +100.0 % | 0 |
| PPO, 30 runs | 5.676 | -8454983.8 % | [-21348348.9 %, -1589129.1 %] | -11031444.2 % | -601086.4 % | -6670391.3 % | -59228891.6 % | -14320391.6 % | -4639.3 % | 159 |
| SAC, 30 runs | 0.06288 | -93577.3 % | [-266147.9 %, -22907.5 %] | -142671.7 % | -26444.3 % | -164227.2 % | -109507.1 % | -208037.7 % | +33.2 % | 30 |

PPO trained 30 runs of 204,800 steps in 139.5 s on 192 cores (cpu, JAX 0.11.2, ajax 0.5.0).

SAC trained 30 runs of 204,800 steps in 17655.9 s on 192 cores (cpu, JAX 0.11.2, ajax 0.5.0).

Every line was recorded on Python 3.14.10 and JAX 0.11.2.

Where the saving comes from: each cost term's mean a step, in USD, each scenario weighted as J weights it (each cost term of the env's reward, its mean a step over the window, the reference on the host (scorecard.host_episode) and the MPC's 60 saved windows, seeds 200 to 209, at commit b46a8485 on bob, the machine that recorded the MPC line). Each column sums to its line's recorded J, to within 0.5 %.

| Term | Expert (the frozen reference) | MPC on the observation | Share of the saving |
|---|---|---|---|
| Production lost | 3.16e-05 | 6.543e-06 | +54.3 % |
| Tower fatigue | 2.1e-05 | 4.514e-06 | +35.7 % |
| Pitch wear | 9.118e-06 | 9.882e-06 | -1.7 % |
| Trips | 5.409e-06 | 0 | +11.7 % |
| Total | 6.713e-05 | 2.094e-05 | +100.0 % |

The room, the best line's saving over the expert, is an upper bound on what a deployed controller would gain: the MPC plans on the task's own model, estimating only the state, and no plant's controller has its model exact.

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

- A published figure for the callout. The $1,000 is the project's own; no figure was found, and the owner froze the task with it unsourced (2026-11-30). It is under 1 % of the reference's cost: the reference trips once in the 60 scored windows, on the extreme gust, whose weight is under 0.001.
- A price on the rotor's speed band. Nothing short of the overspeed trip at 1.2 times rated charges a rotor run fast, and no published operating band under the trip was found (owner, 2026-11-30: reported, not priced). On one near_rated piece (seed 200, its first 200 s), the expert holds the rotor within 2 % of rated. The MPC runs it at 1.04 times rated on average, above 1.05 half the time and above 1.10 for 15 % of it, peaking at 1.12: it lets gusts speed the rotor up rather than pitch against them, and costs 36 % less than the expert there. Planned with its overspeed level at 1.10 instead of the trip's 1.20, it peaks at 1.06 and costs 11 % less: running above 1.06 takes 28 % off its cost, half of it tower fatigue and half pitch wear.
- A charge at the window's end. A policy that counts its steps gains 0.33 points of the reference's J beyond what the same move earns mid-window, by holding the torque command at its top for the last 5 s: the converter caps power at the set point, so below it the rotor's speed is drawn into power, and the slower rotor is left after the window. All of it is on near_rated (1.1 % there, against 0.06 % mid-window). The observation has no clock. The score is left as it is (owner, 2026-11-30).
- Loads from rotational sampling, wind shear and tower shadow, and blade and drivetrain fatigue: the plant's tower loads sit under the published ones, so on the published design load the tower is about a third of the reference's cost.
- Operation below rated wind (Regions 1.5 and 2) outside the near-rated transition, and a lidar's preview of the wind ahead.

## Use it

```python
import gymnasium
import target_gym

env = gymnasium.make("TargetGym/wind_turbine-v1")
```
