# wind_turbine against the v1 task protocol

One page for `wind_turbine`, a replacement candidate picked by the pilot session
on 2026-11-28, in the format of `v1-task-pages.md`. Judged on the rebuilt plant
(the stack of draft PRs 235, 244 and 247, merged with `int/amendment3` at
6b26ee4c), since the plant on int is the one the owner chose to replace.

**Job.** A wind farm's turbine controller runs a 5 MW turbine above rated wind:
it delivers the power the wind makes available up to the rating, and spares the
tower and the pitch system. Every 0.25 s the agent sets the blade pitch rate and
the generator torque rate (`docs/environments/wind_turbine.md:9`).

**Score.** Dollars a step over a 10 min window (2400 steps), weighted over six
scenarios by their hours a year: production lost against the available power at
the energy price, the tower's fatigue (the rainflow count of its base moment at
its share of the turbine's cost over its design life) and the pitch system's
wear (its travel, priced the same way). An overspeed trip feathers the rotor and
charges a 2 h restart. The rainflow charge counts open ranges as half cycles at
every step, so nothing is left uncounted at the window's end.

| Item | Status | Evidence |
|---|---|---|
| 1 | pass | `docs/environments/wind_turbine.md:9` |
| 2 | fail | Three trade-off numbers are ours. The tower's design rate, 1041 (MN m)^4 a step, and the pitch's, 0.06644 deg a step, are measured on S1's own controller (`PHYSICS.md` section 3), so the reference uses each part up exactly by construction and the tower is about nine tenths of its cost. On a published design load (70 to 125 MN m, [S25]) the tower would be about 1 % (`PHYSICS.md` D4). The energy price (60 $/MWh), capex (1750 $/kW) and turbine share (0.75) are ours inside sourced ranges; the restart (2 h) and the callout ($1000) are ours. No end probe run yet. |
| 3 | fail | The ladder keeps `published_shaved`: S1's baseline controller (Jonkman 2009, ch. 7) with gains from his recipe on the wake-frozen plant, and ROSCO's peak shaving [S2 Sect. 5.3] (PR 247). Not frozen in the package: it waits for item 2's prices, and the price picks the rung (below). On the scoring seeds it costs 1.098e-3 $ a step (tower 83 %, lost production 9 %, pitch 7 %, trips 0.6 %) and trips once (extreme_gust, seed 204). |
| 4 | fail | Nothing recorded on the rebuilt plant. |
| 5 | pass at today's prices, on the seeds paired so far | 80 % on normal (73 to 86 %), the probe below |
| 6 | pass, to confirm on the rebuilt plant | Figures: `tests/energy/wind_turbine/test_wind_turbine_reality.py` (rated torque, peak Cp, the tower's first fore-aft frequency). Trips: `tests/test_failure_cost_bound.py`. Determinism, `jit`, `vmap`: `tests/test_env_conformance.py`. Expert over doing nothing: to measure. |
| 7 | pass | 0.058 s a window in a vmapped batch of 256 (the reference, bob, 8 cores) |
| 8 | fail | No card, no Gymnasium ID |
| 9 | fail | Not frozen |

**What checking the brief found.**
- PR 224 is docs only. The rebuilt plant (rotor-averaged wind, the converter
  holding the set point, the rainflow count, peak shaving) is in draft PRs 235,
  244 and 247, unmerged and 461 commits behind int. int still runs v6: the point
  wind, the old gains and the half-cycle count, which the 2026-11-23 review rated
  3.5 out of 10. The four merge conflicts with int were small (the oracle's event
  clocks, the ladder's frozen rungs).
- The tower price was the owner's on 2026-11-23 (normalised on the reference,
  shown the published alternative). The 2026-11-28 reading of items 2 and 3
  ("source every price first") reopens it, and with it the pitch's design rate.
- The registry's receding MPC plans no tower fatigue (its docstring: "with no
  rows the fatigue is not planned"), so it ignores nine tenths of the cost. The
  probe's MPC adds the tower's rainflow rows online (Loew and Bottasso, WES 7,
  1605, 2022), counted before each solve on the plan it warm starts from.

**The price picks the expert.** The design rates enter neither the dynamics nor
any observation, so the same episodes can be rescored at another price (seeds
200 to 209, every scenario, $ a step):

| Tower priced on | Kept rung | Expert's J | Tower's share | Pitch's share |
|---|---|---|---|---|
| S1's own damage, 1041 (MN m)^4 a step (today) | `published_shaved` | 1.098e-3 | 83 % | 7 % |
| A 70 MN m design load [S25] | `published` (S1 alone), 15 % cheaper | 1.98e-4 | 34 % | 38 % |
| A 125 MN m design load [S25] | `published`, 27 % cheaper | 1.37e-4 | 5 % | 55 % |

Peak shaving buys tower life with production near rated (lost production there
2.49e-4 against S1's 6.7e-5), so it only pays while the tower is dear. On the
published load the pitch's wear, also normalised on S1, becomes the largest
term: its design rate needs a source as much as the tower's.

**Sourced prices (owner's pick of 2026-11-29: "Published load, source all").**
Each figure was fetched twice. The full notes are in the session notes,
`wind-turbine-prices-2026-11-29.md`.

| Price | Today | Sourced | Source | Status |
|---|---|---|---|---|
| Tower design load | S1's own damage, 1041 (MN m)^4 a step (a DEL of 34 MN m) | DEL 86 MN m: 43,300 (MN m)^4 a step | [S25] Fig. 13 | sourced |
| Tower's cost | 0.75 x 0.263 of capex: $1.726M | 245 $/kW: $1.225M | NREL Cost of Wind Energy Review 2022 (TP-5000-88335), slide 60 | sourced |
| Pitch system's cost | 0.75 x 0.0266 of capex: $174,563 | 12 $/kW: $60,000 | the same slide | sourced |
| Capex | 1750 $/kW | 1750 $/kW | the same slide | sourced |
| Design life | 20 years | 20 years | [S25]'s DEL basis | sourced |
| Pitch design travel | S1's own, 0.06644 deg a step | 0.10 to 0.19 deg a step | [S25] Figs. 13 and 14 (ROSCO's travel, low confidence) | bracket |
| Energy price | 60 $/MWh | 13 to 60 $/MWh | LBNL Land-Based Wind Market Report 2024, p. 6 | bracket |
| Restart | 2 h | 2 h, inside 1.3 to 2.5 h | Hines, Ogilvie and Bond 2013 (SAND2013-7288), Table 1 | sourced |
| Callout | $1000 | $1000 | none found | ours |

Notes on the table:
- *Tower design load.* [S25] gives the NREL 5 MW under ROSCO's feedback, class 1A,
  on the task's own basis: 2e6 cycles over 20 years at one above-rated wind,
  m = 4. The value is the fourth-power mean over the 12 to 24 m/s bins at
  neutral stability, the IEC design case. It is the only published load for
  this turbine and controller family on that basis.
- *Tower load sensitivity.* The task's normal turbulence is class B (Iref 0.14).
  Scaled by sigma that would give about 75 MN m, an assumption rather than a
  source. [S25]'s Kaimal runs (Fig. 14) give 79 to 118 MN m. The room is
  reported at both.
- *Plant against published load.* The plant's own loads are under the
  published ones (D4: no rotational sampling, shear or tower shadow), so on
  this load the tower is a minor term.
- *Pitch design travel.* No published design travel was found, so the bracket
  is ROSCO's typical travel. It is read as accumulated travel per 30 min,
  which [S25]'s text calls the pitch rate's spread.
- *Energy price.* The bracket is the 2023 market value of wind across regions.
  The cost of energy (LCOE) is 39 to 49 $/MWh (NREL 2022 and 2024 reviews,
  LBNL p. 5).
- *Restart.* The bracket is a fleet's mean downtime per event; nothing
  specific to an overspeed trip was found.
- *Callout.* No published figure was found. The trip charge is under 1 % of
  the reference's cost.

**Item-5 probe.** `observation_only_mpc`: the estimator on the six plant
channels, wrapping the receding MPC (30 s horizon, the tower's rainflow rows
counted online), at today's prices. It is paired with the frozen expert on the
same seeds and host, and scored by `tg.score`'s headline. Every full window so
far ran with no trip and no failed solve. A solve takes 7.6 to 12.7 s, so a
window takes about 5 h.

| Scenario | Seeds paired | Saving over the expert | 95 % interval |
|---|---|---|---|
| normal | 200 to 204 | 79.7 % | 73.2 to 86.1 % |
| curtailment | 200 to 204 | 79.9 % | 75.5 to 85.1 % |
| near_rated | 200 | 38.1 % | one seed |
| near_cut_out | 200 | 79.6 % | one seed |
| the rest | running | | |

*By cost term.* Nearly all of the saving is tower damage. On an 800-step piece
of normal 203 the tower falls from 7.59e-4 to 4.66e-5 $ a step, lost
production from 3.70e-5 to 6.6e-6, and pitch from 5.98e-5 to 5.23e-5. Under the
expert the damage sits in a few large, slow cycles: the 20 largest carry 93 %
of it, and cycles shorter than 4 s (the tower's own mode) carry 10 %. The MPC
halves the window's largest moment range, from 25.7 to 13.1 MN m. At the
fourth power that is a 16-fold cut. This agrees with `PHYSICS.md` D4: slow
swings dominate the damage.

*Speed band.* The MPC lets the rotor swing wider (std 0.058 against
0.019 rad/s), which costs nothing up to the trip at 1.2 times rated. Planning
with the trip at 1.10 times rated keeps the rotor under the expert's own peak
(1.285 against 1.317 rad/s), and the saving still holds at 86 % against 88 %.
So on normal the rotor's flywheel is not where the saving comes from.

On near_rated it partly is. On an 800-step piece of seed 200 the MPC saves 31 %
with the trip at 1.2 times rated. It holds the rotor 6 % fast on average, peaking
at 14 % over rated, and that cuts lost production tenfold. Planned with the trip
at 1.1 times rated, the rotor runs at rated speed on average and peaks at 6 %
over, and the saving falls to 18 %: the same production, bought with three times
the pitch travel. So about 13 of the 31 points come from running fast near
rated, which nothing in the score prices short of the trip. No source for an
operating band under the trip has been found.

*Honesty and fairness.* Both lines run through the same plant, limits and
draws. The estimator's z-scores are 0.97 on rotor speed and 0.86 on tower
position, and its rotor wind is off by 0.09 m/s.

*Ladder.* S5's tower damper [S5, Eq. 6], added around the expert, saves 13 %
weighted (against S5's published 8 % of tower damage). Its gain and corners
were tuned by hand on one scoring piece, so it is a bound, not a rung. The MPC
saves 60 % over it on the paired seeds.

*Price.* The same windows were rescored against S1, the rung a published
design load keeps [S25]. The MPC planned at today's price, so these are lower
bounds. It saves 31 % at 70 MN m and 8 % at 125 MN m, and at 125 MN m
near_cut_out is 10 % worse than S1.

*Anemometer.* It read the hub's point wind, which led the rotor's wind by 1.5 s,
and a nacelle anemometer gives no such preview. On the owner's pick of
2026-11-29 ("Remove the preview") it now reads the rotor's wind (PR 344).

**Room at the sourced prices (2026-11-29).** The MPC above, planned at the low
corner (13 $/MWh, 0.10 deg a step, a tower DEL of 86 MN m, NREL's shares). It
ran 15 windows: seeds 200 to 202 on normal, gusty_class_a and near_rated, and
200 to 201 on the rest. None tripped and no solve failed. S1 ran seeds 200 to 209
and is repriced, since prices enter neither the dynamics nor the observations.
The table gives the weighted saving over S1 on the paired seeds, with its 95 %
interval. At the high corner the MPC still plans at the low corner's prices, so
that column is a lower bound.

| Tower DEL | 13 $/MWh, 0.10 deg a step | 60 $/MWh, 0.19 deg a step |
|---|---|---|
| 75 MN m | 59 % (49 to 67) | 73 % (56 to 81) |
| 86 MN m | 53 % (40 to 62) | 72 % (49 to 81) |
| 118 MN m | 41 % (21 to 55) | 71 % (34 to 81) |

The pitch costs both lines about the same, so the saving is the tower plus lost
production. Lost production is 35 % of the saving at 13 $/MWh and 71 % at 60.

On near_rated the MPC runs the rotor 4 to 5 % fast on average and peaks at
16 % over rated, against S1's 3 %. Running fast is priced only at the trip, at
1.2 times rated.

At 39 $/MWh (NREL 2022's LCOE) and 0.19 deg a step, the room is 69.5 % (49.5
to 78.5), also a lower bound. The full tables are in the session notes,
`wind-turbine-room-2026-11-29.md`.

*Integrator.* The plant takes four RK4 sub-steps a step since PR 346. With two
sub-steps, the fatigue count was 0.14 % off LSODA; with four it is 0.005 % off.
The change moves the scored J by under 1e-4, so the room above stands. The
planner integrates as the plant does, so a window takes about 6.5 h on bob. A
lane holds 13.5 GB.

**Cheapest path, on go.**
1. Owner decisions, first, because the MPC plans on the prices:
   - the energy price;
   - the pitch's design travel;
   - the callout;
   - whether to price the rotor's speed band.
2. Put the prices in the code. Derive `failure_cost` from `energy_price`:
   today it is fixed at 60 $/MWh. Then add `observation_only_mpc` to the
   oracle and put wind in `charter.FLAGSHIP`.
3. Freeze the expert, then run `record_v1.py` on bob, on a clean clone of the
   final tree. That is 60 MPC windows at about 6.5 h each. About 13 lanes fit
   at the start, growing as distillation's slots drain, so about 30 h.
4. The card, item 6's five checks, item 7's timing, then `freeze_v1.py`.

**Left for v2.** Below-rated operation (Regions 1.5 and 2 outside the
near_rated transition); blade and drivetrain loads (D2); rotational sampling,
shear and tower shadow (D4); a lidar line.
