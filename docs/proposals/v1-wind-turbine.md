# v1 task page: wind_turbine

One page for `wind_turbine` against the nine items of the
[task protocol](../task-protocol.md), in the form of `v1-task-pages.md`. The
pilot session picked it as a replacement candidate on 2026-11-28. The wind v1
session wrote this page from 2026-11-28 to 2026-12-01. It was built on
`int/amendment3`, where PRs 235, 244, 247, 344, 346, 350 and 352 put the rebuilt
plant, its prices and the record machinery.

## wind_turbine

**Job.** A wind farm's turbine controller runs a 5 MW turbine above rated wind.
It delivers the power the wind makes available, up to the rating or a
curtailment's level, and spends as little as it can of the tower's fatigue life
and the pitch system's wear doing so. Every 0.25 s the agent sets the blade
pitch and the generator torque. It reads the rotor speed, the pitch, the torque,
the electrical power, the rating, the nacelle's fore-aft acceleration and the
nacelle anemometer. It never reads the wind the rotor sees, the tower's
deflection or the window's mean wind.

**Plant.** `wind_turbine-v6` (fingerprint 3b8f7de7d0500ebb), the NREL 5 MW
reference turbine:
- the rotor-averaged wind, Oye's dynamic inflow, and the tower's first fore-aft
  mode;
- the converter holding power at the set point;
- the overspeed trip at 1.2 times rated, which feathers the blades whatever the
  controller sends;
- RK4 at four sub-steps a step (PR 346).

**Score.** Dollars a step over a 10 min window (2400 steps), weighted over six
scenarios by their hours a year: normal 0.494, near_rated 0.288, gusty_class_a
0.110, curtailment 0.071, near_cut_out 0.036, extreme_gust 4.7e-5. The terms:
- production lost against what the wind makes available, up to the set point,
  at 39 $/MWh;
- the tower's fatigue, the rainflow damage of its base moment, at its $1,225,000
  over the damage that uses it up in 20 years (a published DEL of 86 MN m);
- the pitch system's wear, its travel, at its $60,000 over 0.19 deg a step for
  20 years;
- a trip, 2 h of rated production plus a $1,000 callout: $1,390.

The rainflow count charges open ranges as half cycles at every step, so the
window leaves no fatigue uncounted.

The table is the first freeze's (2026-12-01). The task was frozen again in place
on a fixed plant; "The re-freeze", below, gives what changed.

| Item | Status | Evidence |
|---|---|---|
| 1 | pass | The job above. `docs/cards/wind_turbine.md`. |
| 2 | pass, one price unsourced and one end effect, both by the owner | Every price that trades one goal against another has a published source except the callout ("Prices", below). The owner froze the task with the callout unsourced (2026-11-30); it is under 1 % of the reference's cost. The end probe found a 0.33-point gain on the reference's J from the torque at its top over the window's last 5 s, beyond what the same move earns mid-window, all of it on near_rated. The owner accepted it, noted on the card (2026-11-30). See "What the window's end pays", below. |
| 3 | pass | The ladder keeps `published`: S1's baseline controller (Jonkman 2009, ch. 7) with gains from its recipe. At the published design load, peak shaving buys tower life with production that no longer pays. Frozen by `scripts/reference_ladder.py --freeze` on the clean commit 55f8d88d (PR 350), `data/reference/wind_turbine.json`. On the scoring seeds it costs 6.713e-5 $ a step and trips once, on the extreme gust. |
| 4 | pass | `scripts/record_v1.py wind_turbine` on bob, on Python 3.14.10 and JAX 0.11.2 (the lock's environment; owner, 2026-11-30), `data/v1_records/wind_turbine.json`. Doing nothing, the expert, PPO and SAC ran at b46a8485. The MPC's 60 windows ran as `--episodes` lanes on a clean clone at 681649b6, which has the same plant, scoring and reference parts, and were assembled at b46a8485. The savings over the reference, with their 95 % intervals: doing nothing -3.10e7 % [-6.28e7 %, -6.25e6 %], 53 of 60 windows tripped (it costs 310,000 times the reference); the MPC +68.8 % [+60.0 %, +74.4 %], no trip, all 60 windows on bob; PPO -8.45e6 % [-2.13e7 %, -1.59e6 %], 159 trips; SAC -93,577 % [-266,148 %, -22,908 %], 30 trips. PPO and SAC ran 30 runs each. |
| 5 | pass | Recorded: the observation-only MPC saves 68.8 % [60.0 %, 74.4 %] over the frozen reference, with no trip: 62 % to 75 % on each scenario but the extreme gust, where the reference trips once and the MPC saves 100 %. By term (the card's breakdown): 54 % of the saving is production the reference leaves, 36 % the tower's fatigue and 12 % the reference's one trip, and the MPC spends 8 % more pitch travel. Part of it comes from running the rotor fast, which nothing short of the trip prices ("The rotor's speed band", below). The probe below gave 69.5 % [49.5 %, 78.5 %] at the same prices. |
| 6 | pass | Figure: `tests/energy/wind_turbine/test_wind_turbine_reality.py`, for example the rated generator torque, 43,093.55 N m [S1, p. 20], and the tower's first fore-aft frequency. Trips: `tests/test_failure_cost_bound.py::test_an_episode_with_a_trip_costs_more_than_any_without[wind_turbine]`. A trip costs 28,800 steps of rated production plus the callout, and the bound test shows that no window without one costs as much. Expert over doing nothing: doing nothing costs 20.81 $ a step against the expert's 6.71e-5, and it trips on 53 of the 60 windows. Determinism, `jit` and `vmap`: `tests/test_env_conformance.py`. All on int at b46a8485 (bob, 2026-11-30): 54 passed and 4 skipped by design. The skips are a disturbance declared and checked elsewhere, no attitude rate, not claimed unreachable, and the Cp/Ct table's known seam past tip-speed ratio 14.5. |
| 7 | pass | `target_gym.benchmark_speed`, batch 256, one core on bob (2026-11-30): 0.0744 M steps/s, so a 2400-step window's share of the batch is 32 ms. |
| 8 | pass | `docs/cards/wind_turbine.md` from `docs/cards/wind_turbine.json`, and the Gymnasium ID `TargetGym/wind_turbine-v1`. |
| 9 | pass | `scripts/freeze_v1.py wind_turbine` on the clean commit 95941147 (2026-12-01), `data/v1/wind_turbine.json`: `TargetGym/wind_turbine-v1`. The callout is unsourced and the end effect noted (owner, 2026-11-30). |

**The stack (owner's conditions, 2026-11-30).** The record and the card name
the Python and the JAX each line ran on (PR 352). The frozen-line canary was
checked on the stack CI's records job uses, `uv sync --frozen` under
`UV_PYTHON: "3.13"`, which resolves to Python 3.13.18 and JAX 0.6.2.
`test_v1_freeze`'s re-score of doing nothing and the expert against this record
gives a worst relative gap of 2.5e-6 against its 1e-3, with the same trips on
every scenario. Doing nothing, stepped on the host, took 705 s on one bob core,
past what the records job's 15 min allows. PRs 357 and 358 run it compiled, one
window at a time: 90 to 182 s on bob, depending on its load, with the same gap.

## Prices (item 2)

The owner's picks: 2026-11-29, "Published load, source all"; 2026-11-30, "Wind,
on its session's picks". Each figure was fetched twice. `PHYSICS.md` section 3
and `REALITY.md` [S25], [S27] and [S28] hold the sources.

| Price | Value | Source |
|---|---|---|
| Energy | 39 $/MWh | NREL Cost of Wind Energy Review 2022 (TP-5000-88335), slide 62: the land-based reference project's LCOE. Inside wind's 2023 market value across regions, 13 to 60 $/MWh (LBNL 2024, p. 6). |
| Capex | 1,750 $/kW | the same review, slide 60 |
| Tower's cost | 245 $/kW, $1,225,000 | the same slide |
| Pitch system's cost | 12 $/kW, $60,000 | the same slide |
| Tower design load | a DEL of 86 MN m over 2e6 cycles in 20 years: 43,334 (MN m)^4 a step | [S25] Fig. 13: the NREL 5 MW under ROSCO, class 1A, the fourth-power mean over 12 to 24 m/s at neutral stability |
| Pitch design travel | 0.19 deg a step | [S25] Figs. 13 and 14: the top of ROSCO's accumulated travel, 0.41 to 0.77 deg/s (owner's pick of the bracket's top); no design travel is published |
| Design life | 20 years | [S25]'s DEL basis |
| Restart | 2 h | inside a fleet's 1.3 to 2.5 h mean downtime per event (Hines, Ogilvie and Bond 2013, Table 1); an overspeed fault waits for a manual reset |
| Callout | $1,000 | none found; accepted unsourced by the owner (2026-11-30) |

`failure_cost` follows the energy price: it was fixed at 60 $/MWh before PR 350.

## What the window's end pays (item 2)

The frozen reference with one move over the window's last k steps, against the
same move mid-window, on seeds 200 to 209 of every scenario, read as the change
in the weighted J (95 % intervals, seeds resampled within each scenario). The
probe is `end_probe.py` in the session's scratch, one compiled program per
scenario.

- The pitch held where it is never pays. Held over the last 5 s it costs
  0.41 % [0.12, 0.72]; held mid-window, or for 30 s, it trips.
- The torque command at its top: the converter caps power at the set point, so
  below it the rotor's speed is drawn into power.

| Torque at its top for | 1 s | 2 s | 3 s | 5 s | 10 s | 30 s |
|---|---|---|---|---|---|---|
| at the end | -0.13 % | -0.22 % | -0.30 % | -0.49 % [-1.28, -0.10] | -0.46 % | +7.0 % |
| mid-window | -0.02 % | -0.05 % | -0.08 % | -0.16 % [-0.22, -0.10] | -0.44 % | -1.6 % |

The end's extra gain peaks at 5 s, at 0.33 points of the reference's J. All of
it comes from near_rated: -1.10 % at the end against -0.06 % mid-window. Every
other scenario gains as much mid-window as at the end. The mid-window gains are
the reference leaving set-point power undelivered: room, not an end effect. The
observation has no clock, so a policy can time the end only by counting steps
from the reset. The owner accepted it, noted on the card, as cstr's late push
was (2026-11-30). The fix, if wanted later, is an edge charge on the rotor's
kinetic energy at the window's end, as hvac's store is charged.

## The rotor's speed band

Nothing short of the overspeed trip at 1.2 times rated charges a rotor run
fast, and no published operating band under the trip was found. The owner
left it unpriced and reported on the card (2026-11-30). How fast each line runs
near rated, on one piece: near_rated, seed 200, its first 200 s (800 steps),
with `speed_band.py` in the session's scratch on bob at b46a8485. "MPC at 1.10"
is the record's MPC planned with its overspeed level at 1.10 instead of 1.20,
still backed off by the turbulence; its filter keeps the plant's model.

| Line | Mean speed | 99th percentile | Peak | Above 1.05 | Above 1.10 | Cost, $ a step | Lost | Tower | Pitch |
|---|---|---|---|---|---|---|---|---|---|
| Expert | 1.001 | 1.019 | 1.020 | 0 % | 0 % | 3.85e-5 | 1.02e-5 | 2.00e-5 | 8.4e-6 |
| MPC | 1.041 | 1.121 | 1.123 | 50 % | 15 % | 2.48e-5 | 1.02e-5 | 4.1e-6 | 1.05e-5 |
| MPC at 1.10 | 0.999 | 1.060 | 1.061 | 19 % | 0 % | 3.43e-5 | 1.03e-5 | 8.5e-6 | 1.55e-5 |

Speeds are in times rated. The MPC lets gusts speed the rotor up rather than
pitch against them, and costs 36 % less than the expert on this piece. Held
under 1.06, it still saves 11 %. Running above 1.06 takes 28 % off its cost,
half of it tower fatigue and half pitch wear; the production lost is the same
on all three. One piece of one seed is a diagnostic, not a measurement over the
scoring seeds.

## The item-5 probe

`observation_only_mpc(env, params, plan)` in `energy/wind_turbine/oracle.py`, as
`scripts/record_v1.py` builds it:

- **Planner.** The receding oracle on the env's own dynamics, planning 30 s
  (`OBSERVING_HORIZON`, 120 steps). The horizon file's 66.5 s would make a
  window take far longer than its 6.5 h. The tower's rainflow rows are counted
  online (Loew and Bottasso, WES 7, 1605, 2022), before each solve, on the plan
  it warm starts from. The rotor speed is backed off the trip by the scenario's
  turbulence. It solves every step and records 4 seeds a scenario, 200 to 203
  (owner, 2026-12-05).
- **A 1 s re-plan was tried and dropped (2026-12-05).** The same 30 s as 30
  moves held 4 steps each, solved once a second, on seed 200 of each scenario
  (commit 8a580786): no trip, but it cost 1.2 to 27 times the expert's on every
  scenario (saving -13.6 overall; normal -19.5, gusty_class_a -21.6,
  extreme_gust -0.17, near_rated -5.6, near_cut_out -26.3, curtailment -18.8),
  where solving every step saves +0.60 on near_rated and +0.96 on extreme_gust
  on the same windows. The loss is the tower: its fatigue cost 60 times the
  every-step plan's on near_rated, 92 % of the cost on normal. Nor was it faster:
  6.2 to 6.8 h a window against 6.4 to 10.9 h. A quarter of the solves, but a
  stage holding 4 steps carries their states and slacks, so its block of the
  solver's system is about 2.5 times wider (53 against 20) and each solve costs
  about 4 to 5 times more.
- **Filter.** The shared estimator (`estimation.Estimator`) on ten fields: the
  rotor speed, the pitch, the torque, the tower's position and velocity, the
  induced velocity, the turbulence, its rotor filter's two lags and the
  window's mean wind. It reads
  the rating off the observation and foresees no gust or curtailment. Its prior
  is the scenario's reset draws, so it is not scenario-blind in its first steps.
- **Fairness.** Both lines run through the same plant, limits and draws. On S1's
  normal windows the filter's errors on rotor speed and tower position have an
  RMS under 2 of its stated spreads
  (`tests/energy/wind_turbine/test_wind_turbine_observing_mpc.py`).

Before the prices were picked, the probe ran 15 windows at the low corner of the
sourced brackets (13 $/MWh, 0.10 deg a step, a tower DEL of 86 MN m). None
tripped and no solve failed. The weighted saving over S1 on the paired seeds,
with its 95 % interval:

| Tower DEL | 13 $/MWh, 0.10 deg a step | 60 $/MWh, 0.19 deg a step |
|---|---|---|
| 75 MN m | 59 % (49 to 67) | 73 % (56 to 81) |
| 86 MN m | 53 % (40 to 62) | 72 % (49 to 81) |
| 118 MN m | 41 % (21 to 55) | 71 % (34 to 81) |

At the high corner the MPC still planned at the low corner's prices, so that
column is a lower bound. At the picked prices (39 $/MWh, 0.19 deg a step) the
probe gave 69.5 % (49.5 to 78.5), also a lower bound. The record plans at the
picked prices and saves 68.8 % (60.0 to 74.4) on all ten seeds.

S5's tower damper [S5, Eq. 6], added around the expert, saves 13 % (against
S5's published 8 % of tower damage). Its gain was tuned by hand on one scoring
piece, so it is a bound, not a rung.

## The re-freeze (2026-12-06)

No release shipped the first freeze, so wind_turbine-v1 was frozen again in
place (owner, 2026-12-02 to 2026-12-05). The certified-evaluation study had
found the expert's expected cost decided by rare cascades of overspeed trips
that the scored seeds never drew. The plant is `wind_turbine-v6` at fingerprint
d7ed0fd6f183aa34:
- the reset balances the rotor at feather;
- a trip keeps the turbine down for its 2 h restart, so a window holds at most
  one;
- a smooth overspeed supervisor from about 1.10 times rated, reading the rotor
  in the free wind, feathers whatever the controller sends, and its level is the
  observation's eighth channel (`PHYSICS.md`).

What changed against the table above:

- **Item 3.** The ladder's `published` rung was frozen again on the fixed plant
  (commit 1e1f8bd8). On the scoring seeds it costs 6.13e-5 $ a step, with no
  trip.
- **Item 4.** Every line was recorded again on bob, on Python 3.14.10 and JAX
  0.11.2. Doing nothing, the expert, PPO and SAC ran at 3b53af6f. The MPC's 24
  windows, seeds 200 to 203 of each scenario, ran at 3b53af6f and ce82b336,
  which carry the same oracle code stamp, and were assembled at ce82b336. The
  savings over the reference, with their 95 % intervals:

  | Line | Saving | Interval | Trips |
  |---|---|---|---|
  | Doing nothing | -4037.5 % | [-5723.3 %, -2681.0 %] | 0 |
  | MPC on the observation | +64.9 % | [+53.1 %, +71.4 %] | 0 |
  | PPO, 30 runs | -5687.3 % | [-6892.2 %, -4729.8 %] | 0 |
  | SAC, 30 runs | -44244.3 % | [-116818.7 %, -15902.8 %] | 0 |

- **Item 5.** The MPC saves 60.8 % to 72.3 % on each scenario and 96.5 % on the
  extreme gust. By term, both on seeds 200 to 203 (the card's breakdown): 66 %
  of the saving is production the reference leaves and 42 % the tower's fatigue.
  The MPC spends 36 % more pitch travel, -8 % of the saving.
- **Item 6.** `tests/energy/wind_turbine/`, `tests/test_failure_cost_bound.py`
  and `tests/test_env_conformance.py` for wind_turbine, on bob at ce82b336
  (2026-12-06): 216 passed and 4 skipped by design, the same four as the first
  freeze.
- **Item 7.** `target_gym.benchmark_speed`, batch 256, one core on bob
  (2026-12-06): 0.0712 M steps/s, so a 2400-step window's share of the batch is
  34 ms.
- **Item 9.** `scripts/freeze_v1.py wind_turbine` on the clean commit c90a4bb0
  (2026-12-06), `data/v1/wind_turbine.json`: `TargetGym/wind_turbine-v1`, plant
  d7ed0fd6f183aa34, scoring 17aec201deaa5a68, reference c73b147c5a8b97b3.

## Left for v2

- Operation below rated wind (Regions 1.5 and 2) outside the near-rated
  transition.
- Blade and drivetrain loads (`PHYSICS.md` D2).
- Rotational sampling, wind shear and tower shadow (D4): the plant's tower loads
  sit under the published ones.
- A lidar line that previews the wind ahead.
- A price on the rotor's speed band, if one is published.
- An edge charge on the rotor's kinetic energy at the window's end.
