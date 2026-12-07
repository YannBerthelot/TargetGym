# v1 build plan: plane3d_racetrack

The build of `plane3d_racetrack` to v1, against the nine items of the task
protocol, written on 2026-12-05 after its room probe (notes folder,
`racetrack-probe-2026-12-05.md`) and the owner's picks of that day:

- the set-point MPC counts, documented as such: its saving is a lower bound on
  full control;
- the end energy is charged, in PR 251's score, so the room is the corrected
  figure, about 2.97 % [2.86, 3.09];
- PRs 239 and 251 land in `int/amendment3` right after 0.8.0 is tagged, not
  in 0.8.0.

Everything below is on the local branch `probe/plane3d-racetrack`. Nothing
lands before the 0.8.0 tag, and no record runs before the pilot has this plan
and its unsourced figures.

## Job and score

**Job.** A crew holds an A320 over a fix while ATC sequences the arrivals,
burning as little fuel as the hold allows: at the assigned level within 100 ft,
on the published pattern within 0.75 NM and 10 deg of its track, never above
the maximum holding airspeed. The time is ATC's, so the score is fuel, in kg a
second, over a 20 min window, weighted over seven scenarios.

**The end-energy charge** (built, test first, `tests/plane3d/test_plane3d_hold_energy.py`):
- `hold.stored_value`: the flight energy, the window's mass times
  `g z + V^2 / 2` (V the true airspeed in the steady wind), in kg of fuel at
  the fuel the engines burn for a joule of thrust work at the hold's level and
  assigned speed (the A320's sourced fuel law over the airspeed);
- the evaluation charges its change across the window both ways, once, as pH's
  tanks (`unscored_steps=1`, `edge_charge="stored_value"`, `edge_credit=True`);
- a cut to idle over the window's last minute now saves under a fifth of what
  it saved uncharged (the test's bound).

## The nine items

| Item | Plan | State |
|---|---|---|
| 1 Job | As above, on the card. | Done, on the card (`docs/cards/plane3d_racetrack.json`) |
| 2 Prices | Fuel is the unit; the end energy at the sourced fuel law. The bands and the cap carry our own price per band width; they act as limits ("Prices", below). | Built; band prices for the owner |
| 3 Expert | The shipped expert, L1 guidance over TECS at green dot (or 5 kt under the cap), tuned by ArduPilot's guide on seeds 100 to 109. Frozen as an expert-kind reference, as the reactor's: `charter.EXPERT_REFERENCE` gains the task, then `scripts/reference_ladder.py --freeze`. | Frozen (`data/reference/plane3d_racetrack.json`) |
| 4 Baselines | `scripts/record_v1.py plane3d_racetrack`: nothing, expert, MPC (4 seeds a scenario), PPO, SAC. `charter.FLAGSHIP` gains the task. | Recorded, 2026-12-07 (below) |
| 5 Room | `SetpointMPC` (`plane3d/oracle_hold.py`), on the shared estimator, through `plane3d/oracle.py`'s `observation_only_mpc`. Probe: 2.97 % [2.86, 3.09] energy-corrected, 28 episodes, no trip. | Built, tested |
| 6 Checks | The conformance suite and the shared check files on the task; the trip bound with the ground as its one trip. | Run on the record's commit |
| 7 Speed | 256 episodes in 12 s on two cores (probe), well under 1 s an episode. | Measured |
| 8 Card | `docs/cards/plane3d_racetrack.json` from the draft, generated with the record. | Generated |
| 9 Freeze | `scripts/freeze_v1.py plane3d_racetrack` on the record's clean commit. | Frozen as `TargetGym/plane3d_racetrack-v1` at 39bdd157, 2026-12-07 |

## Prices

| Term | Price | Source |
|---|---|---|
| fuel | the unit, kg | A320 fuel law (Hammami 2021, eq. 2.1 and 2.2) |
| end energy | fuel per N s over TAS, about 1.15e-7 kg/J at 120 m/s and 5 000 m | derived from the same law |
| level band, 100 ft | (excess / 100 ft)^2 kg a second | width [ACS IR.III.B.S4]; price ours |
| path band, 0.75 NM | (excess / 0.75 NM)^2 kg a second | width 3/4 of the CDI [ACS, AIM]; price ours |
| track band, 10 deg | (excess / 10 deg)^2 kg a second | width [ACS]; price ours |
| over the holding cap | (excess / 10 kt)^2 kg a second | cap [AIM 5-3-8, IFH ch. 10], width AIM 4-4-12; price ours |
| the ground | 1 h at `failure_cost` | ours, provisional; never reached at FL100 to FL260 |

The band and cap prices are not trade-offs a source could price: a deviation is
an ATC matter, not a fuel cost. They act as limits. A squared charge starts
flat at the band's edge, so a policy sits past an edge only as far as its
marginal saving pays: 6 to 13 m past the path band, if widening saves the 1 to
2 % of the fuel a kilometre that turns 300 m wider showed. Height is charged at
the energy price besides, so leaving the level band buys nothing. The ask: the
owner accepts the band prices as ours, as on cstr's band (2026-11-29).

## Hidden plants

`transfer/catalogues/plane3d_racetrack.py`, its magnitudes from sources where a
search found any (every page fetched twice):

- **Sourced:** altimeter bias 80 ft (FAA AC 91-85B A.5.2.1, 14 CFR 91 App. G);
  airspeed bias 3 % (14 CFR 25.1323(c)); GPS noise 3.3 m (GPS SPS PS 2020,
  Table 3.8-3); bank-demand rate 90 deg in 6 s (A320 FCOM's 15 deg/s, quoted by
  NTSB DCA19LA134); passenger mass +1.1 % (EASA 2009 survey); airframe
  drag +0.65 % as zero-lift drag +1.3 % (Boeing, ICAO 2002); empty-mass growth
  +0.57 % on test plants (same).
- **Weak:** static-port delay 2 s (a 1994 patent's lag can; NASA's YF-12A);
  attitude bias 0.05 deg (a special-missions IRS; no A320 figure).
- **Unsourced, for the owner:** airspeed drift, a knot in 20 min; the pitch
  demand's dead band, 1 % (FAA treats freeplay only qualitatively).
- **Dropped:** a slower engine. The design engine already takes the
  certification's 5 s from flight idle to 95 % thrust [14 CFR 33.73(b)].

Probe gaps (first draft of the magnitudes): the expert's worst plant +1.6 % at
level 3; the MPC kept 5.4 to 6.2 % (as scored) on dev plant 0. They are run
again on the sourced catalogue with the record.

## Record plan

All of it through labd on bob (`project = "targetgym"`, level P2, ids
`tg-racetrack-*`, `max_hours` 2 to 3 times the estimate), on Python 3.14.10 and
JAX 0.11.2, from one clean commit of `int/amendment3` after PRs 239 and 251 and
this build have landed.

| Step | Jobs | Estimate | max_hours |
|---|---|---|---|
| Freeze the reference | `tg-racetrack-reference`, 1 CPU | minutes | 0.5 |
| Gate: census on the new score, 16 x 256 RQMC a scenario | `tg-racetrack-census`, 2 CPUs, 8 GB | 1 h on an idle lane | 3 |
| Gate: canary, nothing and expert on seeds 200 to 209, two stacks | `tg-racetrack-canary-{stack}`, 2 CPUs | 10 min | 0.5 |
| Gate: the MPC on seed 200, every scenario | `tg-racetrack-mpc-{scenario}-200`, 2 CPUs, 4 GB | 25 min | 1.25 |
| Nothing and expert, seeds 200 to 209 | `tg-racetrack-lines`, 2 CPUs | 15 min | 0.75 |
| MPC, seeds 201 to 203 (200 from the gate) | 21 jobs, `--episodes`, 2 CPUs, 4 GB | 25 min each, about 1.5 h on 10 cores | 1.25 |
| PPO and SAC, 30 runs each | `tg-racetrack-ppo`, `-sac`, GPU 3 | 0.5 h and 2 h (pH's 27 s and 825 s, scaled by the window) | 6 |
| Assemble, card, checks | `tg-racetrack-assemble`, `lab run` for the checks | minutes | 0.5 |

The MPC line is 28 episodes, 7 to 12 core-hours. Its 1 s solves were 7 to
15 s on loaded smithers and flanders.

## The v1 record (2026-12-07)

Recorded through labd on bob at cbd76288 (`plane3d_racetrack-v10`; plant
6329362e1aa9a1fa, scoring 65398b8a55d4d0f7, reference 108055ac8753d9bf), after
the noise floor (2.8e-4) was committed. The gate passed first: the census with no
trip in 7 x 4096 episodes, and the canary's worst gap 1.1e-6 (nothing) and 3.1e-4
(expert) between Python 3.13 and 3.14, with the same trips.

| Line | J (kg a second) | Saving | Interval | Trips |
|---|---|---|---|---|
| Nothing | 4673 | -719159 % | | 0 |
| Expert | 0.6497 | 0 | | 0 |
| MPC, seeds 200 to 203 | 0.6267 | +2.95 % | [+2.66 %, +3.24 %] | 0 |
| PPO, 30 runs | 2.03e5 | far below | | 573 |
| SAC, 30 runs | 2.17e4 | far below | | 65 |

By scenario the MPC saves 3.45 % (normal), 3.27 % (calm), 3.56 % (worst zone),
2.66 % (30 kt), 2.30 % (high hold, 50 kt), 0.78 % (low hold, 50 kt) and 0.51 %
(design wind, low hold). The probe's 2.97 % holds. PPO and SAC ran on CPU, 8
cores through labd, since GPU 3 took none of ours that day; they trip the
plant on every scenario, which the record reports and the protocol does not
count against the task.

## Owner's picks of 2026-12-06

- The unsourced figures are accepted, noted on the card (`unsourced_accepted`).
- On hidden plants the bands read indicated altitude and speed, and the fuel
  the true state (agreed with the aircraft session, one writer per file).
- Item 5 is not amended: the transfer gap is reported, not counted.
- The end-energy charge goes into PR 251's branch; `charter.FLAGSHIP` and
  `EXPERT_REFERENCE` are edited on this branch and land with PRs 239 and 251
  after the 0.8.0 tag. Until the reference is frozen, the record written and
  the generated pages regenerated, 13 tests read red here: 9 in
  `tests/test_flagship.py` (the task's status on its page, the README's table,
  the results page and chart, the stale lists, the recorder's default),
  `test_reference.py::test_every_scored_task_ships_a_frozen_reference` and
  `test_current_rows.py`'s scored-page check.

## What touches shared files

- `registry.py` (the racetrack entry's `evaluation`), `charter.py` (`FLAGSHIP`,
  `EXPERT_REFERENCE`): shared, through the pilot.
- `plane3d/hold.py`, `scenarios.py`, `env_jax.py`, `oracle.py`,
  `oracle_hold.py`: the plane3d package. Every 3D task's stamp moves with it;
  only the racetrack's score changes.
- The end-energy charge belongs in PR 251's branch, so the aircraft family
  session re-records every aircraft task once, after it lands.
