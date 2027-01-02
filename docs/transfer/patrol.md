# patrol: hidden plants

A hidden plant of `patrol` is the design model with the errors below drawn in: `transfer.make_plant("patrol", split, index, level)` builds one, and `transfer.catalogue("patrol")` returns these entries. Level 0 is the design model. At levels 1 to 3 each plant draws every value once, up to the level's bound: a bound marked ± takes either sign, the others are one-sided. Entries marked test only are a class the dev plants never show.

Each magnitude was set from its source before any controller ran on it. A source that grades an error gives the three levels; a source that gives one figure sets level 3, with levels 1 and 2 at one and two thirds of it. Bracketed tags are the sources of `patrol/REALITY.md` and `patrol/PHYSICS.md`. Entries marked unsourced have no published source; the owner accepted each one (2026-12-08).

The wingman's instruments and controls are the patrol family's (the same block as `wake_surf`'s and `formation`'s). The lead reaches it over ADS-B, so every channel that carries the lead ages together: at a 1 s step the datalink's age is 0 or 1 step, and level 1 (0.37 s) rounds to none. The test-only class is play in the pitch demand.

## The documented deviation

The design model leaves the lead's wake on the lead's track (patrol/PHYSICS.md, the wake: it leaves out "the gust carrying the pair"), since 3 to 5 spans back it is under a second old. A real wake moves with the air the lead left it in, as `wake_surf` flies it (Taylor's frozen field). Here a share `wake_carried` of that drift is drawn in, the whole of it at level 3. At this distance the wake moves a few tenths of a metre: a small error, kept because the physics is real and named.

## Entries

| Entry | Kind | What it changes | Level 1 | Level 2 | Level 3 | Unit | Splits | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `rel_gps_bias_back` | generic | Bias on the offset behind the slot (obs 10) | ±0.3048 | ±0.6096 | ±0.9144 | m | dev, test | NASA Tech Briefs, Autonomous Formation Flight (Feb 2004): AFF's relative position carried up to 3 ft of GPS error |
| `rel_gps_bias_right` | generic | Bias on the offset across (obs 11) | ±0.3048 | ±0.6096 | ±0.9144 | m | dev, test | NASA Tech Briefs, Autonomous Formation Flight (Feb 2004): AFF's relative position carried up to 3 ft of GPS error |
| `rel_gps_bias_up` | generic | Bias on the offset in height (obs 12) | ±0.3048 | ±0.6096 | ±0.9144 | m | dev, test | NASA Tech Briefs, Autonomous Formation Flight (Feb 2004): AFF's relative position carried up to 3 ft of GPS error |
| `relative_heading_bias` | generic | Bias on the relative heading (obs 19) | ±0.002909 | ±0.005818 | ±0.008727 | rad | dev, test | unsourced, accepted by the owner (2026-12-08): an attitude reference half a degree off at level 3 (as the racetrack catalogue) |
| `pitch_attitude_bias` | generic | Bias on the pitch attitude (obs 4) | ±0.002909 | ±0.005818 | ±0.008727 | rad | dev, test | unsourced, accepted by the owner (2026-12-08): an attitude reference half a degree off at level 3 (as the racetrack catalogue) |
| `bank_attitude_bias` | generic | Bias on the bank (obs 6) | ±0.002909 | ±0.005818 | ±0.008727 | rad | dev, test | unsourced, accepted by the owner (2026-12-08): an attitude reference half a degree off at level 3 (as the racetrack catalogue) |
| `altimeter_bias` | generic | Bias on the altimeter (obs 2) | ±8.128 | ±16.26 | ±24.38 | m | dev, test | ICAO Doc 9574, 4.2, and FAA AC 91-85B: an RVSM group's mean altimetry system error at most 80 ft |
| `throttle_lag` | generic | Extra lag on the throttle | 0.6667 | 1.333 | 2 | s | dev, test | unsourced, accepted by the owner (2026-12-08): the engine answering up to 2 s slower than the design engine (as the racetrack catalogue) |
| `bank_demand_lag` | generic | Extra lag on the bank demand | 0.3333 | 0.6667 | 1 | s | dev, test | unsourced, accepted by the owner (2026-12-08): the autopilot's bank channel answering up to 1 s slower (servo, age) |
| `datalink_delay_10` | generic | Extra delay on the offset behind the slot (obs 10) | 0.3667 | 0.7333 | 1.1 | s | dev, test | 14 CFR 91.227(e): position no later than 2.0 s after measurement, at most 0.6 s of it uncompensated; plus up to 0.5 s between ADS-B's 2 Hz messages [patrol/REALITY.md N1 III.B]: 1.1 s at level 3 |
| `datalink_delay_11` | generic | Extra delay on the offset across (obs 11) | 0.3667 | 0.7333 | 1.1 | s | dev, test | 14 CFR 91.227(e): position no later than 2.0 s after measurement, at most 0.6 s of it uncompensated; plus up to 0.5 s between ADS-B's 2 Hz messages [patrol/REALITY.md N1 III.B]: 1.1 s at level 3 |
| `datalink_delay_12` | generic | Extra delay on the offset in height (obs 12) | 0.3667 | 0.7333 | 1.1 | s | dev, test | 14 CFR 91.227(e): position no later than 2.0 s after measurement, at most 0.6 s of it uncompensated; plus up to 0.5 s between ADS-B's 2 Hz messages [patrol/REALITY.md N1 III.B]: 1.1 s at level 3 |
| `datalink_delay_13` | generic | Extra delay on the relative speed back (obs 13) | 0.3667 | 0.7333 | 1.1 | s | dev, test | 14 CFR 91.227(e): position no later than 2.0 s after measurement, at most 0.6 s of it uncompensated; plus up to 0.5 s between ADS-B's 2 Hz messages [patrol/REALITY.md N1 III.B]: 1.1 s at level 3 |
| `datalink_delay_14` | generic | Extra delay on the relative speed across (obs 14) | 0.3667 | 0.7333 | 1.1 | s | dev, test | 14 CFR 91.227(e): position no later than 2.0 s after measurement, at most 0.6 s of it uncompensated; plus up to 0.5 s between ADS-B's 2 Hz messages [patrol/REALITY.md N1 III.B]: 1.1 s at level 3 |
| `datalink_delay_15` | generic | Extra delay on the relative climb rate (obs 15) | 0.3667 | 0.7333 | 1.1 | s | dev, test | 14 CFR 91.227(e): position no later than 2.0 s after measurement, at most 0.6 s of it uncompensated; plus up to 0.5 s between ADS-B's 2 Hz messages [patrol/REALITY.md N1 III.B]: 1.1 s at level 3 |
| `datalink_delay_19` | generic | Extra delay on the relative heading (obs 19) | 0.3667 | 0.7333 | 1.1 | s | dev, test | 14 CFR 91.227(e): position no later than 2.0 s after measurement, at most 0.6 s of it uncompensated; plus up to 0.5 s between ADS-B's 2 Hz messages [patrol/REALITY.md N1 III.B]: 1.1 s at level 3 |
| `datalink_delay_20` | generic | Extra delay on the lead's speed (obs 20) | 0.3667 | 0.7333 | 1.1 | s | dev, test | 14 CFR 91.227(e): position no later than 2.0 s after measurement, at most 0.6 s of it uncompensated; plus up to 0.5 s between ADS-B's 2 Hz messages [patrol/REALITY.md N1 III.B]: 1.1 s at level 3 |
| `wake_carried` | deviation | Shift of `wake_carried` | 0.3333 | 0.6667 | 1 | share | dev, test | PHYSICS.md, the wake: the model leaves out the gust carrying the pair; Taylor's frozen field as wake_surf flies it; unsourced, accepted by the owner (2026-12-08): level 3 carries it whole |
| `pitch_demand_dead_band` | generic | Dead band on the pitch demand | 0.003333 | 0.006667 | 0.01 | of span | test only | unsourced, accepted by the owner (2026-12-08): 1 % of the pitch demand's span of play between the command and the elevator's servo loop (as the racetrack catalogue) |

<!-- transfer record: generated by `python scripts/record_transfer.py pages` from data/transfer/patrol.json; edit the record, not this section -->
## Record figures

`data/transfer/patrol.json` (commit `c497ea4c`) holds the reference's certified value on the design model and on every plant, eight per split and level: method `auto` (`certified.AUTO`'s pick for each scenario), 256 episodes a scenario, 8 replicates where the pick is RQMC. On the design model the reference costs 2.279 ± 0.048 a step. A gap is a plant's cost less the design model's on the same random numbers, as a share of that design value; the worst plant is the worst of the eight.

### The catalogue

Dev plants carry instrument, actuator and dynamics errors; test plants carry the same classes, with entries dev never shows. 12 of 19 entries rest on a published figure for this case; ours (a judgment, no figure found): `relative_heading_bias`, `pitch_attitude_bias`, `bank_attitude_bias`, `throttle_lag`, `bank_demand_lag`, `wake_carried` and `pitch_demand_dead_band`. Delays run in whole control steps, rounded; their bounds at levels 1, 2 and 3: `datalink_delay_10` 0, 1, 1 steps; `datalink_delay_11` 0, 1, 1 steps; `datalink_delay_12` 0, 1, 1 steps; `datalink_delay_13` 0, 1, 1 steps; `datalink_delay_14` 0, 1, 1 steps; `datalink_delay_15` 0, 1, 1 steps; `datalink_delay_19` 0, 1, 1 steps; `datalink_delay_20` 0, 1, 1 steps.

### The reference on the plants

| Split | Level | Median gap | Worst plant's gap | Worst trip rate | Plants that trip |
| --- | --- | --- | --- | --- | --- |
| dev | 1 | +7.50 % | +35.0 % | none | none |
| dev | 2 | +7 042 457 % | +389 721 115 % | 48 % on plant 3 in `normal` | 5 of 8, in 0.39 to 48 % of episodes |
| dev | 3 | +155 175 167 % | +335 762 733 % | 42 % on plant 3 in `normal` | 6 of 8, in 2.3 to 42 % of episodes |
| test | 1 | +25.7 % | +45.4 % | none | none |
| test | 2 | +4 694 989 % | +363 907 206 % | 45 % on plant 7 in `normal` | 6 of 8, in 0.39 to 45 % of episodes |
| test | 3 | +29 345 632 % | +403 862 034 % | 41 % on plant 3 in `normal` | 7 of 8, in 2.0 to 41 % of episodes |

Test-split figures are exploratory until the confirmation on a fresh test seed ([the track page](../transfer-track.md#the-test-results-are-exploratory-for-now)).

The gates, on the level 1 dev plants, reported and never tuned: the reference trips on 0.00 % of episodes on its worst plant, against 1 in 30 allowed (passes); null policies that beat it at the median plant: none (passes).

Lines in the record: `nothing`, `null: constant 0.0`, `null: constant 0.5`, `null: constant 1.0`, `null: table`, `reference`. Run on the level 1 dev plants only: `nothing`, `null: constant 0.0`, `null: constant 0.5`, `null: constant 1.0`, `null: table`.

The record is stale: `env`, `expert`, `mpc`, `operators`, `reference` changed since it was run (`transfer.report.stale`), so these figures wait for a re-record.
<!-- /transfer record -->

## Left out, and why

The lead's own instruments (the lead is scripted and reaches the wingman only over the datalink); the slot, the heading tolerance and the route (the job's definition, which the score fixes).

## What the record shows

The shipped expert passes both gates on the level 1 dev plants: no plant trips, and no null policy beats it at the median plant (`data/transfer/patrol.json`). At levels 2 and 3 it trips on the plants whose datalink delay rounds to one step: from 0.5 s on, a 1 s old lead. On those plants a fifth to a half of the episodes trip; on the others at most 5 %. Removing the delays alone takes the tripping dev plants to no trip, and the delays alone trip 39 % of episodes. The expert flies the lead's reported position as current. The same reports carry the relative velocity, so a policy can project the position over the delay: that is room a transfer-aware policy has here.

The record was run again on 2026-12-15, after the attitude loop's pitch integral gain was re-tuned to 0.0318 and the reference re-frozen with the same law (patrol-v7 re-stamped in place). The design value moves from 2.280 to 2.279 a step, within a tenth of its standard error, the level 1 gaps by 0.006 at most, and a plant's trip rate by 3.9 points at most. Both gates still pass, and the figures above hold on the new record.
