# patrol_range_bearing: hidden plants

A hidden plant of `patrol_range_bearing` is the design model with the errors below drawn in: `transfer.make_plant("patrol_range_bearing", split, index, level)` builds one, and `transfer.catalogue("patrol_range_bearing")` returns these entries. Level 0 is the design model. At levels 1 to 3 each plant draws every value once, up to the level's bound: a bound marked ± takes either sign, the others are one-sided. Entries marked test only are a class the dev plants never show.

Each magnitude was set from its source before any controller ran on it. A source that grades an error gives the three levels; a source that gives one figure sets level 3, with levels 1 and 2 at one and two thirds of it. Bracketed tags are the sources of `patrol/REALITY.md` and `patrol/PHYSICS.md`. Entries marked unsourced have no published source; the owner accepted each one (2026-12-08).

This wingman reads the lead as ADS-B In does (the owner, 2026-12-08): range, azimuth and elevation, worked out from the lead's position reports and its own fix, and the lead's broadcast velocity. So the family's relative-position error and datalink age reach those channels: the relative GPS error as a range bias and, over the slot's nearest range (38 m), as a bearing bias; the datalink's age on every report together. At a 1 s step that age is 0 or 1 step, and level 1 (0.37 s) rounds to none. Its own instruments and controls are the patrol family's. The test-only class is play in the pitch demand.

## The documented deviation

The design model leaves the lead's wake on the lead's track (patrol/PHYSICS.md, the wake: it leaves out "the gust carrying the pair"), since 3 to 5 spans back it is under a second old. A real wake moves with the air the lead left it in, as `wake_surf` flies it (Taylor's frozen field). Here a share `wake_carried` of that drift is drawn in, the whole of it at level 3. At this distance the wake moves a few tenths of a metre: a small error, kept because the physics is real and named.

## Entries

| Entry | Kind | What it changes | Level 1 | Level 2 | Level 3 | Unit | Splits | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `range_bias_10` | generic | Bias on the range (obs 10) | ±0.3048 | ±0.6096 | ±0.9144 | m | dev, test | NASA Tech Briefs, Autonomous Formation Flight (Feb 2004): AFF's relative position carried up to 3 ft of GPS error |
| `range_bias_19` | generic | Bias on the range, tracked (obs 19) | ±0.3048 | ±0.6096 | ±0.9144 | m | dev, test | the same range read again as the tracked value (one instrument) |
| `azimuth_bias` | generic | Bias on the azimuth (obs 11) | ±0.008018 | ±0.01604 | ±0.02405 | rad | dev, test | NASA Tech Briefs, Autonomous Formation Flight (Feb 2004): AFF's relative position carried up to 3 ft of GPS error: 3 ft across the line of sight at the slot's nearest range, 38 m |
| `elevation_bias` | generic | Bias on the elevation (obs 12) | ±0.008018 | ±0.01604 | ±0.02405 | rad | dev, test | NASA Tech Briefs, Autonomous Formation Flight (Feb 2004): AFF's relative position carried up to 3 ft of GPS error: 3 ft across the line of sight at the slot's nearest range, 38 m |
| `datalink_delay_10` | generic | Extra delay on the range (obs 10) | 0.3667 | 0.7333 | 1.1 | s | dev, test | 14 CFR 91.227(e): position no later than 2.0 s after measurement, at most 0.6 s of it uncompensated; plus up to 0.5 s between ADS-B's 2 Hz messages [patrol/REALITY.md N1 III.B]: 1.1 s at level 3 |
| `datalink_delay_11` | generic | Extra delay on the azimuth (obs 11) | 0.3667 | 0.7333 | 1.1 | s | dev, test | 14 CFR 91.227(e): position no later than 2.0 s after measurement, at most 0.6 s of it uncompensated; plus up to 0.5 s between ADS-B's 2 Hz messages [patrol/REALITY.md N1 III.B]: 1.1 s at level 3 |
| `datalink_delay_12` | generic | Extra delay on the elevation (obs 12) | 0.3667 | 0.7333 | 1.1 | s | dev, test | 14 CFR 91.227(e): position no later than 2.0 s after measurement, at most 0.6 s of it uncompensated; plus up to 0.5 s between ADS-B's 2 Hz messages [patrol/REALITY.md N1 III.B]: 1.1 s at level 3 |
| `datalink_delay_19` | generic | Extra delay on the range, tracked (obs 19) | 0.3667 | 0.7333 | 1.1 | s | dev, test | 14 CFR 91.227(e): position no later than 2.0 s after measurement, at most 0.6 s of it uncompensated; plus up to 0.5 s between ADS-B's 2 Hz messages [patrol/REALITY.md N1 III.B]: 1.1 s at level 3 |
| `datalink_delay_21` | generic | Extra delay on the lead's velocity x (obs 21) | 0.3667 | 0.7333 | 1.1 | s | dev, test | 14 CFR 91.227(e): position no later than 2.0 s after measurement, at most 0.6 s of it uncompensated; plus up to 0.5 s between ADS-B's 2 Hz messages [patrol/REALITY.md N1 III.B]: 1.1 s at level 3 |
| `datalink_delay_22` | generic | Extra delay on the lead's velocity y (obs 22) | 0.3667 | 0.7333 | 1.1 | s | dev, test | 14 CFR 91.227(e): position no later than 2.0 s after measurement, at most 0.6 s of it uncompensated; plus up to 0.5 s between ADS-B's 2 Hz messages [patrol/REALITY.md N1 III.B]: 1.1 s at level 3 |
| `datalink_delay_23` | generic | Extra delay on the lead's climb rate (obs 23) | 0.3667 | 0.7333 | 1.1 | s | dev, test | 14 CFR 91.227(e): position no later than 2.0 s after measurement, at most 0.6 s of it uncompensated; plus up to 0.5 s between ADS-B's 2 Hz messages [patrol/REALITY.md N1 III.B]: 1.1 s at level 3 |
| `pitch_attitude_bias` | generic | Bias on the pitch attitude (obs 4) | ±0.002909 | ±0.005818 | ±0.008727 | rad | dev, test | unsourced, accepted by the owner (2026-12-08): an attitude reference half a degree off at level 3 (as the racetrack catalogue) |
| `bank_attitude_bias` | generic | Bias on the bank (obs 6) | ±0.002909 | ±0.005818 | ±0.008727 | rad | dev, test | unsourced, accepted by the owner (2026-12-08): an attitude reference half a degree off at level 3 (as the racetrack catalogue) |
| `altimeter_bias` | generic | Bias on the altimeter (obs 2) | ±8.128 | ±16.26 | ±24.38 | m | dev, test | ICAO Doc 9574, 4.2, and FAA AC 91-85B: an RVSM group's mean altimetry system error at most 80 ft |
| `throttle_lag` | generic | Extra lag on the throttle | 0.6667 | 1.333 | 2 | s | dev, test | unsourced, accepted by the owner (2026-12-08): the engine answering up to 2 s slower than the design engine (as the racetrack catalogue) |
| `bank_demand_lag` | generic | Extra lag on the bank demand | 0.3333 | 0.6667 | 1 | s | dev, test | unsourced, accepted by the owner (2026-12-08): the autopilot's bank channel answering up to 1 s slower (servo, age) |
| `wake_carried` | deviation | Shift of `wake_carried` | 0.3333 | 0.6667 | 1 | share | dev, test | PHYSICS.md, the wake: the model leaves out the gust carrying the pair; Taylor's frozen field as wake_surf flies it; unsourced, accepted by the owner (2026-12-08): level 3 carries it whole |
| `pitch_demand_dead_band` | generic | Dead band on the pitch demand | 0.003333 | 0.006667 | 0.01 | of span | test only | unsourced, accepted by the owner (2026-12-08): 1 % of the pitch demand's span of play between the command and the elevator's servo loop (as the racetrack catalogue) |

<!-- transfer record: generated by `python scripts/record_transfer.py pages` from data/transfer/patrol_range_bearing.json; edit the record, not this section -->
## Record figures

`data/transfer/patrol_range_bearing.json` (commit `c497ea4c`) holds the reference's certified value on the design model and on every plant, eight per split and level: method `auto` (`certified.AUTO`'s pick for each scenario), 256 episodes a scenario, 8 replicates where the pick is RQMC. On the design model the reference costs 3.934 ± 0.16 a step. A gap is a plant's cost less the design model's on the same random numbers, as a share of that design value; the worst plant is the worst of the eight.

### The catalogue

Dev plants carry instrument, actuator and dynamics errors; test plants carry the same classes, with entries dev never shows. 12 of 18 entries rest on a published figure for this case; ours (a judgment, no figure found): `pitch_attitude_bias`, `bank_attitude_bias`, `throttle_lag`, `bank_demand_lag`, `wake_carried` and `pitch_demand_dead_band`. Delays run in whole control steps, rounded; their bounds at levels 1, 2 and 3: `datalink_delay_10` 0, 1, 1 steps; `datalink_delay_11` 0, 1, 1 steps; `datalink_delay_12` 0, 1, 1 steps; `datalink_delay_19` 0, 1, 1 steps; `datalink_delay_21` 0, 1, 1 steps; `datalink_delay_22` 0, 1, 1 steps; `datalink_delay_23` 0, 1, 1 steps.

### The reference on the plants

| Split | Level | Median gap | Worst plant's gap | Worst trip rate | Plants that trip |
| --- | --- | --- | --- | --- | --- |
| dev | 1 | +10.7 % | +19.4 % | none | none |
| dev | 2 | +4 079 615 % | +50 312 461 % | 13 % on plant 6 in `normal` | 7 of 8, in 0.78 to 13 % of episodes |
| dev | 3 | +18 358 084 % | +142 781 111 % | 36 % on plant 3 in `normal` | 8 of 8, in 0.39 to 36 % of episodes |
| test | 1 | +10.7 % | +36.8 % | none | none |
| test | 2 | +2 719 680 % | +17 677 660 % | 5.1 % on plant 1 in `normal` | 5 of 8, in 0.39 to 5.1 % of episodes |
| test | 3 | +31 956 091 % | +137 345 588 % | 34 % on plant 7 in `normal` | 8 of 8, in 2.3 to 34 % of episodes |

Test-split figures are exploratory until the confirmation on a fresh test seed ([the track page](../transfer-track.md#the-test-results-are-exploratory-for-now)).

The gates, on the level 1 dev plants, reported and never tuned: the reference trips on 0.00 % of episodes on its worst plant, against 1 in 30 allowed (passes); null policies that beat it at the median plant: none (passes).

Lines in the record: `nothing`, `null: constant 0.0`, `null: constant 0.5`, `null: constant 1.0`, `null: table`, `reference`. Run on the level 1 dev plants only: `nothing`, `null: constant 0.0`, `null: constant 0.5`, `null: constant 1.0`, `null: table`.

The record is stale: `env`, `expert`, `mpc`, `operators`, `reference` changed since it was run (`transfer.report.stale`), so these figures wait for a re-record.
<!-- /transfer record -->

## Left out, and why

The lead's attitude (the observation does not carry it); the slot and the route (the job's definition, which the score fixes).

## What the record shows

The shipped expert passes both gates on the level 1 dev plants: no plant trips, and no null policy beats it at the median plant (`data/transfer/patrol_range_bearing.json`). At levels 2 and 3 it trips, mostly where two errors meet: a datalink age that rounds to one step (0.5 s or more) and a slow engine (a throttle lag of 1.5 to 2 s at level 3). The three plants that trip most pair both. In an ablation on them (128 episodes a plant) they trip on 28 to 38 % of episodes; taking out the datalink delays alone brings them to 2 to 6 %, and taking out the actuator lags (throttle and bank demand) to 0 to 1 %; the range, bearing, attitude and altimeter biases and the carried wake change little. In the record, a plant with only one of the two trips on at most 6 % of episodes, and one with a step's age and a throttle lag past 1 s together on 9 to 35 %. The expert holds its slot on reports a second old, or on a slower engine, but not on both.

The record was run again on 2026-12-15, after the attitude loop's pitch integral gain was re-tuned to 0.0318 and the reference re-frozen with the same law (patrol_range_bearing-v7 re-stamped in place). The design value moves from 3.949 to 3.934 a step, within a tenth of its standard error; the level 1 median gaps move by 0.04 at most and the worst test plant's from 1.645 to 1.447. A plant's trip rate moves by 1.2 points at most, both gates still pass, and the figures above hold on the new record.
