# patrol: hidden plants

A hidden plant of `patrol` is the design model with the errors below drawn in: `transfer.make_plant("patrol", split, index, level)` builds one, and `transfer.catalogue("patrol")` returns these entries. Level 0 is the design model. At levels 1 to 3 each plant draws every value once, up to the level's bound: a bound marked ± takes either sign, the others are one-sided. Entries marked test only are a class the dev plants never show.

Each magnitude was set from its source before any controller ran on it. A source that grades an error gives the three levels; a source that gives one figure sets level 3, with levels 1 and 2 at one and two thirds of it. Bracketed tags are the sources of `patrol/REALITY.md` and `patrol/PHYSICS.md`. Entries marked "ours" have no source yet and are set on the rationale given.

The wingman's instruments and controls are the patrol family's (the same block as `wake_surf`'s and `formation`'s). The lead reaches it over ADS-B, so every channel that carries the lead ages together: at a 1 s step the datalink's age is 0 or 1 step, and level 1 (0.37 s) rounds to none. Test plants also see the lead through a camera, `patrol_range_bearing`'s sensor: the owner made that task patrol's camera class (2026-12-05).

## The documented deviation

The design model leaves the lead's wake on the lead's track (patrol/PHYSICS.md, the wake: it leaves out "the gust carrying the pair"), since 3 to 5 spans back it is under a second old. A real wake moves with the air the lead left it in, as `wake_surf` flies it (Taylor's frozen field). Here a share `wake_carried` of that drift is drawn in, the whole of it at level 3. At this distance the wake moves a few tenths of a metre: a small error, kept because the physics is real and named.

## Entries

| Entry | Kind | What it changes | Level 1 | Level 2 | Level 3 | Unit | Splits | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `rel_gps_bias_back` | generic | Bias on the offset behind the slot (obs 10) | ±0.3048 | ±0.6096 | ±0.9144 | m | dev, test | NASA Tech Briefs, Autonomous Formation Flight (Feb 2004): AFF's relative position carried up to 3 ft of GPS error |
| `rel_gps_bias_right` | generic | Bias on the offset across (obs 11) | ±0.3048 | ±0.6096 | ±0.9144 | m | dev, test | NASA Tech Briefs, Autonomous Formation Flight (Feb 2004): AFF's relative position carried up to 3 ft of GPS error |
| `rel_gps_bias_up` | generic | Bias on the offset in height (obs 12) | ±0.3048 | ±0.6096 | ±0.9144 | m | dev, test | NASA Tech Briefs, Autonomous Formation Flight (Feb 2004): AFF's relative position carried up to 3 ft of GPS error |
| `relative_heading_bias` | generic | Bias on the relative heading (obs 19) | ±0.002909 | ±0.005818 | ±0.008727 | rad | dev, test | ours: an attitude reference half a degree off at level 3 (as the racetrack catalogue) |
| `pitch_attitude_bias` | generic | Bias on the pitch attitude (obs 4) | ±0.002909 | ±0.005818 | ±0.008727 | rad | dev, test | ours: an attitude reference half a degree off at level 3 (as the racetrack catalogue) |
| `bank_attitude_bias` | generic | Bias on the bank (obs 6) | ±0.002909 | ±0.005818 | ±0.008727 | rad | dev, test | ours: an attitude reference half a degree off at level 3 (as the racetrack catalogue) |
| `altimeter_bias` | generic | Bias on the altimeter (obs 2) | ±8.128 | ±16.26 | ±24.38 | m | dev, test | ICAO Doc 9574, 4.2, and FAA AC 91-85B: an RVSM group's mean altimetry system error at most 80 ft |
| `throttle_lag` | generic | Extra lag on the throttle | 0.6667 | 1.333 | 2 | s | dev, test | ours: the engine answering up to 2 s slower than the design engine (as the racetrack catalogue) |
| `bank_demand_lag` | generic | Extra lag on the bank demand | 0.3333 | 0.6667 | 1 | s | dev, test | ours: the autopilot's bank channel answering up to 1 s slower (servo, age) |
| `datalink_delay_10` | generic | Extra delay on the offset behind the slot (obs 10) | 0.3667 | 0.7333 | 1.1 | s | dev, test | 14 CFR 91.227(e): position no later than 2.0 s after measurement, at most 0.6 s of it uncompensated; plus up to 0.5 s between ADS-B's 2 Hz messages [patrol/REALITY.md N1 III.B]: 1.1 s at level 3 |
| `datalink_delay_11` | generic | Extra delay on the offset across (obs 11) | 0.3667 | 0.7333 | 1.1 | s | dev, test | 14 CFR 91.227(e): position no later than 2.0 s after measurement, at most 0.6 s of it uncompensated; plus up to 0.5 s between ADS-B's 2 Hz messages [patrol/REALITY.md N1 III.B]: 1.1 s at level 3 |
| `datalink_delay_12` | generic | Extra delay on the offset in height (obs 12) | 0.3667 | 0.7333 | 1.1 | s | dev, test | 14 CFR 91.227(e): position no later than 2.0 s after measurement, at most 0.6 s of it uncompensated; plus up to 0.5 s between ADS-B's 2 Hz messages [patrol/REALITY.md N1 III.B]: 1.1 s at level 3 |
| `datalink_delay_13` | generic | Extra delay on the relative speed back (obs 13) | 0.3667 | 0.7333 | 1.1 | s | dev, test | 14 CFR 91.227(e): position no later than 2.0 s after measurement, at most 0.6 s of it uncompensated; plus up to 0.5 s between ADS-B's 2 Hz messages [patrol/REALITY.md N1 III.B]: 1.1 s at level 3 |
| `datalink_delay_14` | generic | Extra delay on the relative speed across (obs 14) | 0.3667 | 0.7333 | 1.1 | s | dev, test | 14 CFR 91.227(e): position no later than 2.0 s after measurement, at most 0.6 s of it uncompensated; plus up to 0.5 s between ADS-B's 2 Hz messages [patrol/REALITY.md N1 III.B]: 1.1 s at level 3 |
| `datalink_delay_15` | generic | Extra delay on the relative climb rate (obs 15) | 0.3667 | 0.7333 | 1.1 | s | dev, test | 14 CFR 91.227(e): position no later than 2.0 s after measurement, at most 0.6 s of it uncompensated; plus up to 0.5 s between ADS-B's 2 Hz messages [patrol/REALITY.md N1 III.B]: 1.1 s at level 3 |
| `datalink_delay_19` | generic | Extra delay on the relative heading (obs 19) | 0.3667 | 0.7333 | 1.1 | s | dev, test | 14 CFR 91.227(e): position no later than 2.0 s after measurement, at most 0.6 s of it uncompensated; plus up to 0.5 s between ADS-B's 2 Hz messages [patrol/REALITY.md N1 III.B]: 1.1 s at level 3 |
| `datalink_delay_20` | generic | Extra delay on the lead's speed (obs 20) | 0.3667 | 0.7333 | 1.1 | s | dev, test | 14 CFR 91.227(e): position no later than 2.0 s after measurement, at most 0.6 s of it uncompensated; plus up to 0.5 s between ADS-B's 2 Hz messages [patrol/REALITY.md N1 III.B]: 1.1 s at level 3 |
| `camera_range_bias` | generic | Bias on the offset behind the slot (obs 10) | ±0.4 | ±0.8 | ±1.2 | m | test only | ours: the lead seen by a camera, patrol_range_bearing's sensor (owner, 2026-12-05): 2 % of a 60 m range at level 3, a size or stereo range |
| `camera_boresight_right` | generic | Bias on the offset across (obs 11) | ±0.1745 | ±0.3491 | ±0.5236 | m | test only | ours: the lead seen by a camera, patrol_range_bearing's sensor (owner, 2026-12-05): a boresight half a degree off at 60 m at level 3 |
| `camera_boresight_up` | generic | Bias on the offset in height (obs 12) | ±0.1745 | ±0.3491 | ±0.5236 | m | test only | ours: the lead seen by a camera, patrol_range_bearing's sensor (owner, 2026-12-05): a boresight half a degree off at 60 m at level 3 |
| `wake_carried` | deviation | Shift of `wake_carried` | 0.3333 | 0.6667 | 1 | share | dev, test | PHYSICS.md, the wake: the model leaves out the gust carrying the pair; level 3 carries it whole, Taylor's frozen field as wake_surf flies it |
| `pitch_demand_dead_band` | generic | Dead band on the pitch demand | 0.003333 | 0.006667 | 0.01 | of span | test only | ours: 1 % of the pitch demand's span of play between the command and the elevator's servo loop (as the racetrack catalogue) |

## Left out, and why

The lead's own instruments (the lead is scripted and reaches the wingman only over the datalink); the slot, the heading tolerance and the route (the job's definition, which the score fixes); a camera's image age on test plants (the datalink's delay already ages those channels, and a channel takes one delay).

## What the record shows

The shipped expert passes both gates on the level 1 dev plants: no plant trips, and no null policy beats it at the median plant (`data/transfer/patrol.json`). At levels 2 and 3 it trips on the plants whose datalink delay rounds to one step: from 0.5 s on, a 1 s old lead. On those plants a quarter to a half of the episodes trip; on the others at most 4 %. Removing the delays alone takes the tripping dev plants to no trip, and the delays alone trip 39 % of episodes. The expert flies the lead's reported position as current. The same reports carry the relative velocity, so a policy can project the position over the delay: that is room a transfer-aware policy has here.
