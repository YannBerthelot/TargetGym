# patrol_range_bearing: hidden plants

A hidden plant of `patrol_range_bearing` is the design model with the errors below drawn in: `transfer.make_plant("patrol_range_bearing", split, index, level)` builds one, and `transfer.catalogue("patrol_range_bearing")` returns these entries. Level 0 is the design model. At levels 1 to 3 each plant draws every value once, up to the level's bound: a bound marked ± takes either sign, the others are one-sided. Entries marked test only are a class the dev plants never show.

Each magnitude was set from its source before any controller ran on it. A source that grades an error gives the three levels; a source that gives one figure sets level 3, with levels 1 and 2 at one and two thirds of it. Bracketed tags are the sources of `patrol/REALITY.md` and `patrol/PHYSICS.md`. Entries marked "ours" have no source yet and are set on the rationale given.

This wingman sees the lead by camera: range, azimuth and elevation, one image a step, and no datalink. Its own instruments and controls are the patrol family's. The camera's errors are all ours: no published accuracy for an air-to-air vision range was found.

## The documented deviation

The design model leaves the lead's wake on the lead's track (patrol/PHYSICS.md, the wake: it leaves out "the gust carrying the pair"), since 3 to 5 spans back it is under a second old. A real wake moves with the air the lead left it in, as `wake_surf` flies it (Taylor's frozen field). Here a share `wake_carried` of that drift is drawn in, the whole of it at level 3. At this distance the wake moves a few tenths of a metre: a small error, kept because the physics is real and named.

## Entries

| Entry | Kind | What it changes | Level 1 | Level 2 | Level 3 | Unit | Splits | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `range_bias_10` | generic | Bias on the range (obs 10) | ±0.4 | ±0.8 | ±1.2 | m | dev, test | ours: the lead seen by a camera: 2 % of the 60 m slot range at level 3, a size or stereo range |
| `range_bias_19` | generic | Bias on the range, tracked (obs 19) | ±0.4 | ±0.8 | ±1.2 | m | dev, test | the same range read again as the tracked value (one instrument) |
| `azimuth_bias` | generic | Bias on the azimuth (obs 11) | ±0.002909 | ±0.005818 | ±0.008727 | rad | dev, test | ours: the lead seen by a camera: a boresight half a degree off at level 3 |
| `elevation_bias` | generic | Bias on the elevation (obs 12) | ±0.002909 | ±0.005818 | ±0.008727 | rad | dev, test | ours: the lead seen by a camera: a boresight half a degree off at level 3 |
| `vision_delay_10` | generic | Extra delay on the range (obs 10) | 0.3333 | 0.6667 | 1 | s | dev, test | ours: the lead seen by a camera; image processing up to one 1 s step old at level 3 |
| `vision_delay_11` | generic | Extra delay on the azimuth (obs 11) | 0.3333 | 0.6667 | 1 | s | dev, test | ours: the lead seen by a camera; image processing up to one 1 s step old at level 3 |
| `vision_delay_12` | generic | Extra delay on the elevation (obs 12) | 0.3333 | 0.6667 | 1 | s | dev, test | ours: the lead seen by a camera; image processing up to one 1 s step old at level 3 |
| `vision_delay_19` | generic | Extra delay on the range, tracked (obs 19) | 0.3333 | 0.6667 | 1 | s | dev, test | ours: the lead seen by a camera; image processing up to one 1 s step old at level 3 |
| `pitch_attitude_bias` | generic | Bias on the pitch attitude (obs 4) | ±0.002909 | ±0.005818 | ±0.008727 | rad | dev, test | ours: an attitude reference half a degree off at level 3 (as the racetrack catalogue) |
| `bank_attitude_bias` | generic | Bias on the bank (obs 6) | ±0.002909 | ±0.005818 | ±0.008727 | rad | dev, test | ours: an attitude reference half a degree off at level 3 (as the racetrack catalogue) |
| `altimeter_bias` | generic | Bias on the altimeter (obs 2) | ±8.128 | ±16.26 | ±24.38 | m | dev, test | ICAO Doc 9574, 4.2, and FAA AC 91-85B: an RVSM group's mean altimetry system error at most 80 ft |
| `throttle_lag` | generic | Extra lag on the throttle | 0.6667 | 1.333 | 2 | s | dev, test | ours: the engine answering up to 2 s slower than the design engine (as the racetrack catalogue) |
| `bank_demand_lag` | generic | Extra lag on the bank demand | 0.3333 | 0.6667 | 1 | s | dev, test | ours: the autopilot's bank channel answering up to 1 s slower (servo, age) |
| `wake_carried` | deviation | Shift of `wake_carried` | 0.3333 | 0.6667 | 1 | share | dev, test | PHYSICS.md, the wake: the model leaves out the gust carrying the pair; level 3 carries it whole, Taylor's frozen field as wake_surf flies it |
| `pitch_demand_dead_band` | generic | Dead band on the pitch demand | 0.003333 | 0.006667 | 0.01 | of span | test only | ours: 1 % of the pitch demand's span of play between the command and the elevator's servo loop (as the racetrack catalogue) |

## Left out, and why

The relative GPS and the datalink (this wingman has neither); the slot and the route (the job's definition, which the score fixes).
