# plane_sine: hidden plants

A hidden plant of `plane_sine` is the design model with the errors below drawn in: `transfer.make_plant("plane_sine", split, index, level)` builds one, and `transfer.catalogue("plane_sine")` returns these entries. Level 0 is the design model. At levels 1 to 3 each plant draws every value once, up to the level's bound: a bound marked ± takes either sign, the others are one-sided. A range moves its field from the design value toward a point drawn in the sourced range: a third of the way at level 1, the whole way at level 3. Entries marked test only are a class the dev plants never show. Time is in seconds, the task's step.

plane_sine flies `plane`'s airframe with the same instruments and actuators, on its sinusoid between 3 000 and 8 000 m, so its catalogue is [plane's](plane.md). Only the airspeed bias moves: it is 3 % of plane_sine's own true airspeed, 196 m/s, the mean of 64 of its resets (172 to 219 m/s), where plane's is of its 231 m/s cruise. Each magnitude was set from its source before any controller ran on it. A source that gives one figure sets level 3, with levels 1 and 2 at one and two thirds of it. Two entries have no source and say so; the owner accepted them as they are (2026-12-07). The static port's lag has only a weak source, a lag can's 1 to 2 s: no airliner figure is public, since the certified limits sit in ARINC 706, SAE AS8002 and MIL-P-26292, which are not. The owner accepted it, noted as weak (2026-12-08).

Reference: shipped expert. The plants are measured with `plane_sine`'s shipped expert, frozen as its reference (`data/reference/plane_sine.json`, lens program, 2026-12-07). `plane_sine` is under review, not scored.

## The bands read the instruments

As on plane, the altitude and speed bands are read on what the altimeter and the airspeed indicator show, the true value plus the instrument's bias and drift, and the fuel on the true state (owner, 2026-12-06). The plant keeps plane_sine's own target and score. At level 0 its physics, observations and actions are the design model's bit for bit, and its reward is the design model's to within 2 float32 steps (2.4e-7).

## The documented deviation

The airframe's documented deviation is plane's: its polar has no lift-dependent drag rise above 33,000 ft (plane/PHYSICS.md, D5). plane_sine flies below 28,000 ft, under the band where it bites, and the hidden plants do not carry it.

## Entries

| Entry | Kind | What it changes | Level 1 | Level 2 | Level 3 | Unit | Splits | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `altimeter_bias` | generic | Bias on the height (obs 1) | ±8.128 | ±16.26 | ±24.38 | m | dev, test | FAA AC 91-85B, App. A, A.5.2.1: a group's mean altimetry system error 'should not exceed 80 ft' ([faa.gov](https://www.faa.gov/documentLibrary/media/Advisory_Circular/AC_91-85B.pdf)); 14 CFR 91 App. G: 'may not exceed 80 feet' |
| `static_port_delay` | generic | First-order response on the height (obs 1) | 0.6667 | 1.333 | 2 | s (time constant) | dev, test | US 5,349,347 (AlliedSignal, 1994): 'a one to two second delay in the static pressure measurement' from a lag can ([patents.google.com](https://patents.google.com/patent/US5349347A/en)); NASA TN D-7819: 'several seconds at high altitudes' (YF-12A); weak: no airliner figure; taken as a first-order response of up to 2 s, the lag can's |
| `airspeed_bias` | generic | Bias on the true airspeed (obs 10) | ±1.96 | ±3.92 | ±5.88 | m/s | dev, test | 14 CFR 25.1323(c): airspeed system error 'may not exceed three percent or five knots, whichever is greater' ([ecfr.gov](https://www.ecfr.gov/current/title-14/section-25.1323)); 3 % of plane_sine's flights's 196 m/s TAS |
| `airspeed_drift` | generic | Drift on the true airspeed (obs 10) | ±9.527e-05 | ±0.0001905 | ±0.0002858 | m/s per s | dev, test | UNSOURCED, ours: a pitot or total-temperature probe drifting a knot over the 30 min window (water in a line, a probe heater's cycling) |
| `pitch_attitude_bias` | generic | Bias on the pitch (obs 3) | ±0.0002909 | ±0.0005818 | ±0.0008727 | rad | dev, test | Honeywell Laseref VI (special missions): 'Attitude 0.05 degree 2 sigma' ([honeywellaerospace.com](https://www.honeywellaerospace.com/us/en/learn/products/sensors/laseref-vi-micro-inertial-reference-system-special-missions)); weak: a flight-inspection unit, no figure found for the A320's own IRS |
| `airframe_drag` | spread | `cd0` within 0.02 to 0.02026 | 1/3 of the way | 2/3 of the way | the range | - | dev, test | Boeing (D. Anderson), ICAO workshop 2002: 'Total Airframe Drag Deterioration ~ 0.65%' in service ([web.archive.org](https://web.archive.org/web/20220503184916/https://www.icao.int/Meetings/EnvironmentalWorkshops/Documents/2002-Workshop-OperationalMeasures-for-FuelEmissionsReduction/dave_anderson.pdf)); as zero-lift drag, about half the drag in cruise, 1.3 % |
| `pitch_demand_dead_band` | generic | Dead band on the pitch demand (action 1) | 0.003333 | 0.006667 | 0.01 | of span | test only | UNSOURCED, ours: 1 % of the pitch demand's span (0.3 deg) of play between the autopilot's command and the elevator; FAA AC 25.629-1C treats freeplay qualitatively, and no airliner figure was found |

<!-- transfer record: generated by `python scripts/record_transfer.py pages` from data/transfer/plane_sine.json; edit the record, not this section -->
## Record figures

`data/transfer/plane_sine.json` (commit `4e0e76ca`) holds the reference's certified value on the design model and on every plant, eight per split and level: method `auto` (`certified.AUTO`'s pick for each scenario), 256 episodes a scenario, 8 replicates where the pick is RQMC. On the design model the reference costs 58.61 ± 0.018 a step. A gap is a plant's cost less the design model's on the same random numbers, as a share of that design value; the worst plant is the worst of the eight.

### The catalogue

Dev plants carry instrument and dynamics errors; test plants add actuator errors, a class dev never shows. 3 of 7 entries rest on a published figure for this case; weak (a figure for a nearby case): `static_port_delay` and `pitch_attitude_bias`; ours (a judgment, no figure found): `airspeed_drift` and `pitch_demand_dead_band`.

### The reference on the plants

| Split | Level | Median gap | Worst plant's gap | Worst trip rate | Plants that trip |
| --- | --- | --- | --- | --- | --- |
| dev | 1 | +12.3 % | +28.8 % | none | none |
| dev | 2 | +30.6 % | +59.0 % | none | none |
| dev | 3 | +71.9 % | +189 % | none | none |
| test | 1 | +8.20 % | +30.6 % | none | none |
| test | 2 | +41.2 % | +71.1 % | none | none |
| test | 3 | +99.0 % | +158 % | none | none |

Test-split figures are exploratory until the confirmation on a fresh test seed ([the track page](../transfer-track.md#the-test-results-are-exploratory-for-now)).

The gates, on the level 1 dev plants, reported and never tuned: the reference trips on 0.00 % of episodes on its worst plant, against 1 in 30 allowed (passes); null policies that beat it at the median plant: none (passes).

Lines in the record: `nothing`, `null: constant 0.0`, `null: constant 0.5`, `null: constant 1.0`, `null: table`, `reference`. Run on the level 1 dev plants only: `nothing`, `null: constant 0.0`, `null: constant 0.5`, `null: constant 1.0`, `null: table`.

The record is stale: `catalogue`, `env`, `expert`, `mpc`, `operators`, `reference` changed since it was run (`transfer.report.stale`), so these figures wait for a re-record.
<!-- /transfer record -->

## Left out, and why

As on plane: a slower engine (the design engine already takes the certification's 5 s from flight idle to 95 % thrust, 14 CFR 33.73(b)); a mass spread (the airframe's mass is a scenario's to set); an altimeter drift (flight levels fly on the standard setting, so no QNH change reaches the reading).

## The record

`data/transfer/plane_sine.json` holds the reference's certified value on the design model and on every plant, eight per split and level, at 8 × 256 episodes each, on AUTO, which takes `rqmc` for plane_sine (`certified.AUTO`). plane_sine has no v1 record, so the record has no separate expert line: its reference is the shipped expert.

Both gates pass. On the level 1 dev plants the reference never trips, and no null policy comes near it at the median plant: doing nothing costs 436 times as much, and every constant demand at least 4 000 times as much. No episode trips at levels 2 and 3 either, on either split.

The Record figures section gives the gap to the design model, as a share of the reference's design value (58.61), at the median plant and on the worst plant.

Each gap is measured to within 0.11 % of the design value, and to within 0.16 % on one level 1 dev plant and 0.4 % on one level 3 test plant.

The record was run again on 2026-12-08, after the fix that lets the scripted reset read its plant's state. Over its 176 plant values and gaps, the largest move was 2.1 standard errors (the reference's gap on test plant 4 at level 1), as chance gives over that many, and no gate changed.

The record was run again on 2026-12-15, after the attitude loop's pitch integral gain was re-tuned to 0.0318 on the A320-233 airframe with its fuel law (plane_sine-v7 re-stamped in place), on AUTO, which keeps `rqmc` here. The design value moves from 56.86 to 58.61 (+3.1 %), every gap widens by 0.8 to 4.8 points, and both gates still pass.

The gaps are far larger than plane's (+0.3 % at level 3), and the altimeter's static-port delay sets them. It is drawn up to 2 s and rounded to whole steps, so each plant's altimeter is 0, 1 or 2 steps late. Over all 48 plants, the median gap is -1.1 % with no delay, +31 % with 1 s and +144 % with 2 s. plane's cruise holds one altitude, where a late altimeter costs little; plane_sine's reference follows a sinusoid in altitude, so it tracks the target late by the lag. These gaps are upper estimates: the lag's only figure is a lag can's, and a modern airliner's air data modules sit beside their probes on short lines, so its lag is likely shorter (owner, 2026-12-08). They are the shipped expert's response to that error, not a hidden-env defect: no plant starts past a trip, and none trips.
