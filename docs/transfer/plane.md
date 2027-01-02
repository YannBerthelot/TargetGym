# plane: hidden plants

A hidden plant of `plane` is the design model with the errors below drawn in: `transfer.make_plant("plane", split, index, level)` builds one, and `transfer.catalogue("plane")` returns these entries. Level 0 is the design model. At levels 1 to 3 each plant draws every value once, up to the level's bound: a bound marked ± takes either sign, the others are one-sided. A range moves its field from the design value toward a point drawn in the sourced range: a third of the way at level 1, the whole way at level 3. Entries marked test only are a class the dev plants never show. Time is in seconds, the task's step.

Each magnitude was set from its source before any controller ran on it. A source that gives one figure sets level 3, with levels 1 and 2 at one and two thirds of it. Two entries have no source and say so; the owner accepted them as they are (2026-12-07). The static port's lag has only a weak source, a lag can's 1 to 2 s: no airliner figure is public, since the certified limits sit in ARINC 706, SAE AS8002 and MIL-P-26292, which are not. The owner accepted it, noted as weak (2026-12-08).

## The bands read the instruments

RVSM's altitude band is about the altitude the altimeter shows [RVSM A.4.1.4], and AIM's speed band is on the airspeed the indicator shows [AIM 4-4-12]. The design model reads both bands on the true state, where the instruments agree with it. On a hidden plant the bands are read on the shown values, the true value plus the instrument's bias and drift, and the fuel stays on the true state, which is what burns (owner, 2026-12-06). So an instrument's error costs through the control and the fuel it moves. The plant's physics, observations and actions at level 0 are the design model's bit for bit, and its reward is the design model's to within 2 float32 steps (2.4e-7; owner, 2026-12-07).

## The documented deviation

plane's documented deviation is the drag rise high in the envelope: the plant's polar has no lift-dependent drag rise, so above 33,000 ft it meets neither Airbus's ECON curve nor its zero-climb curve (Safety First #21, p. 6; plane/PHYSICS.md, D5). The task card names it. The hidden plants do not carry it (owner, 2026-12-07).

## Entries

| Entry | Kind | What it changes | Level 1 | Level 2 | Level 3 | Unit | Splits | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `altimeter_bias` | generic | Bias on the height (obs 1) | ±8.128 | ±16.26 | ±24.38 | m | dev, test | FAA AC 91-85B, App. A, A.5.2.1: a group's mean altimetry system error 'should not exceed 80 ft' ([faa.gov](https://www.faa.gov/documentLibrary/media/Advisory_Circular/AC_91-85B.pdf)); 14 CFR 91 App. G: 'may not exceed 80 feet' |
| `static_port_delay` | generic | First-order response on the height (obs 1) | 0.6667 | 1.333 | 2 | s (time constant) | dev, test | US 5,349,347 (AlliedSignal, 1994): 'a one to two second delay in the static pressure measurement' from a lag can ([patents.google.com](https://patents.google.com/patent/US5349347A/en)); NASA TN D-7819: 'several seconds at high altitudes' (YF-12A); weak: no airliner figure; taken as a first-order response of up to 2 s, the lag can's |
| `airspeed_bias` | generic | Bias on the true airspeed (obs 10) | ±2.31 | ±4.62 | ±6.93 | m/s | dev, test | 14 CFR 25.1323(c): airspeed system error 'may not exceed three percent or five knots, whichever is greater' ([ecfr.gov](https://www.ecfr.gov/current/title-14/section-25.1323)); 3 % of the cruise's 231 m/s TAS |
| `airspeed_drift` | generic | Drift on the true airspeed (obs 10) | ±9.527e-05 | ±0.0001905 | ±0.0002858 | m/s per s | dev, test | UNSOURCED, ours: a pitot or total-temperature probe drifting a knot over the 30 min window (water in a line, a probe heater's cycling) |
| `pitch_attitude_bias` | generic | Bias on the pitch (obs 3) | ±0.0002909 | ±0.0005818 | ±0.0008727 | rad | dev, test | Honeywell Laseref VI (special missions): 'Attitude 0.05 degree 2 sigma' ([honeywellaerospace.com](https://www.honeywellaerospace.com/us/en/learn/products/sensors/laseref-vi-micro-inertial-reference-system-special-missions)); weak: a flight-inspection unit, no figure found for the A320's own IRS |
| `airframe_drag` | spread | `cd0` within 0.02 to 0.02026 | 1/3 of the way | 2/3 of the way | the range | - | dev, test | Boeing (D. Anderson), ICAO workshop 2002: 'Total Airframe Drag Deterioration ~ 0.65%' in service ([web.archive.org](https://web.archive.org/web/20220503184916/https://www.icao.int/Meetings/EnvironmentalWorkshops/Documents/2002-Workshop-OperationalMeasures-for-FuelEmissionsReduction/dave_anderson.pdf)); as zero-lift drag, about half the drag in cruise, 1.3 % |
| `pitch_demand_dead_band` | generic | Dead band on the pitch demand (action 1) | 0.003333 | 0.006667 | 0.01 | of span | test only | UNSOURCED, ours: 1 % of the pitch demand's span (0.3 deg) of play between the autopilot's command and the elevator; FAA AC 25.629-1C treats freeplay qualitatively, and no airliner figure was found |

<!-- transfer record: generated by `python scripts/record_transfer.py pages` from data/transfer/plane.json; edit the record, not this section -->
## Record figures

`data/transfer/plane.json` (commit `de5c5499`) holds the reference's certified value on the design model and on every plant, eight per split and level: method `auto` (`certified.AUTO`'s pick for each scenario), 256 episodes a scenario, 8 replicates where the pick is RQMC. On the design model the reference costs 1.003 ± 1.2e-05 a step. A gap is a plant's cost less the design model's on the same random numbers, as a share of that design value; the worst plant is the worst of the eight.

### The catalogue

Dev plants carry instrument and dynamics errors; test plants add actuator errors, a class dev never shows. 3 of 7 entries rest on a published figure for this case; weak (a figure for a nearby case): `static_port_delay` and `pitch_attitude_bias`; ours (a judgment, no figure found): `airspeed_drift` and `pitch_demand_dead_band`.

### The reference on the plants

| Split | Level | Median gap | Worst plant's gap | Worst trip rate | Plants that trip |
| --- | --- | --- | --- | --- | --- |
| dev | 1 | +0.09 % | +0.32 % | none | none |
| dev | 2 | +0.19 % | +0.66 % | none | none |
| dev | 3 | +0.33 % | +1.02 % | none | none |
| test | 1 | +0.09 % | +0.44 % | none | none |
| test | 2 | +0.19 % | +0.90 % | none | none |
| test | 3 | +0.30 % | +1.43 % | none | none |

Test-split figures are exploratory until the confirmation on a fresh test seed ([the track page](../transfer-track.md#the-test-results-are-exploratory-for-now)).

The gates, on the level 1 dev plants, reported and never tuned: the reference trips on 0.00 % of episodes on its worst plant, against 1 in 30 allowed (passes); null policies that beat it at the median plant: none (passes).

Lines in the record: `nothing`, `null: constant 0.0`, `null: constant 0.5`, `null: constant 1.0`, `null: table`, `reference`. Run on the level 1 dev plants only: `nothing`, `null: constant 0.0`, `null: constant 0.5`, `null: constant 1.0`, `null: table`.

The record is stale: `catalogue`, `env`, `expert`, `mpc`, `operators`, `reference` changed since it was run (`transfer.report.stale`), so these figures wait for a re-record.
<!-- /transfer record -->

## Left out, and why

A slower engine (the design engine already takes the certification's 5 s from flight idle to 95 % thrust, 14 CFR 33.73(b), so a slower one would not be certifiable); a mass spread (plane's scenarios set the mass, 78 t on heavy_high and 60 t on light_low, and a spread on a field a scenario sets is refused); an altimeter drift (cruise flies flight levels on the standard setting, so no QNH change reaches the reading).

## The record

`data/transfer/plane.json` holds the reference's certified value on the design model and on every plant, eight per split and level, at 8 × 256 episodes each. It is on AUTO, the evaluator's pick for each of plane's scenarios (`certified.AUTO`: `rqmc+anti` on some, `rqmc` on the others).

Both gates pass. On the level 1 dev plants the reference never trips, and no null policy comes near it at the median plant: doing nothing costs 4.7 times as much, and every constant demand thousands of times as much. No episode trips at levels 2 and 3 either, on either split.

The Record figures section gives the gap to the design model, as a share of the reference's design value (1.0032), at the median plant and on the worst plant.

Each gap is measured to within 5e-6. At level 3 the median gap is about the room an MPC finds on the design model (0.32 %, plane's v1 record), so a policy that wins that room on the design model can lose it to the instruments. The gap follows the airspeed indicator's bias: on the level 3 plants, the three that read more than 5.8 m/s high cost +1.0 to +1.4 %, and the four that read more than 4.5 m/s low cost less than the design model (-0.03 to -0.57 %). The test plants' worst plant is test plant 1, whose indicator reads 6.8 m/s high, not their dead band: test plant 4 has the largest dead band (0.9 % of span) and a gap of +1.08 %, near dev plant 3's +1.02 % with a similar bias and no dead band.

The record was run again on 2026-12-08, after the fix that lets the scripted reset read its plant's state. Over its 176 plant values and gaps, the largest move was 2.5 standard errors (the reference's gap on test plant 6 at level 1, 2e-6 of the design value), as chance gives over that many, and no gate or figure on this page changed.

The record was run again on 2026-12-15, after the attitude loop's pitch integral gain was re-tuned to 0.0318, the reference re-frozen with the same law and `plane-v1` frozen again (plane-v8 re-stamped in place). It now runs AUTO, whose antithetic pairs cut the design value's standard error from 3.7e-5 to 1.2e-5. The design value moves from 1.00323 to 1.00322 a step, every gap by 0.02 point at most, and both gates still pass, so the figures above stand.
