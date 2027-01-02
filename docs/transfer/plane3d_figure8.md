# plane3d_figure8: hidden plants

A hidden plant of `plane3d_figure8` is the design model with the errors below drawn in: `transfer.make_plant("plane3d_figure8", split, index, level)` builds one, and `transfer.catalogue("plane3d_figure8")` returns these entries. Level 0 is the design model. At levels 1 to 3 each plant draws every value once, up to the level's bound: a bound marked ± takes either sign, the others are one-sided. Entries marked test only are a class the dev plants never show.

Each magnitude was set from its source before any controller ran on it. A source that gives one figure sets level 3, with levels 1 and 2 at one and two thirds of it. Times are in seconds, the task's step; a delay is rounded to whole steps. The entries are the racetrack's, on this task's channels (`transfer.catalogues._plane3d`): the same aircraft carries the same instruments and autopilot whatever pattern it flies, so the sources are the racetrack's ([plane3d_racetrack](plane3d_racetrack.md)).

## The documented deviation

On the design model the path band reads the true position. The figure-8 climbs and descends, so its distance to the curve is read on the GNSS position across and the altimeter up (owner, 2026-12-06, "Bands on indicated values", applied to the 3D family by the pilot's ruling of 2026-12-07). Here an altimetry system error, drawn per plant, reaches the observation's height (observation 2), its offset to the curve's nearest point and its distance (observations 12 to 14 and 19), and the path band alike. The aircraft starts established where its altimeter shows the level, the altimetry error below or above the true level, as a crew flying the level on the altimeter is (owner, 2026-12-08). At no error the plant is the design model bit for bit (`transfer.hidden.plane3d_figure8`, plane3d/PHYSICS.md, Readings).

## Entries

| Entry | Kind | What it changes | Level 1 | Level 2 | Level 3 | Unit | Splits | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `altimeter_bias` | deviation | Shift of `altimeter_error` | ±8.128 | ±16.26 | ±24.38 | m | dev, test | a group's mean altimetry system error "should not exceed 80 ft" (FAA AC 91-85B, App. A, A.5.2.1: [faa.gov](https://www.faa.gov/documentLibrary/media/Advisory_Circular/AC_91-85B.pdf)); 14 CFR 91 App. G |
| `static_port_delay` | generic | First-order response on the height (obs 2) | 0.6667 | 1.333 | 2 | s (time constant) | dev, test | weak: a lag can's "one to two second delay in the static pressure measurement" (US 5,349,347, [patents.google.com](https://patents.google.com/patent/US5349347A/en)); NASA TN D-7819, "several seconds at high altitudes" (YF-12A); no airliner figure; taken as a first-order response of up to 2 s, the lag can's |
| `gps_noise_x` | generic | Extra noise on the x offset to the curve (obs 12) | 1.088 | 2.177 | 3.265 | m | dev, test | "<= 8 m 95% Horizontal Error" (GPS SPS Performance Standard, 5th ed., 2020, Table 3.8-3: [gps.gov](https://www.gps.gov/sites/default/files/2025-07/2020-SPS-performance-standard.pdf)), 8 / 2.45 m an axis |
| `gps_noise_y` | generic | Extra noise on the y offset to the curve (obs 13) | 1.088 | 2.177 | 3.265 | m | dev, test | as `gps_noise_x` |
| `pitch_attitude_bias` | generic | Bias on the pitch (obs 4) | ±0.0002909 | ±0.0005818 | ±0.0008727 | rad | dev, test | weak: "Attitude 0.05 degree 2 sigma" (Honeywell Laseref VI, a flight-inspection unit: [honeywellaerospace.com](https://www.honeywellaerospace.com/us/en/learn/products/sensors/laseref-vi-micro-inertial-reference-system-special-missions)); no figure for the A320's own IRS |
| `bank_attitude_bias` | generic | Bias on the bank (obs 6) | ±0.0002909 | ±0.0005818 | ±0.0008727 | rad | dev, test | as `pitch_attitude_bias` |
| `bank_demand_rate` | generic | Rate limit on the bank demand | 2 | 4 | 6 | s, full stroke | dev, test | roll at a "maximum rate of 15 deg/second when the sidestick is at the stop" (A320 FCOM, quoted by NTSB DCA19LA134: [ntsb.gov](https://data.ntsb.gov/Docket/Document/docBLOB?ID=10016489&FileExtension=pdf&FileName=DCA19LA134+-+Ops+HP+Group+Factual+-+FINAL-Rel.pdf)): the demand's 90 deg in 6 s |
| `pitch_demand_dead_band` | generic | Dead band on the pitch demand | 0.003333 | 0.006667 | 0.01 | of span | test only | ours, not sourced: 0.3 deg of play between the autopilot's command and the elevator; FAA AC 25.629-1C treats freeplay qualitatively (accepted for the racetrack, owner 2026-12-06; for this task, the owner's to accept) |
| `passenger_mass` | spread | Scale of `initial_mass`, under-declared passengers and bags | 0.003667 | 0.007333 | 0.011 | of the mass | dev, test | EASA, Passenger and baggage masses survey (NEA, 2009): adults 86 kg against the 84 kg standard, European checked bags 16 kg against 13 kg ([www.easa.europa.eu](https://www.easa.europa.eu/sites/default/files/dfu/Weight%20Survey%20R20090095%20Final.pdf)); on 180 passengers about 0.8 t, 1.1 % of 73.5 t, under-declared |
| `airframe_drag` | spread | `cd0` within 0.02 to 0.02026 | 1/3 of the way | 2/3 of the way | the range | - | dev, test | Boeing (D. Anderson), ICAO workshop 2002: 'Total Airframe Drag Deterioration ~ 0.65%' in service ([web.archive.org](https://web.archive.org/web/20220503184916/https://www.icao.int/Meetings/EnvironmentalWorkshops/Documents/2002-Workshop-OperationalMeasures-for-FuelEmissionsReduction/dave_anderson.pdf)); as zero-lift drag, about half the drag near green dot, 1.3 % |
| `empty_mass_growth` | spread | Scale of `initial_mass`, operating empty weight grown in service | 0.0019 | 0.0038 | 0.0057 | of the mass | test only | Boeing (D. Anderson), ICAO workshop 2002, as above: operating empty weight grows 0.1 to 0.2 % a year, near 1 % after 5 years; 1 % of an A320's 42 t empty mass is 0.57 % of 73.5 t |
| `static_port_delay_dz` | generic | First-order response on the vertical offset to the curve (obs 14), drawn with `static_port_delay` | 0.6667 | 1.333 | 2 | s (time constant) | dev, test | as `static_port_delay`: the lag delays every reading taken from the altimeter (pilot, 2026-12-08) |
| `static_port_delay_distance` | generic | First-order response on the distance to the curve (obs 19), drawn with `static_port_delay` | 0.6667 | 1.333 | 2 | s (time constant) | dev, test | as `static_port_delay_dz` |

The static port's delay is accepted as weakly sourced at 0 to 2 s (owner, 2026-12-08, "Accept, noted as weak"). No public source gives an airliner figure: the certified one would sit in ARINC 706, SAE AS8002 or MIL-P-26292, all paywalled. Modern airliners carry air data modules mounted beside their probes, so they likely lag less than the lag can the figure comes from, and the gaps the delay drives on this page are upper estimates.

<!-- transfer record: generated by `python scripts/record_transfer.py pages` from data/transfer/plane3d_figure8.json; edit the record, not this section -->
## Record figures

`data/transfer/plane3d_figure8.json` (commit `7a00de9b`) holds the reference's certified value on the design model and on every plant, eight per split and level: method `auto` (`certified.AUTO`'s pick for each scenario), 128 episodes a scenario, 8 replicates where the pick is RQMC. On the design model the reference costs 0.6098 ± 0.0044 a step. A gap is a plant's cost less the design model's on the same random numbers, as a share of that design value; the worst plant is the worst of the eight.

### The catalogue

Dev plants carry instrument, actuator and dynamics errors; test plants carry the same classes, with entries dev never shows. 7 of 13 entries rest on a published figure for this case; weak (a figure for a nearby case): `static_port_delay`, `pitch_attitude_bias`, `bank_attitude_bias`, `static_port_delay_dz` and `static_port_delay_distance`; ours (a judgment, no figure found): `pitch_demand_dead_band`.

### The reference on the plants

| Split | Level | Median gap | Worst plant's gap | Worst trip rate | Plants that trip |
| --- | --- | --- | --- | --- | --- |
| dev | 1 | +0.90 % | +5 529 % | none | none |
| dev | 2 | +5 532 % | +5 534 % | none | none |
| dev | 3 | +5 538 % | +22 189 % | none | none |
| test | 1 | +1.71 % | +2.23 % | none | none |
| test | 2 | +5 534 % | +5 538 % | none | none |
| test | 3 | +5 540 % | +5 552 % | none | none |

Test-split figures are exploratory until the confirmation on a fresh test seed ([the track page](../transfer-track.md#the-test-results-are-exploratory-for-now)).

The gates, on the level 1 dev plants, reported and never tuned: the reference trips on 0.00 % of episodes on its worst plant, against 1 in 30 allowed (passes); null policies that beat it at the median plant: none (passes).

The record has no `nothing` line: plane3d_figure8's environment defines no initial action for the line to hold.

Lines in the record: `null: constant 0.0`, `null: constant 0.5`, `null: constant 1.0`, `null: table`, `reference`. Run on the level 1 dev plants only: `null: constant 0.0`, `null: constant 0.5`, `null: constant 1.0`, `null: table`.

The record is stale: `catalogue`, `env`, `expert`, `mpc`, `operators`, `reference` changed since it was run (`transfer.report.stale`), so these figures wait for a re-record.
<!-- /transfer record -->

## Left out, and why

An altimeter drift (the flight levels are flown on the standard setting, so no QNH change reaches the reading); a slower engine (the design engine takes the certification's 5 s from flight idle to 95 % thrust, 14 CFR 33.73(b)); the airspeed system's errors (the figure-8 reads no airspeed and scores none). The GNSS noise reaches the offset to the curve, not the distance (observation 19): a reading the design model works out from the position is perturbed where it is read, as on the racetrack's guidance channels. The static port's lag is the exception: it delays every reading taken from the altimeter, so it reaches the height, the offset's vertical part and the distance together, with one draw (pilot, 2026-12-08).

## The record

`data/transfer/plane3d_figure8.json` holds the reference's certified value on the design model and on every plant, eight per split and level, at 8 × 128 episodes each, on `rqmc`, the evaluator's pick for this task. Its null policies are the constant demands and the table; doing nothing is not among them, since `record_v1`'s hold needs an `initial_action` that only the racetrack's environment defines.

Both gates pass. On the level 1 dev plants the reference never trips, and no null policy comes near it at the median plant: each costs at least 9.1 million times as much. No episode trips at levels 2 and 3 either, on either split.

The Record figures section gives the gap to the design model, as a share of the reference's design value (0.6098), at the median plant and on the worst plant.

Each gap over 50 % is measured to within 0.3 % of itself, the others to within 0.4 % of the design value. The shipped expert's height loop is not robust to altimeter lag, and that is the finding of this record (pilot, 2026-12-08: the reference is not retuned). Every plant whose static port delay rounds to a whole step, 0.5 s or more, costs about 56 times the design value with one step (+5 529 to +5 552 %) and 223 times with two (dev plant 3 at level 3, 1.84 s: +22 189 %), without tripping. That is dev plant 3 at level 1 and every plant at levels 2 and 3 but test plants 2, 4 and 6. At level 3 those three, with delays of 0.09 to 0.40 s, cost +3.0 % and +3.6 %, and +13.4 % where the pitch demand's dead band, the class dev lacks, reaches 0.54 % of span. Lagging the height alone, as the first record of 2026-12-08 did, cost about +27 000 %; with no lag at all the same plants cost -4.6 % and +10 %. The delay is an upper estimate (Entries), so these gaps are too.

Re-run on the fixed evaluator (2026-12-08), where under `rqmc` the scripted reset's first reading matches the state it scripts: the expert reads that reading first, and the level 1 gaps fell systematically, on all eight test plants, the dev median from +0.95 % to +0.75 % and the test median from +1.79 % to +1.70 %. The earlier runs' standard errors there were up to 3.8 times as large. No gate moved.

The record was run again on 2026-12-15, after the attitude loop's pitch integral gain was re-tuned to 0.0318 and the reference re-frozen with the same law (plane3d_figure8-v8 re-stamped in place). The design value moves from 0.5989 to 0.6098 a step (+1.8 %), the lagged plants' gaps fall by about a hundred points of their 5 500 (400 for the two-step plant), the others move by 0.2 point at most, and both gates still pass.

