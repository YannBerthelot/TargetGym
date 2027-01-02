# plane3d_racetrack: hidden plants

A hidden plant of `plane3d_racetrack` is the design model with the errors below drawn in: `transfer.make_plant("plane3d_racetrack", split, index, level)` builds one, and `transfer.catalogue("plane3d_racetrack")` returns these entries. Level 0 is the design model. At levels 1 to 3 each plant draws every value once, up to the level's bound: a bound marked ± takes either sign, the others are one-sided. Entries marked test only are a class the dev plants never show.

Each magnitude was set from its source before any controller ran on it. A source that gives one figure sets level 3, with levels 1 and 2 at one and two thirds of it. Times are in seconds, the task's step; a delay is rounded to whole steps.

## The documented deviation

On the design model the hold's level band and its speed limit read the true height and airspeed, and the readings differ from them only by their noise. A crew flies the level and the speed on what the altimeter and the airspeed indicator show, and ATC judges the level on the transponder's report of the same altimetry (owner, 2026-12-06, "Bands on indicated values"). Here an altimetry system error and an airspeed system error, drawn per plant, reach the observation and the limits alike: the level band reads the indicated height, the holding cap the indicated speed's CAS, and the path and track bands the GNSS. The engines burn, and the fuel is scored, on the aircraft's true state. The aircraft starts established where its altimeter shows the level, the altimetry error below or above the true level, as a crew flying the level on the altimeter is (owner, 2026-12-08). At no error the plant is the design model bit for bit (`transfer.hidden.plane3d_racetrack`, plane3d/PHYSICS.md, Readings).

## Entries

| Entry | Kind | What it changes | Level 1 | Level 2 | Level 3 | Unit | Splits | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `altimeter_bias` | deviation | Shift of `altimeter_error` | ±8.128 | ±16.26 | ±24.38 | m | dev, test | a group's mean altimetry system error "should not exceed 80 ft" (FAA AC 91-85B, App. A, A.5.2.1: [faa.gov](https://www.faa.gov/documentLibrary/media/Advisory_Circular/AC_91-85B.pdf)); 14 CFR 91 App. G |
| `static_port_delay` | generic | First-order response on the height (obs 2) | 0.6667 | 1.333 | 2 | s (time constant) | dev, test | weak: a lag can's "one to two second delay in the static pressure measurement" (US 5,349,347, [patents.google.com](https://patents.google.com/patent/US5349347A/en)); NASA TN D-7819, "several seconds at high altitudes" (YF-12A); no airliner figure; taken as a first-order response of up to 2 s, the lag can's |
| `airspeed_bias` | deviation | Shift of `airspeed_error` | ±0.01 | ±0.02 | ±0.03 | of the airspeed | dev, test | airspeed system error "may not exceed three percent or five knots, whichever is greater" (14 CFR 25.1323(c): [ecfr.gov](https://www.ecfr.gov/current/title-14/section-25.1323)) |
| `airspeed_drift` | deviation | Shift of `airspeed_drift` | ±0.0001429 | ±0.0002858 | ±0.0004287 | m/s a second | dev, test | ours, not sourced: a probe drifting a knot over the 20 min window (owner, 2026-12-06: accepted, noted) |
| `gps_noise_x` | generic | Extra noise on the x offset from the pattern's centre (obs 11) | 1.088 | 2.177 | 3.265 | m | dev, test | "<= 8 m 95% Horizontal Error" (GPS SPS Performance Standard, 5th ed., 2020, Table 3.8-3: [gps.gov](https://www.gps.gov/sites/default/files/2025-07/2020-SPS-performance-standard.pdf)), 8 / 2.45 m an axis |
| `gps_noise_y` | generic | Extra noise on the y offset from the pattern's centre (obs 12) | 1.088 | 2.177 | 3.265 | m | dev, test | as `gps_noise_x` |
| `pitch_attitude_bias` | generic | Bias on the pitch (obs 4) | ±0.0002909 | ±0.0005818 | ±0.0008727 | rad | dev, test | weak: "Attitude 0.05 degree 2 sigma" (Honeywell Laseref VI, a flight-inspection unit: [honeywellaerospace.com](https://www.honeywellaerospace.com/us/en/learn/products/sensors/laseref-vi-micro-inertial-reference-system-special-missions)); no figure for the A320's own IRS |
| `bank_attitude_bias` | generic | Bias on the bank (obs 6) | ±0.0002909 | ±0.0005818 | ±0.0008727 | rad | dev, test | as `pitch_attitude_bias` |
| `bank_demand_rate` | generic | Rate limit on the bank demand | 2 | 4 | 6 | s, full stroke | dev, test | roll at a "maximum rate of 15 deg/second when the sidestick is at the stop" (A320 FCOM, quoted by NTSB DCA19LA134: [ntsb.gov](https://data.ntsb.gov/Docket/Document/docBLOB?ID=10016489&FileExtension=pdf&FileName=DCA19LA134+-+Ops+HP+Group+Factual+-+FINAL-Rel.pdf)): the demand's 90 deg in 6 s |
| `pitch_demand_dead_band` | generic | Dead band on the pitch demand | 0.003333 | 0.006667 | 0.01 | of span | test only | ours, not sourced: 0.3 deg of play between the autopilot's command and the elevator; FAA AC 25.629-1C treats freeplay qualitatively (owner, 2026-12-06: accepted, noted) |
| `passenger_mass` | spread | Scale of `initial_mass`, under-declared passengers and bags | 0.003667 | 0.007333 | 0.011 | of the mass | dev, test | EASA, Passenger and baggage masses survey (NEA, 2009): adults 86 kg against the 84 kg standard, European checked bags 16 kg against 13 kg ([www.easa.europa.eu](https://www.easa.europa.eu/sites/default/files/dfu/Weight%20Survey%20R20090095%20Final.pdf)); on 180 passengers about 0.8 t, 1.1 % of 73.5 t, under-declared |
| `airframe_drag` | spread | `cd0` within 0.02 to 0.02026 | 1/3 of the way | 2/3 of the way | the range | - | dev, test | Boeing (D. Anderson), ICAO workshop 2002: 'Total Airframe Drag Deterioration ~ 0.65%' in service ([web.archive.org](https://web.archive.org/web/20220503184916/https://www.icao.int/Meetings/EnvironmentalWorkshops/Documents/2002-Workshop-OperationalMeasures-for-FuelEmissionsReduction/dave_anderson.pdf)); as zero-lift drag, about half the drag near green dot, 1.3 % |
| `empty_mass_growth` | spread | Scale of `initial_mass`, operating empty weight grown in service | 0.0019 | 0.0038 | 0.0057 | of the mass | test only | Boeing (D. Anderson), ICAO workshop 2002, as above: operating empty weight grows 0.1 to 0.2 % a year, near 1 % after 5 years; 1 % of an A320's 42 t empty mass is 0.57 % of 73.5 t |

The static port's delay is accepted as weakly sourced at 0 to 2 s (owner, 2026-12-08, "Accept, noted as weak"). No public source gives an airliner figure: the certified one would sit in ARINC 706, SAE AS8002 or MIL-P-26292, all paywalled. Modern airliners carry air data modules mounted beside their probes, so they likely lag less than the lag can the figure comes from, and the gaps the delay drives on this page are upper estimates.

## Mass and drag

The two parameter errors a hold meets are entries from transfer v2 (audit s2r-13, 2026-12-25); records before it ran them apart, with `transfer.register`, so their plants carried the instruments alone (owner, 2026-12-05). They are the aircraft's mass, under-declared by up to 1.1 % on passengers and bags (EASA's 2009 mass survey) and, on test only, 0.57 % of empty-mass growth over five years; and its zero-lift drag, up to 1.3 % above the model's in service (Boeing at ICAO, 2002). The other three 3D tasks carry them too: one aircraft, whatever pattern it flies.

<!-- transfer record: generated by `python scripts/record_transfer.py pages` from data/transfer/plane3d_racetrack.json; edit the record, not this section -->
## Record figures

`data/transfer/plane3d_racetrack.json` (commit `a096ea38`) holds the reference's certified value on the design model and on every plant, eight per split and level: method `auto` (`certified.AUTO`'s pick for each scenario), 128 episodes a scenario, 8 replicates where the pick is RQMC. On the design model the reference costs 0.6506 ± 5.5e-05 a step. A gap is a plant's cost less the design model's on the same random numbers, as a share of that design value; the worst plant is the worst of the eight.

### The catalogue

Dev plants carry instrument, actuator and dynamics errors; test plants carry the same classes, with entries dev never shows. 8 of 13 entries rest on a published figure for this case; weak (a figure for a nearby case): `static_port_delay`, `pitch_attitude_bias` and `bank_attitude_bias`; ours (a judgment, no figure found): `airspeed_drift` and `pitch_demand_dead_band`.

### The reference on the plants

| Split | Level | Median gap | Worst plant's gap | Worst trip rate | Plants that trip |
| --- | --- | --- | --- | --- | --- |
| dev | 1 | -0.05 % | +0.35 % | none | none |
| dev | 2 | -0.09 % | +0.73 % | none | none |
| dev | 3 | -0.10 % | +1.31 % | none | none |
| test | 1 | -0.15 % | +0.31 % | none | none |
| test | 2 | -0.29 % | +0.65 % | none | none |
| test | 3 | -0.41 % | +1.01 % | none | none |

Test-split figures are exploratory until the confirmation on a fresh test seed ([the track page](../transfer-track.md#the-test-results-are-exploratory-for-now)).

The gates, on the level 1 dev plants, reported and never tuned: the reference trips on 0.00 % of episodes on its worst plant, against 1 in 30 allowed (passes); null policies that beat it at the median plant: none (passes).

Lines in the record: `nothing`, `null: constant 0.0`, `null: constant 0.5`, `null: constant 1.0`, `null: table`, `reference`. Run on the level 1 dev plants only: `nothing`, `null: constant 0.0`, `null: constant 0.5`, `null: constant 1.0`, `null: table`.

The record is stale: `catalogue`, `env`, `expert`, `mpc`, `operators`, `reference` changed since it was run (`transfer.report.stale`), so these figures wait for a re-record.
<!-- /transfer record -->

## Left out, and why

An altimeter drift (the holds fly flight levels on the standard setting, so no QNH change reaches the reading); a slower engine (the design engine takes the certification's 5 s from flight idle to 95 % thrust, 14 CFR 33.73(b), so a slower one is not certifiable).

## The record

`data/transfer/plane3d_racetrack.json` holds the reference's certified value on the design model and on every plant, eight per split and level, at 8 × 128 episodes each, on `rqmc`, the evaluator's pick for this task. Its null policies are doing nothing, the constant demands and the table.

Both gates pass. On the level 1 dev plants the reference never trips, and no null policy comes near it at the median plant: the closest, doing nothing, costs 7 549 times as much. No episode trips at levels 2 and 3 either, on either split.

The Record figures section gives the gap to the design model, as a share of the reference's design value (0.6506), at the median plant and on the worst plant.

Each gap is measured to within 0.05 % of the design value. The gap follows the airspeed system's error. A plant whose indicator reads low flies faster than it shows and burns more: at level 3, dev plant 4, reading 2.5 % low, costs +1.31 %, and test plant 2, reading 2.3 % low, +1.01 %. A plant whose indicator reads high flies slower and burns less than the design model, down to -0.83 % (test plant 6, reading 2.6 % high). The static port's delay costs nothing here: dev plants 3 and 6, delayed two steps, cost -0.71 % each. Neither does the altimetry error, since the aircraft starts on the level its altimeter shows. Starting on the true level instead, as the first record of 2026-12-08 did, the worst dev plant cost +60.6 %.

Re-run on the fixed evaluator (2026-12-08), where under `rqmc` the scripted reset's first reading matches the state it scripts: the dev level 3 worst plant's gap moved from +1.57 % to +1.61 %, every other figure by 0.01 point or less, and no gate moved.

The record was run again on 2026-12-15, after the attitude loop's pitch integral gain was re-tuned to 0.0318, the reference re-frozen with the same law and `plane3d_racetrack-v1` frozen again (plane3d_racetrack-v11 re-stamped in place). The design value moves from 0.65063 to 0.65060 a step, within its standard error. The dev level 3 worst plant's gap falls from +1.61 % to +1.31 %, every other figure moves by 0.03 point at most, and both gates still pass.
