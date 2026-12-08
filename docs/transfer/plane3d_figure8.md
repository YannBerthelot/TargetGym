# plane3d_figure8: hidden plants

A hidden plant of `plane3d_figure8` is the design model with the errors below drawn in: `transfer.make_plant("plane3d_figure8", split, index, level)` builds one, and `transfer.catalogue("plane3d_figure8")` returns these entries. Level 0 is the design model. At levels 1 to 3 each plant draws every value once, up to the level's bound: a bound marked ± takes either sign, the others are one-sided. Entries marked test only are a class the dev plants never show.

Each magnitude was set from its source before any controller ran on it. A source that gives one figure sets level 3, with levels 1 and 2 at one and two thirds of it. Times are in seconds, the task's step; a delay is rounded to whole steps. The entries are the racetrack's, on this task's channels (`transfer.catalogues._plane3d`): the same aircraft carries the same instruments and autopilot whatever pattern it flies, so the sources are the racetrack's ([plane3d_racetrack](plane3d_racetrack.md)).

## The documented deviation

On the design model the path band reads the true position. The figure-8 climbs and descends, so its distance to the curve is read on the GNSS position across and the altimeter up (owner, 2026-12-06, "Bands on indicated values", applied to the 3D family by the pilot's ruling of 2026-12-07). Here an altimetry system error, drawn per plant, reaches the observation's height (observation 2), its offset to the curve's nearest point and its distance (observations 12 to 14 and 19), and the path band alike. The aircraft starts established where its altimeter shows the level, the altimetry error below or above the true level, as a crew flying the level on the altimeter is (owner, 2026-12-08). At no error the plant is the design model bit for bit (`transfer.hidden.plane3d_figure8`, plane3d/PHYSICS.md, Readings).

## Entries

| Entry | Kind | What it changes | Level 1 | Level 2 | Level 3 | Unit | Splits | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `altimeter_bias` | deviation | Shift of `altimeter_error` | ±8.128 | ±16.26 | ±24.38 | m | dev, test | a group's mean altimetry system error "should not exceed 80 ft" (FAA AC 91-85B, App. A, A.5.2.1: [faa.gov](https://www.faa.gov/documentLibrary/media/Advisory_Circular/AC_91-85B.pdf)); 14 CFR 91 App. G |
| `static_port_delay` | generic | Extra delay on the height (obs 2) | 0.6667 | 1.333 | 2 | s | dev, test | weak: a lag can's "one to two second delay in the static pressure measurement" (US 5,349,347, [patents.google.com](https://patents.google.com/patent/US5349347A/en)); NASA TN D-7819, "several seconds at high altitudes" (YF-12A); no airliner figure |
| `gps_noise_x` | generic | Extra noise on the x offset to the curve (obs 12) | 1.088 | 2.177 | 3.265 | m | dev, test | "<= 8 m 95% Horizontal Error" (GPS SPS Performance Standard, 5th ed., 2020, Table 3.8-3: [gps.gov](https://www.gps.gov/sites/default/files/2025-07/2020-SPS-performance-standard.pdf)), 8 / 2.45 m an axis |
| `gps_noise_y` | generic | Extra noise on the y offset to the curve (obs 13) | 1.088 | 2.177 | 3.265 | m | dev, test | as `gps_noise_x` |
| `pitch_attitude_bias` | generic | Bias on the pitch (obs 4) | ±0.0002909 | ±0.0005818 | ±0.0008727 | rad | dev, test | weak: "Attitude 0.05 degree 2 sigma" (Honeywell Laseref VI, a flight-inspection unit: [honeywellaerospace.com](https://www.honeywellaerospace.com/us/en/learn/products/sensors/laseref-vi-micro-inertial-reference-system-special-missions)); no figure for the A320's own IRS |
| `bank_attitude_bias` | generic | Bias on the bank (obs 6) | ±0.0002909 | ±0.0005818 | ±0.0008727 | rad | dev, test | as `pitch_attitude_bias` |
| `bank_demand_rate` | generic | Rate limit on the bank demand | 2 | 4 | 6 | s, full stroke | dev, test | roll at a "maximum rate of 15 deg/second when the sidestick is at the stop" (A320 FCOM, quoted by NTSB DCA19LA134: [ntsb.gov](https://data.ntsb.gov/Docket/Document/docBLOB?ID=10016489&FileExtension=pdf&FileName=DCA19LA134+-+Ops+HP+Group+Factual+-+FINAL-Rel.pdf)): the demand's 90 deg in 6 s |
| `pitch_demand_dead_band` | generic | Dead band on the pitch demand | 0.003333 | 0.006667 | 0.01 | of span | test only | ours, not sourced: 0.3 deg of play between the autopilot's command and the elevator; FAA AC 25.629-1C treats freeplay qualitatively (accepted for the racetrack, owner 2026-12-06; for this task, the owner's to accept) |

## Left out, and why

An altimeter drift (the flight levels are flown on the standard setting, so no QNH change reaches the reading); a slower engine (the design engine takes the certification's 5 s from flight idle to 95 % thrust, 14 CFR 33.73(b)); the mass and drag spreads the racetrack runs beside its catalogue (`plane3d_racetrack.PARAMETERS`); the airspeed system's errors (the figure-8 reads no airspeed and scores none). The GNSS noise reaches the offset to the curve, not the distance (observation 19), and the static port's delay the height, not the offset's vertical part: a reading the design model works out from the position is perturbed where it is read, as on the racetrack's guidance channels.
