# wind_turbine: hidden plants

A hidden plant of `wind_turbine` is the design model with the errors below drawn in: `transfer.make_plant("wind_turbine", split, index, level)` builds one, and `transfer.catalogue("wind_turbine")` returns these entries. Level 0 is the design model. At levels 1 to 3 each plant draws every value once, up to the level's bound: a bound marked ± takes either sign, the others are one-sided. A range moves its field from the design value toward a point drawn in the sourced range: a third of the way at level 1, the whole way at level 3. Entries marked test only are a class the dev plants never show.

Each magnitude was set from its source before any controller ran on it. A source that grades an error (an accuracy class, a fouling range) gives the three levels; a source that gives one figure sets level 3, with levels 1 and 2 at one and two thirds of it. Bracketed tags such as [S1] are the sources of the task's `REALITY.md` and `PHYSICS.md`.

## The documented deviation

The design model's nacelle anemometer (observation 6) carries the error its transfer function leaves as white noise, 0.36 m/s (wind_turbine/PHYSICS.md, Readings; REALITY.md [S6]). A real transfer function is a fit, so its error is systematic: it under-reads more in high turbulence and shifts with stability [S6]. Here the anemometer reads `1 + nacelle_tf_error` times the design model's reading. The wind is not changed, only the instrument, and nothing is drawn, so a reset makes exactly the design model's draws.

## Entries

| Entry | Kind | What it changes | Level 1 | Level 2 | Level 3 | Unit | Splits | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `accelerometer_offset` | generic | Bias on the nacelle fore-aft acceleration (obs 5) | ±0.2452 | ±0.4903 | ±0.7355 | m/s^2 | dev, test | zero-g offset ±25 mg typical, ±75 mg at most, level 2 between (Analog Devices ADXL355 rev. A, Table 2, p. 4: [zeuthen.desy.de](https://www.zeuthen.desy.de/~sulanke/Projects/ICECUBE/mDOM/mainboard/datasheets/sensor_inclino_accelero_adxl354_355.pdf)) |
| `pitch_actuator_lag` | generic | Lag on the pitch command | 0.108 | 0.2058 | 0.9002 | s | test only | a second-order actuator's lag 2 zeta / omega_n: a 4.8 MW benchmark's 11.11 rad/s, its hydraulic fault's 5.83 (zeta 0.6; Mousavi, arXiv 2308.12550, Tables 4.2, 4.6), ROSCO's IEA 15 MW 1.5708 rad/s, zeta 0.707 (Examples/Tune_Cases/IEA15MW.yaml: [raw.githubusercontent.com](https://raw.githubusercontent.com/NREL/ROSCO/main/Examples/Tune_Cases/IEA15MW.yaml)); S1 models none |
| `tower_frequency` | spread | `tower_frequency_hz` within 0.334 to 0.3812 | 1/3 of the way | 2/3 of the way | the range | Hz | dev, test | measured first tower frequencies above design: design 85 to 97 % of measured on 47 turbines (Nernheim et al., ISFOG 2025, p. 3: [issmge.org](https://www.issmge.org/uploads/publications/132/133/ISFOG2025-403.pdf)), 7 to 14 % above on 102 (Hucker et al., SECED 2019, p. 3: [seced.org.uk](https://www.seced.org.uk/images/newsletters/22.2.pdf)); offshore monopiles, taken for the family |
| `tower_damping` | spread | `tower_damping_ratio` within 0.012 to 0.02 | 1/3 of the way | 2/3 of the way | the range | - | dev, test | fore-aft damping with the rotor idling, 1.2 to 2.0 % (Kjeld et al., DanTysk, PDF p. 19: [engrxiv.org](https://engrxiv.org/preprint/download/2527/4817/3719)); S1's 1 % is the structure's alone |
| `air_density` | spread | `rho` within 1.15 to 1.33 | 1/3 of the way | 2/3 of the way | the range | kg/m^3 | dev, test | hourly air density at a North Sea site, 1.15 to 1.33 kg/m3 (Ulazia et al., Energies 12:2635, 2019, section 3.2, Table 1: [mdpi.com](https://www.mdpi.com/1996-1073/12/13/2635/htm)) |
| `nacelle_transfer_error` | deviation | Shift of `nacelle_tf_error` | ±0.01 | ±0.02381 | ±0.03636 | of the reading | dev, test | PHYSICS.md Readings and REALITY.md [S6]: the transfer function's residual is within 0.2 m/s with a 5th-order fit, up to 0.8 m/s above 22 m/s with a 2nd-order one, level 2 between (St. Martin et al., pp. 10-11: [wes.copernicus.org](https://wes.copernicus.org/preprints/wes-2016-45/wes-2016-45-manuscript-version3.pdf)) |

## Left out, and why

The pitch, speed, torque and power readings' errors (encoders; a power transducer class was not found); pitch misalignment (the field study measures blades against each other, an imbalance a one-wind rotor cannot show, PHYSICS.md D2 and D4); a pitch rate under 8 deg/s (not found); sensor delays (not found, D9); blade erosion (it would lower the available power the score charges against, which the score fixes); ours.json's ranges (energy price, design pitch travel and restart time are prices, `v_ref` never binds).
