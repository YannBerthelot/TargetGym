# hvac: hidden plants

A hidden plant of `hvac` is the design model with the errors below drawn in: `transfer.make_plant("hvac", split, index, level)` builds one, and `transfer.catalogue("hvac")` returns these entries. Level 0 is the design model. At levels 1 to 3 each plant draws every value once, up to the level's bound: a bound marked ± takes either sign, the others are one-sided. A range moves its field from the design value toward a point drawn in the sourced range: a third of the way at level 1, the whole way at level 3. Entries marked test only are a class the dev plants never show.

Each magnitude was set from its source before any controller ran on it. A source that grades an error (an accuracy class, a fouling range) gives the three levels; a source that gives one figure sets level 3, with levels 1 and 2 at one and two thirds of it. Bracketed tags such as [S1] are the sources of the task's `REALITY.md` and `PHYSICS.md`.

## The documented deviation

The design model gives the heat source one size whatever the water it makes (hvac/PHYSICS.md, section 7). A brine-to-water heat pump's output rises with its brine and falls with its supply: Dimplex's SI 90TU gives 45.5 kW at B0/W35, 42.5 at B0/W45, 40.9 at B0/W55 and 37.3 at B-5/W45 on its first compressor (EN 14511 data sheet, p. 1). Here the source's size is `source_capacity` at B0/W35, the rating point the task's brine sits at, times `1 + brine_slope T_brine + supply_slope (35 - T_supply)`, with `T_supply` the water the plant made the step before (15 min). The data sheet's slopes, 5.2 kW over 5 K of brine and 3.0 kW over W35 to W45, both on the 45.5 kW rating, put B-5/W45 at 37.3 kW, as it reads.

## Entries

| Entry | Kind | What it changes | Level 1 | Level 2 | Level 3 | Unit | Splits | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `room_sensor_bias` | generic | Bias on the room air (obs 0) | ±0.1 | ±0.2 | ±0.3 | K | dev, test | SHT45 class: ±0.1 C typical, ±0.3 C at most (Sensirion SHT4x data sheet v7.3, section 2.2, Fig. 13: [sensirion.com](https://sensirion.com/resource/datasheet/sht4x)); level 2 between |
| `slab_probe_bias` | generic | Bias on the slab core (obs 3) | ±0.1425 | ±0.2 | ±0.425 | K | dev, test | a Pt100 in a protection pipe [12, p. 12] at about 25 C; IEC 60751:2008 classes AA, A, B: ±(0.1 + 0.0017 t), ±(0.15 + 0.002 t), ±(0.3 + 0.005 t) C at t C ([fi.lappgroup.com](https://fi.lappgroup.com/products/temperature-measurement-and-instrumentation/faq/what-are-the-pt100-accuracy-classes.html)) |
| `return_probe_bias` | generic | Bias on the return water (obs 4) | ±0.1425 | ±0.2 | ±0.425 | K | dev, test | a Pt100 in a protection pipe [12, p. 12] at about 25 C; IEC 60751:2008 classes AA, A, B: ±(0.1 + 0.0017 t), ±(0.15 + 0.002 t), ±(0.3 + 0.005 t) C at t C ([fi.lappgroup.com](https://fi.lappgroup.com/products/temperature-measurement-and-instrumentation/faq/what-are-the-pt100-accuracy-classes.html)) |
| `outdoor_sensor_in_sun` | generic | Bias on the outdoor air (obs 1) | 0.8333 | 1.667 | 2.5 | K | test only | a screen in strong sun and calm reads up to 2.5 K high (WMO-No. 8 Vol. I, ch. 2, 2018 prelim., section 2.5.1, p. 28); 'often wrong ... sun on it' [11, p. 1]; held all day, ours |
| `heat_pump_efficiency` | spread | `cop_carnot_fraction` within 0.5 to 0.57 | 1/3 of the way | 2/3 of the way | the range | - | dev, test | ours.json, 0.50 to 0.57 from brine heat-pump data sheets [18] |
| `brine_temperature` | spread | `T_brine` within -5 to 5 | 1/3 of the way | 2/3 of the way | the range | C | dev, test | ours.json, -5 to 5 C for a ground loop in the heating season |
| `concrete_heat_capacity` | spread | `concrete_heat_capacity` within 800 to 1200 | 1/3 of the way | 2/3 of the way | the range | J/(kg K) | dev, test | ours.json, 800 to 1200 J/(kg K), ISO 10456 as quoted |
| `concrete_conductivity` | spread | `concrete_conductivity` within 1.5 to 3.5 | 1/3 of the way | 2/3 of the way | the range | W/(m K) | dev, test | ours.json, 1.5 to 3.5 W/(m K), ISO 10456 as quoted |
| `capacity_with_brine` | deviation | Shift of `capacity_brine_slope` | 0.007619 | 0.01524 | 0.02286 | of rating per K | dev, test | PHYSICS.md section 7; 5.2 kW over 5 K of brine at W45; Dimplex SI 90TU EN 14511 data sheet, p. 1, compressor 1: 45.5 kW B0/W35, 42.5 B0/W45, 37.3 B-5/W45 ([dimplex.co.uk](https://www.dimplex.co.uk/sites/g/files/emiian551/files/2024-03/Technical_data_SI90TU_Issue_0.pdf)) |
| `capacity_with_supply` | deviation | Shift of `capacity_supply_slope` | 0.002198 | 0.004396 | 0.006593 | of rating per K | dev, test | PHYSICS.md section 7; 3.0 kW over W35 to W45 at B0; Dimplex SI 90TU EN 14511 data sheet, p. 1, compressor 1: 45.5 kW B0/W35, 42.5 B0/W45, 37.3 B-5/W45 ([dimplex.co.uk](https://www.dimplex.co.uk/sites/g/files/emiian551/files/2024-03/Technical_data_SI90TU_Issue_0.pdf)) |

## Left out, and why

Drift (the SHT45's under 0.03 C a year); actuator errors (the supply is a mixing loop's setpoint, settled within the 15 min step); `occupants_per_m2` (the comfort price is derived from it, which the score fixes); the radiant share (hvac/PHYSICS.md section 7; it needs the zone's solve split, past this budget).
