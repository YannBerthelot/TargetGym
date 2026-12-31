# cement_kiln: hidden plants

A hidden plant of `cement_kiln` is the design model with the errors below drawn in: `transfer.make_plant("cement_kiln", split, index, level)` builds one, and `transfer.catalogue("cement_kiln")` returns these entries. Level 0 is the design model. At levels 1 to 3 each plant draws every value once, up to the level's bound: a bound marked ± takes either sign, the others are one-sided. A range moves its field from the design value toward a point drawn in the sourced range: a third of the way at level 1, the whole way at level 3. Entries marked test only are a class the dev plants never show.

Each magnitude was set from its source before any controller ran on it; each source was read by one agent and re-read by a second (docs/proposals/v1-cement-kiln.md). Where no source was found the figure is marked ours, with the reason.

## The documented deviations

- **Fuel dynamics.** The design model releases the coal's heat as the fuel command changes (cement_kiln/PHYSICS.md, "Fuel transport lag and burner dynamics"); real coal mills and feeders add lags of minutes. `fuel_feed_lag` puts a first-order lag of up to 3 min on the fuel.
- **Hot meal temperature.** The design's hot meal enters the kiln at 800 C; the lowest cyclone of a preheater runs at 850 to 900 C, held to ±10 C (Hegde, Indian Cement Review, 2022). The hidden kiln (`transfer.hidden.cement_kiln.HotMealKiln`) runs the design kiln with its hot meal `hot_meal_rise` kelvin hotter, from its lined-out reset on; `hot_meal_temperature` draws the rise toward 50 to 100 K (owner, 2026-12-05).

## Entries

| Entry | Kind | What it changes | Level 1 | Level 2 | Level 3 | Unit | Splits | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `burning_zone_pyrometer_bias` | generic | Bias on obs 1 | ±5 | ±10 | ±15 | K | dev, test | ours: the ISR 6 sheet's repeatability excludes kiln dust and flame (PHYSICS.md, Readings); about 1 % of 1750 K at level 3 |
| `back_end_pyrometer_bias` | generic | Bias on obs 3 | ±3.333 | ±6.667 | ±10 | K | dev, test | ours: as the burning-zone pyrometer, about 1 % of the back end at level 3 |
| `exhaust_thermocouple_bias` | generic | Bias on obs 2 | ±1 | ±2 | ±3 | K | dev, test | ours: a Type S couple aged in kiln gas, past IEC 60584 class 2 at level 3 |
| `free_lime_assay_bias` | generic | Bias on obs 0 | ±0.05 | ±0.1 | ±0.15 | points of free lime | dev, test | ours: 0.15 points of free lime between the XRD's calibration and wet titration at level 3 (PHYSICS.md, Readings: titration is about ten times worse than the XRD figure) |
| `free_lime_lab_delay` | generic | Extra delay on obs 0 | 600 | 1200 | 1800 | s | dev, test | ours: sampling, transport and preparation, up to half an hour more at level 3 (the hourly interval is itself assumed, PHYSICS.md) |
| `weighfeeder_bias` | generic | Bias on obs 4 | ±0.2691 | ±1.615 | ±4.306 | kg/s | dev, test | levels 0.5 % (a weighfeeder's stated accuracy), 3 % and 8 % (what belt weighfeeders achieved in practice at one plant): 'supposed to have 0.5-1 % accuracy, but in practice, they only achieve 3-8 %' (K. Miller in M. Thompson, ZKG 9/2018, https://www.zkg.de/en/artikel/zkg_Improving_kiln_stability_at_The_Monarch_Cement_Company_3224953.html), of the 53.82 kg/s feed |
| `fuel_feed_lag` | generic | Lag on action 0 (fuel) | 60 | 120 | 180 | s | dev, test | PHYSICS.md's deviation 'Fuel transport lag and burner dynamics' (heat release follows the fuel command directly); real coal mills and feeders add lags of minutes (PHYSICS.md); 3 min at level 3, ours |
| `fuel_feed_dead_band` | generic | Dead band on action 0 (fuel) | 0.01 | 0.05 | 0.08 | of span | test | ours: valve figures as stand-in for the coal feeder's resolution; levels 1 % (spec), 5 % (new valves), 8 % (found); spec ≤1.0 % and new valves '5% and higher' (Nelson and Davey, EnTech, Pulp & Paper Canada, 1 Dec 1999, 'Dynamic performance': https://www.pulpandpapercanada.com/control-valve-se-lection-how-big-an-issue-1000107186/); 'the actual dead band was 8%' (McMillan, Control Global, 6 Nov 2012: https://www.controlglobal.com/control/distributed-control/article/11380510/is-your-control-valve-an-imposter) |
| `secondary_air_temperature` | spread | `T_secondary_air` within 1073.15 to 1523.15 | 1/3 of the way | 2/3 of the way | the range | K | dev, test | 800 to 1050 C (Hegde, 'Pyroprocessing and Kiln Operation', Indian Cement Review, 13 Dec 2022 (https://indiancementreview.com/2022/12/13/pyroprocessing-and-kiln-operation): 'in the range of 800-1050'), up to 1250 C from the newest coolers (CII-Godrej GBC, Manual on Thermal Energy Efficiency in Cement Industry, 2012 (https://energy.greenbusinesscentre.com/mv/greencementech/pub24/16.%20Thermal%20Energy%20Efficiency%20manual.pdf), p. 43); the design's 1100 C lies inside |
| `hot_meal_calcination` | spread | `calcination_upstream` within 0.9 to 0.95 | 1/3 of the way | 2/3 of the way | the range | - | dev, test | 90 to 95 % calcination after the lowest cyclone (Hegde, 'Pyroprocessing and Kiln Operation', Indian Cement Review, 13 Dec 2022 (https://indiancementreview.com/2022/12/13/pyroprocessing-and-kiln-operation): 'to ensure calcination between 90 per cent to 95 per cent'); the design's 92 % lies inside |
| `hot_meal_temperature` | deviation | `hot_meal_rise` within 50 to 100 | 1/3 of the way | 2/3 of the way | the range | K | dev, test | the documented deviation (owner, 2026-12-05): the lowest cyclone at 850 to 900 C, held to +-10 C (Hegde, 'Pyroprocessing and Kiln Operation', Indian Cement Review, 13 Dec 2022 (https://indiancementreview.com/2022/12/13/pyroprocessing-and-kiln-operation)), against the design's 800 C |

Observations: 0 free lime (%), 1 burning-zone pyrometer (K), 2 exhaust thermocouple (K), 3 back-end pyrometer (K), 4 raw meal weighfeeder (kg/s). Action 0 is the kiln burner's coal.

<!-- transfer record: generated by `python scripts/record_transfer.py pages` from data/transfer/cement_kiln.json; edit the record, not this section -->
## Record figures

`data/transfer/cement_kiln.json` (commit `1efaaeec`) holds the reference's certified value on the design model and on every plant, eight per split and level: method `mc`, 256 episodes a scenario, plain Monte Carlo. On the design model the reference costs 15.54 ± 0.073 a step. A gap is a plant's cost less the design model's on the same random numbers, as a share of that design value; the worst plant is the worst of the eight.

### The catalogue

Dev plants carry instrument, actuator and dynamics errors; test plants carry the same classes, with entries dev never shows. 4 of 11 entries rest on a published figure for this case; ours (a judgment, no figure found): `burning_zone_pyrometer_bias`, `back_end_pyrometer_bias`, `exhaust_thermocouple_bias`, `free_lime_assay_bias`, `free_lime_lab_delay`, `fuel_feed_lag` and `fuel_feed_dead_band`. Delays run in whole control steps, rounded; their bounds at levels 1, 2 and 3: `free_lime_lab_delay` 20, 40, 60 steps.

### The reference on the plants

| Split | Level | Median gap | Worst plant's gap | Worst trip rate | Plants that trip |
| --- | --- | --- | --- | --- | --- |
| dev | 1 | +24.7 % | +47.9 % | none | none |
| dev | 2 | +44.2 % | +103 % | none | none |
| dev | 3 | +59.2 % | +379 % | 40 % on plant 0 in `normal` | 4 of 8, in 0.39 to 40 % of episodes |
| test | 1 | +33.4 % | +47.9 % | none | none |
| test | 2 | +64.5 % | +90.8 % | 0.78 % on plant 4 in `normal` | 1 of 8, in 0.78 % of episodes |
| test | 3 | +155 % | +672 % | 14 % on plant 3 in `normal` | 7 of 8, in 0.78 to 14 % of episodes |

Test-split figures are exploratory until the confirmation on a fresh test seed ([the track page](../transfer-track.md#the-test-results-are-exploratory-for-now)).

The gates, on the level 1 dev plants, reported and never tuned: the reference trips on 0.00 % of episodes on its worst plant, against 1 in 30 allowed (passes); null policies that beat it at the median plant: none (passes).

Lines in the record: `nothing`, `null: constant 0.0`, `null: constant 0.5`, `null: constant 1.0`, `null: table`, `reference`. Run on the level 1 dev plants only: `nothing`, `null: constant 0.0`, `null: constant 0.5`, `null: constant 1.0`, `null: table`.

The record is stale: `env`, `expert`, `hidden`, `mpc`, `operators`, `reference` changed since it was run (`transfer.report.stale`), so these figures wait for a re-record.
<!-- /transfer record -->

## Left out, and why

The kiln drive's rate (no published limit in operation: its 60 s is a start-up ramp, Blaiklock, World Cement, May 2011); a coal's lot-to-lot heating value and the feed's short-term scatter (not found); the raw meal's burnability (free lime moves 0.33 points per point of lime saturation at 1400 C, Miller via the CII manual p. 28, but mapping it onto `A_clinker` takes a fit not made); the shell's heat loss (the CII manual's 25 to 35 kcal/kg, p. 54, not yet compared with the model's).

## The reference on these plants

The reference is the kiln's shipped expert, run on every plant from the same
reset as the design model, plain Monte Carlo, 256 episodes a plant
(`data/transfer/cement_kiln.json`). It costs EUR 15.54 a step on the design
model. The gap is its extra cost on a plant; the Record figures section gives it
for each split and level, with the plants where the reference trips.

On the level-1 dev plants it never trips, and no null policy beats it, so the
record's gates pass. At level 3 every trip is raw clinker, free lime over the
5 % trip; none is the 1900 K ring limit or a cold burning zone (64 episodes on
each plant that trips, 2026-12-07). They fall on two kinds of plant:

- a cooler drawn at 880 to 940 C leaves the kiln at 3 to 5 % free lime at its
  reset, close to the trip (dev plant 0, at 4.99 %, trips in 40 % of its
  episodes);
- a cooler drawn at 1140 to 1155 C leaves it hot and nearly free of lime at
  reset, and the expert's moves down from there overshoot into raw clinker
  (test plants 3 and 6, 14 and 9 % of episodes).

Both under the level's errors on the free-lime loop: half an hour more on the
assay, its 0.15-point bias, and a 3 min lag on the coal, with on test plants
an 8 % dead band on the coal feed.

A plant whose nominal coal would start it past a trip is lined out at the
coal that gives the design reset's free lime, so no plant starts tripped.
