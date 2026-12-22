# boiler_drum: hidden plants

A hidden plant of `boiler_drum` is the design model with the errors below drawn in: `transfer.make_plant("boiler_drum", split, index, level)` builds one, and `transfer.catalogue("boiler_drum")` returns these entries. Level 0 is the design model. At levels 1 to 3 each plant draws every value once, up to the level's bound: a bound marked ± takes either sign, the others are one-sided. A range moves its field from the design value toward a point drawn in the sourced range: a third of the way at level 1, the whole way at level 3. Entries marked test only are a class the dev plants never show.

`boiler_drum` is an Extra task: it is not scored, and its reference is the charter's kept rung (the cascade), frozen as `data/reference/boiler_drum.json`. Each magnitude was set from its source before any controller ran on it, and each source was fetched twice (2026-12-07).

## The documented deviation

- **Feedwater temperature.** The design's feedwater enters at a fixed 240 C (PHYSICS.md, section 3), where the plant study it follows reads the feedwater temperature as an input. A unit with its HP heaters isolated ran its economizer inlet 46 F (25.6 K) colder (Labbe, POWER, 2013). The hidden boiler (`transfer.hidden.boiler_drum.ColdFeedBoiler`) runs the design boiler on feedwater `feedwater_drop` kelvin colder, at 4.62 kJ/kg a kelvin (NIST's 8.5 MPa isobar), from its reset through every step.

## Entries

| Entry | Kind | What it changes | Level 1 | Level 2 | Level 3 | Unit | Splits | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `drum_level_bias` | generic | Bias on obs 0 | ±0.001 | ±0.002 | ±0.003 | m | dev, test | the design's level radar: '± 0.12 in. (3 mm)' reference accuracy (Rosemount 5300 data sheet 00813-0100-4530 Rev KJ, p. 33 (https://www.emerson.com/documents/automation/73580.pdf)) |
| `drum_level_noise` | generic | Extra noise on obs 0 | 0.0003333 | 0.0006667 | 0.001 | m | dev, test | the same radar's repeatability, ±1 mm (Rosemount 5300 data sheet 00813-0100-4530 Rev KJ, p. 33 (https://www.emerson.com/documents/automation/73580.pdf)) |
| `drum_pressure_bias` | generic | Bias on obs 1 | ±0.04 | ±0.14 | ±0.2 | bar | dev, test | levels 0.04 % of span (reference accuracy), 0.14 % (installed) and 0.2 % (ten years' stability) (Rosemount 3051P data sheet 00813-0100-4680 Rev BD, pp. 1 and 11 (https://www.emerson.com/documents/automation/product-data-sheet-rosemount-3051p-in-line-pressure-transmitter-en-us-326784.pdf)), of a 100 bar span (ours: the 85 bar drum at 85 % of it) |
| `steam_flow_bias` | generic | Bias on obs 2 | ±0.9335 | ±1.494 | ±2.334 | kg/s | dev, test | levels ±1.0 % of rate (volumetric), ±1.6 % (steam mass flow at 800 psia) and ±2.5 % (at 2,000 psia) (Rosemount 8800D data sheet 00813-0100-4004 Rev KK, Tables 21 and 23 (https://www.emerson.com/documents/automation/product-data-sheet-rosemount-8800d-vortex-flowmeter-en-73468.pdf)), the 85 bar drum between the last two, of the 93.35 kg/s nominal flow |
| `feedwater_valve_dead_band` | generic | Dead band on action 1 | 0.01 | 0.05 | 0.08 | of span | dev, test | levels 1 % (spec), 5 % (new valves), 8 % (found); spec ≤1.0 % and new valves '5% and higher' (Nelson and Davey, EnTech, Pulp & Paper Canada, 1 Dec 1999, 'Dynamic performance': https://www.pulpandpapercanada.com/control-valve-se-lection-how-big-an-issue-1000107186/); 'the actual dead band was 8%' (McMillan, Control Global, 6 Nov 2012: https://www.controlglobal.com/control/distributed-control/article/11380510/is-your-control-valve-an-imposter) |
| `fuel_valve_dead_band` | generic | Dead band on action 0 | 0.01 | 0.05 | 0.08 | of span | test only | levels 1 % (spec), 5 % (new valves), 8 % (found); spec ≤1.0 % and new valves '5% and higher' (Nelson and Davey, EnTech, Pulp & Paper Canada, 1 Dec 1999, 'Dynamic performance': https://www.pulpandpapercanada.com/control-valve-se-lection-how-big-an-issue-1000107186/); 'the actual dead band was 8%' (McMillan, Control Global, 6 Nov 2012: https://www.controlglobal.com/control/distributed-control/article/11380510/is-your-control-valve-an-imposter) |
| `feedwater_temperature` | deviation | `feedwater_drop` within 0 to 25.6 | 1/3 of the way | 2/3 of the way | the range | K | dev, test | the documented deviation: with its HP heaters isolated a unit's economizer inlet ran 46 F (25.6 K) colder (Labbe, 'Coordinated feedwater heater energy control', POWER, 1 Feb 2013, https://www.powermag.com/coordinated-feedwater-heater-energy-control/), against the design's fixed 240 C |

Observations: 0 drum level (m), 1 drum pressure (bar), 2 steam flow (kg/s). Action 0 is the firing, action 1 the feedwater.

## Left out, and why

The error of a density-compensated differential-pressure level (no figure found; the design reads a radar); the level's coloured noise and its delay (the source fits them without stating units); the firing lag (the design's 20 s is ours, and no time constant was found); the valves' lags (valves answer in 1 to 2 s, against the design's own 1 s feedwater lag and its rate limits).

## The reference on these plants

The reference, the charter's cascade, runs on every plant from the same reset
as the design model, by RQMC, 256 episodes a scenario
(`data/transfer/boiler_drum.json`). On the design model it costs GBP 7.1e-6 a
2 s step, about GBP 112 a year: nothing on normal and low-load days, five
sixths of it in the fan runback. A plant's errors cost it far more than that:

| Split, level | At the median plant | On the worst plant |
| --- | --- | --- |
| dev, 1 | GBP 1,260 a year | GBP 3,000 a year |
| test, 1 | GBP 590 a year | GBP 1,600 a year |
| dev, 3 | GBP 41,000 a year | GBP 67,600 a year |
| test, 3 | GBP 23,500 a year | GBP 67,600 a year |

On the level-1 dev plants it never trips, and no null policy beats it, so the
record's gates pass. At levels 2 and 3 it trips in the feed pump trip
scenario only, in 1 to 3 of 256 episodes on four plants.
