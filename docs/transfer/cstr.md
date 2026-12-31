# cstr: hidden plants

A hidden plant of `cstr` is the design model with the errors below drawn in: `transfer.make_plant("cstr", split, index, level)` builds one, and `transfer.catalogue("cstr")` returns these entries. Level 0 is the design model. At levels 1 to 3 each plant draws every value once, up to the level's bound: a bound marked ± takes either sign, the others are one-sided. A range moves its field from the design value toward a point drawn in the sourced range: a third of the way at level 1, the whole way at level 3. Entries marked test only are a class the dev plants never show.

Each magnitude was set from its source before any controller ran on it. A source that grades an error (an accuracy class, a fouling range) gives the three levels; a source that gives one figure sets level 3, with levels 1 and 2 at one and two thirds of it. Bracketed tags such as [S1] are the sources of the task's `REALITY.md` and `PHYSICS.md`.

## The documented deviation

PARSEX cools through an external recirculating cooler [S1, p. 3, Fig. 1]; the design model lumps it as a jacket with no transport delay in the heat path (cstr/PHYSICS.md, D1). Here the reactor and its cooler exchange heat through the loop: each side sees the other's temperature as it was `cooler_delay` minutes ago, held over a step. At rest the two duties agree, so a steady plant stays steady; in a transient the pipe carries the difference.

## Entries

| Entry | Kind | What it changes | Level 1 | Level 2 | Level 3 | Unit | Splits | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `reactor_thermometer_bias` | generic | Bias on the reactor temperature (obs 0) | ±0.1986 | ±0.266 | ±0.59 | K | dev, test | Pt100 at the 58 C setpoint [S1]; IEC 60751:2008 classes AA, A, B: ±(0.1 + 0.0017 t), ±(0.15 + 0.002 t), ±(0.3 + 0.005 t) C at t C ([fi.lappgroup.com](https://fi.lappgroup.com/products/temperature-measurement-and-instrumentation/faq/what-are-the-pt100-accuracy-classes.html)) |
| `jacket_thermometer_bias` | generic | Bias on the jacket temperature (obs 1) | ±0.1799 | ±0.244 | ±0.535 | K | dev, test | Pt100 at the cooler's 47 C [S1, Tables 3, 4]; IEC 60751:2008 classes AA, A, B: ±(0.1 + 0.0017 t), ±(0.15 + 0.002 t), ±(0.3 + 0.005 t) C at t C ([fi.lappgroup.com](https://fi.lappgroup.com/products/temperature-measurement-and-instrumentation/faq/what-are-the-pt100-accuracy-classes.html)) |
| `thick_thermowell` | generic | First-order response on the reactor temperature (obs 0), in series with the design's | 0.1778 | 0.3556 | 0.5333 | min (time constant) | dev, test | a thick-walled well's 45 s against the shipped thin well's 13 s, 63 % in flowing water [S10, WIKA WP007, Fig. 2, PDF p. 4]; the extra 32 s taken as a first-order response in series with the design's |
| `water_valve_dead_band` | generic | Dead band on the cooling water valve | 0.01 | 0.05 | 0.08 | of span | test only | levels 1 % (spec), 5 % (new valves), 8 % (found); spec ≤1.0 % and new valves '5% and higher' (Nelson and Davey, EnTech, Pulp & Paper Canada, 1 Dec 1999, 'Dynamic performance': [pulpandpapercanada.com](https://www.pulpandpapercanada.com/control-valve-se-lection-how-big-an-issue-1000107186/)); 'the actual dead band was 8%' (McMillan, Control Global, 6 Nov 2012: [controlglobal.com](https://www.controlglobal.com/control/distributed-control/article/11380510/is-your-control-valve-an-imposter)) |
| `feed_valve_dead_band` | generic | Dead band on the feed valve | 0.01 | 0.05 | 0.08 | of span | test only | levels 1 % (spec), 5 % (new valves), 8 % (found); spec ≤1.0 % and new valves '5% and higher' (Nelson and Davey, EnTech, Pulp & Paper Canada, 1 Dec 1999, 'Dynamic performance': [pulpandpapercanada.com](https://www.pulpandpapercanada.com/control-valve-se-lection-how-big-an-issue-1000107186/)); 'the actual dead band was 8%' (McMillan, Control Global, 6 Nov 2012: [controlglobal.com](https://www.controlglobal.com/control/distributed-control/article/11380510/is-your-control-valve-an-imposter)) |
| `jacket_fouling` | spread | `UA` within 30634 to 46717 | 1/3 of the way | 2/3 of the way | the range | J/(min K) | dev, test | fouling only lowers UA, taken clean at S1's day: down to one TEMA allowance, cooling-tower water 0.18 to 0.35 m2K/kW (Panchal and Rabas, Argonne, Table 2, p. 5: [rosap.ntl.bts.gov](https://rosap.ntl.bts.gov/view/dot/42036/dot_42036_DS1.pdf)) on a clean U of 800 to 1500 W/m2K ([energiazero.org](https://www.energiazero.org/cartelle/macchine/Typical-Heat-Transfer-Coefficients-1.pdf), p. 1), 34 % of UA at most |
| `feed_turndown` | spread | `q_min` within 0 to 2.4 | 1/3 of the way | 2/3 of the way | the range | L/min | dev, test | ours.json q_min, 0 to 2.4 L/min: PARSEX's feed range starts at 0 [S1, Table 1] and no turndown was found; the design's 40 g/s floor is the top |
| `cooler_loop_transit` | deviation | Shift of `cooler_delay` | 0.6667 | 1.333 | 2 | min | dev, test | PHYSICS.md D1, the external cooler [S1, p. 3, Fig. 1]; S1 gives no loop figure, so 2 min, one plant's jacket loop dead time [S6, Lipták, Control Global, 14 Oct 2006], bounds level 3 |

<!-- transfer record: generated by `python scripts/record_transfer.py pages` from data/transfer/cstr.json; edit the record, not this section -->
## Record figures

`data/transfer/cstr.json` (commit `d4e0670b`) holds the reference's certified value on the design model and on every plant, eight per split and level: method `rqmc`, 256 episodes a scenario, 8 replicates under RQMC. On the design model the reference costs 0.3461 ± 0.00014 a step. A gap is a plant's cost less the design model's on the same random numbers, as a share of that design value; the worst plant is the worst of the eight.

### The catalogue

Dev plants carry instrument, actuator and dynamics errors; test plants carry the same classes, with entries dev never shows. 7 of 8 entries rest on a published figure for this case; weak (a figure for a nearby case): `feed_turndown`.

### The reference on the plants

| Split | Level | Median gap | Worst plant's gap | Worst trip rate | Plants that trip |
| --- | --- | --- | --- | --- | --- |
| dev | 1 | +6.92 % | +11.7 % | none | none |
| dev | 2 | +15.5 % | +24.2 % | none | none |
| dev | 3 | +25.7 % | +57.4 % | none | none |
| test | 1 | +8.04 % | +35.9 % | none | none |
| test | 2 | +18.5 % | +56.0 % | none | none |
| test | 3 | +31.2 % | +142 % | none | none |

Test-split figures are exploratory until the confirmation on a fresh test seed ([the track page](../transfer-track.md#the-test-results-are-exploratory-for-now)).

The gates, on the level 1 dev plants, reported and never tuned: the reference trips on 0.00 % of episodes on its worst plant, against 1 in 30 allowed (passes); null policies that beat it at the median plant: none (passes).

Lines in the record: `nothing`, `null: constant 0.0`, `null: constant 0.5`, `null: constant 1.0`, `null: table`, `reference`. Run on the level 1 dev plants only: `nothing`, `null: constant 0.0`, `null: constant 0.5`, `null: constant 1.0`, `null: table`.

The record is stale: `catalogue`, `env`, `expert`, `mpc`, `operators`, `reference` changed since it was run (`transfer.report.stale`), so these figures wait for a re-record.
<!-- /transfer record -->

## Left out, and why

Drift (the transmitter's 0.04 C a year, TMT82 p. 16, moves a reading 2e-5 K in a 4 h window); valve lag and rate (valves answer in 1 to 2 s, McMillan 2012, under the 15 s step; their slow answer to steps under 1 % is the dead band's); the flows' readings (no meter accuracy found); `T_band` and `setpoint_ramp` (the job's definition, which the score fixes).
