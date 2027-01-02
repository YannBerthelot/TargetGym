# ph_neutralization: hidden plants

A hidden plant of `ph_neutralization` is the design model with the errors below drawn in: `transfer.make_plant("ph_neutralization", split, index, level)` builds one, and `transfer.catalogue("ph_neutralization")` returns these entries. Level 0 is the design model. At levels 1 to 3 each plant draws every value once, up to the level's bound: a bound marked ± takes either sign, the others are one-sided. A range moves its field from the design value toward a point drawn in the sourced range: a third of the way at level 1, the whole way at level 3. Entries marked test only are a class the dev plants never show.

Each magnitude was set from its source before any controller ran on it. A source that grades an error (an accuracy class, a fouling range) gives the three levels; a source that gives one figure sets level 3, with levels 1 and 2 at one and two thirds of it. Bracketed tags such as [S1] are the sources of the task's `REALITY.md` and `PHYSICS.md`.

## The documented deviation

The design model's probes lag and report late, with noise, and stay that fast: a clean glass electrode's 10 s lag and the line's 10 s dead time (ph_neutralization/PHYSICS.md, D1). Coating and junction blockage make a real probe sluggish and drive overdosing [P5, p. 2; P6]. Here both probes, the discharge and stage 1, report through a further first-order lag of `coating_lag` seconds on top of the design's reading. The reset reads as the design's, the electrode settled on the established plant, and a trip's restart keeps the electrode as it was.

## Entries

| Entry | Kind | What it changes | Level 1 | Level 2 | Level 3 | Unit | Splits | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `discharge_probe_bias` | generic | Bias on the discharge pH (obs 0) | ±0.05 | ±0.1 | ±0.2 | pH | dev, test | levels a month's bias from the lab, 'rarely better than' 0.05 pH even with weekly checks, and 0.2 pH between three healthy electrodes after a buffer calibration (McMillan, pH Measurement Best Practices, 79th ISA Instrumentation and Automation Symposium, 2024, [emersonautomationexperts.com](https://emersonautomationexperts.com/wp-content/uploads/2024/10/MKOPSC-Symposium-2024-IAS-McMillan-pH-Best-Practices-Paper.pdf), p. 6); 0.1 pH, what a buffer calibration 'may not be able improve the accuracy beyond' (McMillan, Control Global, 5 Feb 2013, [controlglobal.com](https://controlglobal.com/articles/2013/mcmillan-ph-response-accuracy-reliability)) |
| `stage1_probe_bias` | generic | Bias on the stage-1 pH (obs 4) | ±0.05 | ±0.1 | ±0.2 | pH | dev, test | levels a month's bias from the lab, 'rarely better than' 0.05 pH even with weekly checks, and 0.2 pH between three healthy electrodes after a buffer calibration (McMillan, pH Measurement Best Practices, 79th ISA Instrumentation and Automation Symposium, 2024, [emersonautomationexperts.com](https://emersonautomationexperts.com/wp-content/uploads/2024/10/MKOPSC-Symposium-2024-IAS-McMillan-pH-Best-Practices-Paper.pdf), p. 6); 0.1 pH, what a buffer calibration 'may not be able improve the accuracy beyond' (McMillan, Control Global, 5 Feb 2013, [controlglobal.com](https://controlglobal.com/articles/2013/mcmillan-ph-response-accuracy-reliability)) |
| `influent_meter_bias` | generic | Bias on the influent flow (obs 6) | ±0.0249 | ±0.0332 | ±0.0415 | mL/s | dev, test | percent of the 16.6 mL/s influent: Rosemount 8700M '±0.25% of rate' standard and ±0.15 % with the high-accuracy option (PDS 00813-0100-4444 Rev. AO, PDF p. 59, [emerson.com](https://www.emerson.com/documents/automation/product-data-sheet-rosemount-8700m-magnetic-flowmeter-platform-en-176006.pdf)); level 2 between them |
| `reagent_valve_dead_band` | generic | Dead band on the stage-1 reagent valve | 0.01 | 0.05 | 0.08 | of span | test only | levels 1 % (spec), 5 % (new valves), 8 % (found); spec ≤1.0 % and new valves '5% and higher' (Nelson and Davey, EnTech, Pulp & Paper Canada, 1 Dec 1999, 'Dynamic performance': [pulpandpapercanada.com](https://www.pulpandpapercanada.com/control-valve-se-lection-how-big-an-issue-1000107186/)); 'the actual dead band was 8%' (McMillan, Control Global, 6 Nov 2012: [controlglobal.com](https://www.controlglobal.com/control/distributed-control/article/11380510/is-your-control-valve-an-imposter)) |
| `trim_valve_dead_band` | generic | Dead band on the stage-2 trim valve | 0.01 | 0.05 | 0.08 | of span | test only | levels 1 % (spec), 5 % (new valves), 8 % (found); spec ≤1.0 % and new valves '5% and higher' (Nelson and Davey, EnTech, Pulp & Paper Canada, 1 Dec 1999, 'Dynamic performance': [pulpandpapercanada.com](https://www.pulpandpapercanada.com/control-valve-se-lection-how-big-an-issue-1000107186/)); 'the actual dead band was 8%' (McMillan, Control Global, 6 Nov 2012: [controlglobal.com](https://www.controlglobal.com/control/distributed-control/article/11380510/is-your-control-valve-an-imposter)) |
| `coated_electrodes` | deviation | Shift of `coating_lag` | 49 | 98 | 147 | s | dev, test | PHYSICS.md D1: a 1 mm coating 'can increase the T86 response time ... from 6 s to 5 min' (McMillan, pH Measurement Best Practices, 79th ISA Instrumentation and Automation Symposium, 2024, [emersonautomationexperts.com](https://emersonautomationexperts.com/wp-content/uploads/2024/10/MKOPSC-Symposium-2024-IAS-McMillan-pH-Best-Practices-Paper.pdf), p. 8); T86 is two time constants (McMillan, Control Global, 5 Nov 2025, [controlglobal.com](https://www.controlglobal.com/control-talk-column/article/55328201/mastering-ph-sensor-design-installation-and-maintenance-for-accurate-measurements)), so the coating adds (300 - 6) / 2 = 147 s of lag at level 3 |

<!-- transfer record: generated by `python scripts/record_transfer.py pages` from data/transfer/ph_neutralization.json; edit the record, not this section -->
## Record figures

`data/transfer/ph_neutralization.json` (commit `419c388a`) holds the reference's certified value on the design model and on every plant, eight per split and level: method `rqmc`, 256 episodes a scenario, 8 replicates under RQMC. On the design model the reference costs 0.06989 ± 8.9e-05 a step. A gap is a plant's cost less the design model's on the same random numbers, as a share of that design value; the worst plant is the worst of the eight.

### The catalogue

Dev plants carry instrument errors; test plants add actuator errors, a class dev never shows. Dev plants change no dynamics: only what the instruments read or the actuators apply differs from the design model. 6 of 6 entries rest on a published figure for this case.

### The reference on the plants

| Split | Level | Median gap | Worst plant's gap | Worst trip rate | Plants that trip |
| --- | --- | --- | --- | --- | --- |
| dev | 1 | +0.34 % | +0.75 % | none | none |
| dev | 2 | +0.80 % | +1.56 % | none | none |
| dev | 3 | +1.94 % | +3.18 % | none | none |
| test | 1 | +0.14 % | +0.68 % | none | none |
| test | 2 | +0.77 % | +1.83 % | none | none |
| test | 3 | +2.92 % | +19.2 % | none | none |

Test-split figures are exploratory until the confirmation on a fresh test seed ([the track page](../transfer-track.md#the-test-results-are-exploratory-for-now)).

The gates, on the level 1 dev plants, reported and never tuned: the reference trips on 0.00 % of episodes on its worst plant, against 1 in 30 allowed (passes); null policies that beat it at the median plant: none (passes).

Lines in the record: `expert`, `nothing`, `null: constant 0.0`, `null: constant 0.5`, `null: constant 1.0`, `null: table`, `reference`. Run on the level 1 dev plants only: `nothing`, `null: constant 0.0`, `null: constant 0.5`, `null: constant 1.0`, `null: table`.

The record is stale: `env`, `expert`, `mpc`, `operators`, `reference` changed since it was run (`transfer.report.stale`), so these figures wait for a re-record.
<!-- /transfer record -->

## The reference on these plants

The record (`data/transfer/ph_neutralization.json`, rqmc, 256 episodes in 8 replicates a scenario; AUTO's rqmc+anti, which `scripts/record_transfer.py --method auto` now runs, came after this record was measured) runs the reference on the design model, where it costs 0.06989 ± 8.9e-05 a step, and on every plant. The gap is the plant's cost less the design's on the same random numbers, as a share of the design's; the worst is the worst of the eight plants. On the level 1 dev plants the reference trips on 0.00% of episodes on its worst plant (the gate allows 1 in 30), and no null policy beats it at the median.

No plant trips. The gap grows with the level on both splits. The worst test plant at level 3, +19 %, combines a 6.8 % dead band on the reagent valve with electrodes coated to a 120 s lag and a discharge probe reading 0.16 pH low. A plant with nearly the same biases, a 6.0 % dead band and a 63 s coating, costs +4.8 %: the reference's loop meets a sticking valve through a slow probe.

## Left out, and why

Electrode drift within an episode (the one rate found, 0.002 pH a day under lab conditions, moves a reading 2e-4 pH in a 2 h window; McMillan, Control Global, 5 Nov 2025); valve lag and rate (valves answer in 1 to 2 s, McMillan 2012, under the 5 s step; their slow answer to small steps is the dead band's); every spread (no source gives a family range for any of the task's numbers: ours.json, owner 2026-11-12); a second buffer species (D2: no source sizes one); the upsets and the permit (the scenarios' and the job's). The filter-start fix pending for the observation-only MPC changes that controller's estimator only, not the plant, so it moves no entry here.
