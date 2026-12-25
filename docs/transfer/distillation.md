# distillation: hidden plants

A hidden plant of `distillation` is the design model with the errors below drawn in: `transfer.make_plant("distillation", split, index, level)` builds one, and `transfer.catalogue("distillation")` returns these entries. Level 0 is the design model. At levels 1 to 3 each plant draws every value once, up to the level's bound: a bound marked ± takes either sign, the others are one-sided. A range moves its field from the design value toward a point drawn in the sourced range: a third of the way at level 1, the whole way at level 3. Entries marked test only are a class the dev plants never show.

Each magnitude was set from its source before any controller ran on it. A source that grades an error (an accuracy class, a fouling range) gives the three levels; a source that gives one figure sets level 3, with levels 1 and 2 at one and two thirds of it. Bracketed tags such as [S1] are the sources of the task's `REALITY.md` and `PHYSICS.md`.

## The documented deviation

The design model's tray temperature is an exact function of composition at one pressure (distillation/PHYSICS.md, D1); on a real column it "significantly" moves with pressure and needs a correction [D3]. Here the column runs `pressure_offset` (a fraction) off the pressure its tray curve was set at, as a column floats with its cooling water over the seasons, and the stage-15 tray (observation 6) sits at `T (1 + offset) ** PRESSURE_EXPONENT`. The pressure is not observed (PHYSICS.md, D2). Compositions are left at the design model's: D1 names the temperature.

## Entries

| Entry | Kind | What it changes | Level 1 | Level 2 | Level 3 | Unit | Splits | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `tray_thermometer_bias` | generic | Bias on the stage-15 tray temperature (obs 6) | ±0.2326 | ±0.306 | ±0.69 | K | dev, test | Pt100 at stage 15's 78 C (351.4 K at the reset); IEC 60751:2008 classes AA, A, B: ±(0.1 + 0.0017 t), ±(0.15 + 0.002 t), ±(0.3 + 0.005 t) C at t C ([fi.lappgroup.com](https://fi.lappgroup.com/products/temperature-measurement-and-instrumentation/faq/what-are-the-pt100-accuracy-classes.html)) |
| `top_analyser_bias` | generic | Bias on the distillate analyser (obs 0) | ±2.67e-04 | ±5.33e-04 | ±8.00e-04 | mole fraction | dev, test | a calibration off by up to the GC8000's accuracy, ±2 % of its 0.04 full scale at 2 sigma (PHYSICS.md, Readings: [yokogawa.com](https://www.yokogawa.com/be-nl/solutions/products-and-services/measurement/analyzers/gas-analyzers/process-gas-chromatographs/process-gas-chromatograph-gc8000/)) |
| `bottom_analyser_bias` | generic | Bias on the bottoms analyser (obs 1) | ±2.67e-04 | ±5.33e-04 | ±8.00e-04 | mole fraction | dev, test | a calibration off by up to the GC8000's accuracy, ±2 % of its 0.04 full scale at 2 sigma (PHYSICS.md, Readings: [yokogawa.com](https://www.yokogawa.com/be-nl/solutions/products-and-services/measurement/analyzers/gas-analyzers/process-gas-chromatographs/process-gas-chromatograph-gc8000/)) |
| `top_analyser_late` | generic | Extra delay on the distillate analyser (obs 0) | 6.667 | 13.33 | 20 | min | test only | the analyser's total delay runs 3 to 30 min [D5, US 5,464,504]; the design's 5 min cycle and 5 min dead time leave up to 20 min more |
| `bottom_analyser_late` | generic | Extra delay on the bottoms analyser (obs 1) | 6.667 | 13.33 | 20 | min | test only | the analyser's total delay runs 3 to 30 min [D5, US 5,464,504]; the design's 5 min cycle and 5 min dead time leave up to 20 min more |
| `column_pressure` | deviation | Shift of `pressure_offset` | ±0.02325 | ±0.0465 | ±0.06975 | of the pressure | dev, test | PHYSICS.md D1; pressure 'significantly affects' tray temperature [D3, Riggs]; a column floating 100 to 92 psig, summer to winter (Rossiter, Chemical Processing, 11 Dec 2018: [chemicalprocessing.com](https://chemicalprocessing.com/articles/2018/tis-the-season-to-save-energy)), 8 psi on 114.7 psia; the tray moves as Linsley's de-ethanizer (OGJ, 24 Mar 1997: [ogj.com](https://www.ogj.com/home/article/17241555/technology-new-simpler-equations-calculate-pressure-compensated-temperatures)) |

## Left out, and why

Drift (the transmitter's 0.04 C a year, TMT82 p. 16); actuator errors (reflux and boilup are flow controllers' setpoints, FC 2 and FC 3 [D4, p. 5], whose loops answer in seconds, McMillan 2012, under the 1 min step); the feed meter (no accuracy found, PHYSICS.md Readings); parameter spreads (ours.json gives none, and no cited spread was found for Column A's numbers).
