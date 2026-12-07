# reactor: hidden plants

A hidden plant of `reactor` is the design model with the errors below drawn in: `transfer.make_plant("reactor", split, index, level)` builds one, and `transfer.catalogue("reactor")` returns these entries. Level 0 is the design model. At levels 1 to 3 each plant draws every value once, up to the level's bound: a bound marked ± takes either sign, the others are one-sided. A range moves its field from the design value toward a point drawn in the sourced range: a third of the way at level 1, the whole way at level 3. Entries marked test only are a class the dev plants never show.

Each magnitude was set from its source before any controller ran on it. A source that grades an error (an accuracy class, a fouling range) gives the three levels; a source that gives one figure sets level 3, with levels 1 and 2 at one and two thirds of it. Bracketed tags such as [S1] are the sources of the task's `REALITY.md` and `PHYSICS.md`.

## The documented deviation

The design model's boronmeter reads 20 min late but exact (reactor/PHYSICS.md, D7). Areva's patent gives the on-line meter a noise "of the order of 7%" [S12, US 8,489,338]. Here observation 7 carries that scatter, relative to the reading, with a fresh draw each control step.

## Entries

| Entry | Kind | What it changes | Level 1 | Level 2 | Level 3 | Unit | Splits | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `power_range_calibration` | generic | Bias on the power (obs 0) | ±0.006667 | ±0.01333 | ±0.02 | of rated | dev, test | SR 3.3.1.2: the channel is adjusted daily once the calorimetric exceeds it by more than 2 % RTP, so it runs up to that far off; NUREG-1431 Rev. 1 Bases B 3.3.1, pp. B 3.3-51, 52 ([osti.gov](https://www.osti.gov/servlets/purl/87030)) |
| `hot_leg_rtd_bias` | generic | Bias on the hot-leg temperature (obs 1) | ±0.07 | ±0.23 | ±0.32 | K | dev, test | levels 0.07, 0.23 (random sum) and 0.32 C (systematic sum), narrow-range RTD cross-calibration accuracy (NUREG/CR-5560, Hashemian, AMS, 1990, section 23.3, p. 148: [osti.gov](https://www.osti.gov/servlets/purl/7072109)) |
| `tavg_rtd_bias` | generic | Bias on the Tavg (obs 4) | ±0.07 | ±0.23 | ±0.32 | K | dev, test | levels 0.07, 0.23 (random sum) and 0.32 C (systematic sum), narrow-range RTD cross-calibration accuracy (NUREG/CR-5560, Hashemian, AMS, 1990, section 23.3, p. 148: [osti.gov](https://www.osti.gov/servlets/purl/7072109)) |
| `boration_valve_dead_band` | generic | Dead band on the boron flow valve | 0.01 | 0.05 | 0.08 | of span | test only | the boron flow's valve; levels 1, 5, 8 %; spec ≤1.0 % and new valves '5% and higher' (Nelson and Davey, EnTech, Pulp & Paper Canada, 1 Dec 1999, 'Dynamic performance': [pulpandpapercanada.com](https://www.pulpandpapercanada.com/control-valve-se-lection-how-big-an-issue-1000107186/)); 'the actual dead band was 8%' (McMillan, Control Global, 6 Nov 2012: [controlglobal.com](https://www.controlglobal.com/control/distributed-control/article/11380510/is-your-control-valve-an-imposter)) |
| `mtc_start_of_cycle` | spread | `alpha_coolant` within -1.80e-04 to -9.00e-05, drawn with `core_boron` | 1/3 of the way | 2/3 of the way | the range | 1/K | dev, test | ours.json alpha_coolant, -18 to -9e-5 1/K (the physics review's judgment), coupled with boron_worth: the most negative with the largest |
| `boron_worth_start_of_cycle` | spread | `boron_worth` within -1.09e-04 to -6.70e-05, drawn with `core_boron` | 1/3 of the way | 2/3 of the way | the range | 1/ppm | dev, test | ours.json boron_worth, -10.9 to -6.7e-5 1/ppm (BEAVRS hot zero power; NRC summaries at power), on alpha_coolant's draw |
| `mtc_end_of_cycle` | spread | `alpha_coolant_end` within -7.50e-04 to -4.50e-04 | 1/3 of the way | 2/3 of the way | the range | 1/K | dev, test | ours.json alpha_coolant_end, -75 to -45e-5 1/K |
| `boron_line_delay` | spread | `boron_delay` within 10 to 30 | 1/3 of the way | 2/3 of the way | the range | 30 s steps | dev, test | ours.json boron_delay, 10 to 30 steps: 5 to 15 min from the command to the core (REALITY.md [S2]), the plant's piping |
| `loading_stop_setpoint` | spread | `loading_stop` within 5.556 to 11.11 | 1/3 of the way | 2/3 of the way | the range | K | dev, test | ours.json loading_stop, 10 to 20 F under the program (C-16; a training card's 10 F is the design's) |
| `boronmeter_scatter` | deviation | Shift of `boron_meter_noise` | 0.02333 | 0.04667 | 0.07 | of the reading | dev, test | PHYSICS.md D7: 'noise of the order of 7%' (Areva US 8,489,338, Background: [patents.google.com](https://patents.google.com/patent/US8489338B2/en)), taken of the reading: the patent filters ln C |

## Left out, and why

Drift (NUREG/CR-5560's ±0.2 C RTD drift band builds over a cycle, not a day); the rods and the turbine's rate (stepped and computed commands, no valve); `restart_steps` and `floor_allowed` (a trip's price and a technical specification's time, which the score fixes); the flux difference's calibration bias (SR 3.3.1.3 lets the excore AFD run up to 3 % off the incore between calibrations, but the frozen score charges the band and its penalty clock on the true flux difference, where a real unit charges them on the indicated reading, and observation 15 reads the true state: a 2.8 % bias took the reference from 2.84 to 156 a step on edf_daily; dropped for 0.8.0 by the owner, both questions go to the first v2 batch). `boron_delay` is an int the core writes as a float: the reset casts it to int32, its only reader.
