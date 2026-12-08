# overhead_crane: hidden plants

A hidden plant of `overhead_crane` is the design model with the errors below drawn in: `transfer.make_plant("overhead_crane", split, index, level)` builds one, and `transfer.catalogue("overhead_crane")` returns these entries. Level 0 is the design model. At levels 1 to 3 each plant draws every value once, up to the level's bound: a bound marked ± takes either sign, the others are one-sided. A range moves its field from the design value toward a point drawn in the sourced range: a third of the way at level 1, the whole way at level 3. Entries marked test only are a class the dev plants never show.

Each magnitude was set from its source before any controller ran on it. A source that gives one figure, or the top of a range, sets level 3, with levels 1 and 2 at one and two thirds of it. Bracketed tags such as [S08] are the sources of the task's `REALITY.md` and `PHYSICS.md`.

## The documented deviation

The design model hangs the load at the end of the rope as one pendulum (overhead_crane/PHYSICS.md, D1). On a real crane the rope ends at the hook block, and the payload hangs below it on its slings: a double pendulum with a second swing mode, which a shaper tuned to the rope's period does not target. US 8,235,229 B2 finds the second mode's frequency varying by 78 % across rigging lengths and mass ratios on a 6 m crane, where the first varies by 11 %, and the second weighs most when rope and rigging are about equally long and the payload is light against the hook [P229]. Here the observed rope carries the hook, and the payload hangs `rigging` metres below it, `mass_ratio` times the hook's mass. The camera still reads the rope's angle to the hook; the score and the trip read the payload. At no rigging the plant is the design model bit for bit, and a reset makes exactly the design model's draws, the sling hanging in line with the rope. It is a class only the test plants carry.

## Entries

| Entry | Kind | What it changes | Level 1 | Level 2 | Level 3 | Unit | Splits | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `sway_loop_delay` | generic | Extra delay on obs 3 (the camera's rope angle) | 0.06667 | 0.1333 | 0.2 | s | dev, test | the sway control's delay between set point and measured value, from the PLC's, drives' and sensors' processing and communication, 'between 50 ms and 200 ms for the SC integrated variant' (Siemens SIMOCRANE CeSAR standalone STS/GSU operating instructions 12/2014, 'Setting the time constant': [cache.industry.siemens.com](https://cache.industry.siemens.com/dl/files/030/108600030/att_825709/v1/CeSAR_standalone__STS_GSU__2014-12_en_en-US.pdf)); level 3 is its top, taken as the camera's angle reported late |
| `rigging` | deviation | Shift of `rigging` | 0.7667 | 1.533 | 2.3 | m | test only | the payload's slings below the hook, a double pendulum; level 3 the patent's example crane, rigging about 2.3 m on a 3.8 m cable ([patents.google.com](https://patents.google.com/patent/US8235229B2/en)) |
| `payload_ratio` | deviation | `mass_ratio` within 0.09 to 0.27 | 1/3 of the way | 2/3 of the way | the range | of the hook's mass | test only | the patent's test crane lifted 4.5 and 13.6 kg on a hook of about 50 kg, 0.09 and 0.27; the design value 0.27 ([patents.google.com](https://patents.google.com/patent/US8235229B2/en)) |

## Left out, and why

The position laser's bias (the Banner LT3's datasheet gives its repeatability only as a chart against distance, with no accuracy figure to cite); the drive's reversal switch, S08's 0.038 m/s (its effect grows as its threshold shrinks, so it has no magnitude that is 0 at the design model and grows by level); the camera's angle noise, the drive's speed reading and the hoist encoder (their design figures are ours, accepted by the owner on 2026-12-08, with no source to grade); a spread of the drive's speed loop or of the swing's damping (S08 identifies one crane, one figure each); rope stretch, which matters while hoisting, and no scenario hoists.
