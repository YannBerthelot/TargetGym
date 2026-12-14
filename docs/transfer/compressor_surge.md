# compressor_surge: hidden plants

A hidden plant of `compressor_surge` is the design model with the errors below drawn in: `transfer.make_plant("compressor_surge", split, index, level)` builds one, and `transfer.catalogue("compressor_surge")` returns these entries. Level 0 is the design model. At levels 1 to 3 each plant draws every value once, up to the level's bound: a bound marked ± takes either sign, the others are one-sided. A range moves its field from the design value toward a point drawn in the sourced range: a third of the way at level 1, the whole way at level 3. Entries marked test only are a class the dev plants never show.

Each magnitude was set from its source before any controller ran on it. A source that grades an error (an accuracy class, a fouling range) gives the three levels; a source that gives one figure sets level 3, with levels 1 and 2 at one and two thirds of it. Bracketed tags such as [S1] are the sources of the task's `REALITY.md` and `PHYSICS.md`.

## The documented deviation

The design model takes the plenum's speed of sound at suction temperature (compressor_surge/PHYSICS.md, D3). The plenum holds gas the compressor has just compressed, at least as warm as isentropic compression leaves it, 23.7 K above suction on the rated peak. A warmer gas has a faster speed of sound, so the plenum's compliance falls and the Helmholtz frequency rises, about 4 % on the peak. Here the plenum carries the share `plenum_heating` of that isentropic rise, at the header pressure each step starts from; level 3 carries all of it, a lower bound on a real compressor's, whose compression is less than isentropic.

## Entries

| Entry | Kind | What it changes | Level 1 | Level 2 | Level 3 | Unit | Splits | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `header_pressure_bias` | generic | Bias on the header pressure (obs 0) | ±0.02 | ±0.07 | ±0.1 | kPa | dev, test | levels the 3051C's reference accuracy (0.04 %), total performance (0.14 %) and 10-year stability (0.2 %, of the upper range limit, taken on the span) on the 0 to 50 kPa span; Rosemount 3051 PDS 00813-0100-4001 Rev. WI: 3051C reference accuracy '± 0.04% of span' (PDF p. 76), total performance 0.14 % of span and stability '±0.2% of URL for 10 years' (p. 78), [emerson.com](https://www.emerson.com/documents/automation/product-data-sheet-rosemount-3051-pressure-transmitter-en-73134.pdf) |
| `header_pressure_delay` | generic | Extra delay on the header pressure (obs 0) | 0.03333 | 0.06667 | 0.1 | s | dev, test | C10, pp. 29-30: 300 to 400 ms acceptable on pressure, against the design's 0.3 s lag; the extra 100 ms taken as dead time |
| `suction_flow_bias` | generic | Bias on the suction flow (obs 1) | ±0.1226 | ±0.2146 | ±0.2452 | kg/s | dev, test | percent of the 12.26 kg/s established flow: a newly calibrated orifice '1% or so' (Liptak, Control Global, 12 Apr 2021, [controlglobal.com](https://www.controlglobal.com/articles/2021/orifice-flowmeter-inaccuracies)), a compact conditioning orifice '±1.75% of flow rate' and option P ±2.00 % (Rosemount 3051 PDS, PDF p. 77, as above) |
| `recycle_valve_dead_band` | generic | Dead band on the recycle valve | 0.002 | 0.02 | 0.1 | of span | test only | anti-surge valves: dead band and resolution 'must be minimized to less than 0.2%', and on-off valves posing as throttling valves show '2 to 10% deadband and resolution' (McMillan, Compressor Surge Modeling and Control, AIChE Spring Meeting 2019, PDF p. 5, [emersonautomationexperts.com](https://www.emersonautomationexperts.com/wp-content/uploads/2019/04/2019-AIChE-Spring-Mtg-Compressor-Surge-Modeling-and-Control.pdf)) |
| `slow_recycle_valve` | spread | `valve_lag` within 0.15 to 0.3 | 1/3 of the way | 2/3 of the way | the range | s | dev, test | ours.json valve_lag: the dead time before the valve moves, inside C7's 150 to 300 ms; the design's 0.15 s is the lower end |
| `surge_line_spread` | spread | `line_shift_max` within 0.026 to 0.07 | 1/3 of the way | 2/3 of the way | the range | of the map's surge flow | dev, test | C14: the true surge line 2.6 to 7 % off the map at low suction pressure (PHYSICS.md, line_shift_max); the design draws within 5 % |
| `plenum_discharge_temperature` | deviation | Shift of `plenum_heating` | 0.3333 | 0.6667 | 1 | of the isentropic rise | dev, test | PHYSICS.md D3: the plenum's gas is at least isentropically warmer than suction, 23.7 K on the rated peak; level 3 carries the whole isentropic rise, a lower bound on a real compressor's |

## The reference on these plants

The record (`data/transfer/compressor_surge.json`, AUTO: rqmc+anti on normal days and rqmc on the approaches, 256 episodes in 8 replicates a scenario) runs the reference on the design model, where it costs 3.116 ± 0.0018 a step, and on every plant. The gap is the plant's cost less the design's on the same random numbers, as a share of the design's; the worst is the worst decile of the eight plants. On the level 1 dev plants the reference trips on 0.00% of episodes on its worst plant (the gate allows 1 in 30), and no null policy beats it at the median.

| Split | Level | Median gap | Worst gap | Trips |
|---|---|---|---|---|
| dev | 1 | +0.24 % | +0.89 % | 0.00% |
| dev | 2 | +0.70 % | +1.06 % | 0.00% |
| dev | 3 | +0.92 % | +1.54 % | 0.00% |
| test | 1 | +0.71 % | +1.11 % | 0.00% |
| test | 2 | +3.08 % | +5.17 % | 0.00% |
| test | 3 | +12.09 % | +15.14 % | 0.00% |

No plant trips. On the dev plants, which carry the instruments, the valve's dead time, the surge line's spread and the plenum's heating, the gap stays within +1.6 %. The test plants add the recycle valve's dead band, and at level 3 their gap follows it: +4.1 % at a 1.1 % dead band, +7 to +9 % at about 3 %, and +12 to +15 % at 6 to 9 %, where McMillan's on-off valves posing as throttling valves sit. The reference's anti-surge loop holds its margin through a sticking valve only by recycling more.

The record was re-run on the fixed evaluator (2026-12-08), whose scripted reset now gives a policy its true first reading. Only the shipped expert's line moved, since its first move reads that reading: its largest move is 2.12 standard errors, on dev plant 3 at level 3. The reference's line and the nulls are unchanged, so the figures above and the gates stood.

The record was run again on 2026-12-14, after the expert's speed loop was re-tuned on the recorded stack and the reference re-frozen with the same law. It runs AUTO, so normal days now take antithetic pairs, and the reference's design cost moved from 3.111 ± 0.0065 to 3.116 ± 0.0018, within one standard error of the old record. Its gaps move by 0.06 points at most, and both gates still pass. The expert's line moved with its gains, for example from 3.855 to 3.821 a step on the design model.

## Left out, and why

The flow transmitter's extra delay (C10's 200 ms at most against the design's 150 ms lag adds 50 ms, under half a step, which a plant's delay rounds to nothing); extra reading noise (no figure beyond the design's own); the drive's speed reading (no accuracy found); the speed setpoint's resolution (none found); `demand_range` and `demand_ramp_s` (the scenarios'); the score's prices and the control line (the job's definition).
