# four_tank: hidden plants

A hidden plant of `four_tank` is the design model with the errors below drawn in: `transfer.make_plant("four_tank", split, index, level)` builds one, and `transfer.catalogue("four_tank")` returns these entries. Level 0 is the design model. At levels 1 to 3 each plant draws every value once, up to the level's bound: a bound marked ± takes either sign, the others are one-sided. A range moves its field from the design value toward a point drawn in the sourced range: a third of the way at level 1, the whole way at level 3. Entries marked test only are a class the dev plants never show.

`four_tank` is an Extra task: it is not scored, and its reference is the charter's kept rung (the PI), frozen as `data/reference/four_tank.json`. Each magnitude was set from its source before any controller ran on it, and each source was fetched twice (2026-12-07).

## The documented deviation

- **Pump gains (D2).** The design's pumps deliver `k v` at once, at Johansson's gains for the non-minimum phase point P+, 3.14 and 3.29 cm3/(V s). The same rig was identified at 3.33 and 3.35 at its other operating point, P-: the gain varies with the operating point (PHYSICS.md, D2). The hidden rig (`transfer.hidden.four_tank.PumpGainFourTank`) sets its gains `pump_gain_shift` of the way from P+'s to P-'s.

## Entries

| Entry | Kind | What it changes | Level 1 | Level 2 | Level 3 | Unit | Splits | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `h1_level_bias` | generic | Bias on obs 0 | ±0.001 | ±0.002 | ±0.003 | m | dev, test | the levels' radar: '± 0.12 in. (3 mm)' reference accuracy (Rosemount 5300 data sheet 00813-0100-4530 Rev KJ, p. 33 (https://www.emerson.com/documents/automation/73580.pdf)) |
| `h2_level_bias` | generic | Bias on obs 1 | ±0.001 | ±0.002 | ±0.003 | m | dev, test | the levels' radar: '± 0.12 in. (3 mm)' reference accuracy (Rosemount 5300 data sheet 00813-0100-4530 Rev KJ, p. 33 (https://www.emerson.com/documents/automation/73580.pdf)) |
| `h3_level_bias` | generic | Bias on obs 2 | ±0.001 | ±0.002 | ±0.003 | m | dev, test | the levels' radar: '± 0.12 in. (3 mm)' reference accuracy (Rosemount 5300 data sheet 00813-0100-4530 Rev KJ, p. 33 (https://www.emerson.com/documents/automation/73580.pdf)) |
| `h4_level_bias` | generic | Bias on obs 3 | ±0.001 | ±0.002 | ±0.003 | m | dev, test | the levels' radar: '± 0.12 in. (3 mm)' reference accuracy (Rosemount 5300 data sheet 00813-0100-4530 Rev KJ, p. 33 (https://www.emerson.com/documents/automation/73580.pdf)) |
| `gamma1_setting` | spread | Shift of `gamma1` | ±0.03 | ±0.06 | ±0.09 | - | dev, test | a hand-set split valve: 0.26 identified against 0.35 set on a replica rig identified against its nominal values (Andersen et al., arXiv 2212.04798, Table 1, https://arxiv.org/pdf/2212.04798) |
| `gamma2_setting` | spread | Shift of `gamma2` | ±0.03 | ±0.06 | ±0.09 | - | dev, test | a hand-set split valve, as gamma1 (the replica's second valve came within 0.003); at level 3 gamma1 + gamma2 stays under 1, so the zero stays non-minimum phase |
| `a1_outlet` | spread | `a1` within 6.312e-06 to 9.72e-06 | 1/3 of the way | 2/3 of the way | the range | m2 | test only | the outlet areas of a replica rig identified against its nominal values (Andersen et al., arXiv 2212.04798, Table 1, https://arxiv.org/pdf/2212.04798): 1.006 to 1.548 cm2 against 1.131, -11 % to +37 % |
| `a2_outlet` | spread | `a2` within 5.067e-06 to 7.803e-06 | 1/3 of the way | 2/3 of the way | the range | m2 | test only | the outlet areas of a replica rig identified against its nominal values (Andersen et al., arXiv 2212.04798, Table 1, https://arxiv.org/pdf/2212.04798): 1.006 to 1.548 cm2 against 1.131, -11 % to +37 % |
| `a3_outlet` | spread | `a3` within 6.312e-06 to 9.72e-06 | 1/3 of the way | 2/3 of the way | the range | m2 | test only | the outlet areas of a replica rig identified against its nominal values (Andersen et al., arXiv 2212.04798, Table 1, https://arxiv.org/pdf/2212.04798): 1.006 to 1.548 cm2 against 1.131, -11 % to +37 % |
| `a4_outlet` | spread | `a4` within 5.067e-06 to 7.803e-06 | 1/3 of the way | 2/3 of the way | the range | m2 | test only | the outlet areas of a replica rig identified against its nominal values (Andersen et al., arXiv 2212.04798, Table 1, https://arxiv.org/pdf/2212.04798): 1.006 to 1.548 cm2 against 1.131, -11 % to +37 % |
| `pump_gains` | deviation | `pump_gain_shift` within 0 to 1 | 1/3 of the way | 2/3 of the way | the range | of the way to P- | dev, test | D2: the rig's pump gains, 3.14 and 3.29 cm3/(V s) at P+ and 3.33 and 3.35 at P- (Johansson 2000, Table 2, as reproduced in arXiv 2304.04763, https://arxiv.org/pdf/2304.04763); a plant's sit anywhere between |

Observations: 0 to 3 the levels h1 to h4 (m). Actions 0 and 1 are the two pumps' voltages.

## Left out, and why

A pump's dead zone at low voltage and the pumps' lags (no figure found); the levels' delay (the rig's sensor type and lag are not found, PHYSICS.md D3); air in the tubes (D4, no figure).

## The reference on these plants

The reference, the charter's PI, runs on every plant from the same reset as
the design model, by RQMC, 256 episodes a plant
(`data/transfer/four_tank.json`). It costs 94.5 a step on the design model.
On the median plant it costs 2 to 10 % less than that, and on the worst plant
3.4 % more at level 1, 10 % at level 2 and 17 to 20 % at level 3. It never
trips, and no null policy beats it on the level-1 dev plants, so the record's
gates pass. The shipped expert, a decoupled PI, costs 132.6 on the design
model.
