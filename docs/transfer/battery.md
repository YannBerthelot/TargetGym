# battery: hidden plants

A hidden plant of `battery` is the design model with the errors below drawn in: `transfer.make_plant("battery", split, index, level)` builds one, and `transfer.catalogue("battery")` returns these entries. Level 0 is the design model. At levels 1 to 3 each plant draws every value once, up to the level's bound: a bound marked ± takes either sign, the others are one-sided. A range moves its field from the design value toward a point drawn in the sourced range: a third of the way at level 1, the whole way at level 3. Entries marked test only are a class the dev plants never show.

`battery` is an Extra task: it is not scored, and its reference is the charter's kept rung (the PI), frozen as `data/reference/battery.json`. Each magnitude was set from its source before any controller ran on it, and each source was fetched twice (2026-12-07).

## The documented deviation

- **Capacity fade.** The design's cells hold their nameplate 280 Ah for life (PHYSICS.md, section 8). Fielded units lose 2 to 3 points of capacity a year. The hidden unit (`transfer.hidden.battery.FadedBattery`) runs with its cells and its energy `capacity_fade` points (%) short of nameplate. It keeps as many cells, and its BMS knows the faded capacity. The fade stops at 25 points, the sources' field fade over a long service: a unit holding this 1.38 MWh contract both ways needs at least 71 % of nameplate. The 65 % end of life one supply contract names describes a unit that would re-declare a smaller contract, another job.

## Entries

| Entry | Kind | What it changes | Level 1 | Level 2 | Level 3 | Unit | Splits | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `power_meter_bias` | generic | Bias on obs 3 | ±0.002752 | ±0.00688 | ±0.01376 | MW | dev, test | IEC 62053-22:2003, Table 4: class 0.2S ±0.2 %, class 0.5S ±0.5 % and ±1.0 % under 5 % of rated current, of the 1.376 MW contracted power |
| `cell_temperature_bias` | generic | Bias on obs 2 | ±0.5 | ±0.75 | ±1 | K | test only | Vishay NTCLE317E4103SBA (document 29216, p. 1, https://www.vishay.com/docs/29216/ntcle317e4103sba.pdf): ±0.5 C from 25 to 85 C at level 1, ±1.0 C over its range at level 3, level 2 between |
| `capacity_fade` | deviation | `capacity_fade` within 0 to 25 | 1/3 of the way | 2/3 of the way | the range | points of nameplate (%) | dev, test | the documented deviation: fielded units lose 2 to 3 points of capacity a year (Figgener et al., Nature Energy 9 (2024) 1438), a 50 MW-class system's median bank 4.4 in two years (Mun, Noh and Lee, Energies 18 (2025) 5640): 25 points over a long service. A unit holding this 1.38 MWh contract both ways needs 71 % of nameplate; one faded further, toward the 65 % end of life of a Tier-1 contract (Jehle, pv magazine USA, 13 Nov 2026), would re-declare a smaller contract, another job |

Observations: 2 cell temperature (C), 3 metered power (MW). The action is the Operational Baseline.

## Left out, and why

The BMS's state-of-charge error (the design already draws it, `soc_error_std`, from the field's ±15 %, and its scenarios widen it); the frequency meter (NESO allows a 1 mHz margin of error, and the plant's response reads the true signal); the cells' voltage reading (no figure checked).

## The reference on these plants

The reference, the charter's PI, runs on every plant from the same reset as
the design model, by RQMC, 256 episodes a scenario
(`data/transfer/battery.json`). Its certified method puts mirrored pairs on
the price days (`certified.AUTO`); the record runs plain RQMC there until
`record_transfer` takes such methods. It costs GBP 1.80e-3 a 1 s step on the
design model.

| Split, level | Gap at the median plant | Gap on the worst plant |
| --- | --- | --- |
| dev, 1 | +0.4 % | +1.1 % |
| test, 1 | +0.4 % | +1.1 % |
| dev, 3 | +20.0 % | +80.7 % |
| test, 3 | +8.1 % | +81.2 % |

It never trips. No null policy beats it on the level-1 dev plants, so the
record's gates pass, though by little: a zero baseline (the null "constant
0.5") costs 3.6 % more on the median plant, and 3.1 % more on the design
model.
