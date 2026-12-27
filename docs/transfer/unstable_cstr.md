# unstable_cstr: hidden plants

A hidden plant of `unstable_cstr` is the design model with the errors below drawn in: `transfer.make_plant("unstable_cstr", split, index, level)` builds one, and `transfer.catalogue("unstable_cstr")` returns these entries. Level 0 is the design model. At levels 1 to 3 each plant draws every value once, up to the level's bound: a bound marked ± takes either sign, the others are one-sided. A range moves its field from the design value toward a point drawn in the sourced range: a third of the way at level 1, the whole way at level 3. Entries marked test only are a class the dev plants never show.

Each magnitude was set from its source before any controller ran on it. A source that grades an error (an accuracy class, a fouling range) gives the three levels; a source that gives one figure sets level 3, with levels 1 and 2 at one and two thirds of it. Bracketed tags such as [S1] are the sources of the task's `REALITY.md` and `PHYSICS.md`.

## The documented deviation

The design model is one perfectly mixed zone, [L4]'s perfectly mixed member (unstable_cstr/PHYSICS.md, D1). Caliani et al. model the Politeno autoclave [L1] with Chan et al.'s mixing model: each section is a perfectly mixed segment, 0.70 of its volume, followed by plug flow, and part of the flow leaving the section returns to its mixed segment, 0.15 and 0.30 of it in the two sections held at 513 K. Here the zone the thermocouple reads is the mixed share `1 - tail_share` of the vessel. Its outflow runs through a plug-flow tail where the polymerisation goes on as a batch on the initiator left, and the share `recycle` of the flow leaving the tail returns to the zone. The zone therefore sees a mixed inlet, the cold feed with the warmer recycle, over a shorter residence. A reset lines the plant out at its own steady state at the setpoint, with the initiator that needs, so no episode starts in a transient; the reference's initiator bias, set on the design model, is then off by what the mixing changes.

**What the mixing does to the zone's stability.** [L4] reports that imperfect mixing makes the vessel more stable. On this model a 1 K kick held open loop for 60 s grows to 1.79 K on the design model, 2.86 K with the tail alone, 2.04 K at recycle 0.15 and 1.31 K at 0.30 (2026-12-07). The mixed zone steadies only near the top of Caliani's recycle range; with less recycle it runs faster away than the perfectly mixed member. [L4]'s own model has no open copy to compare.

## Entries

| Entry | Kind | What it changes | Level 1 | Level 2 | Level 3 | Unit | Splits | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `zone_thermocouple_bias` | generic | Bias on the zone temperature (obs 0) | ±1.1 | ±1.5 | ±2.5 | K | dev, test | the zone at 240 C, the larger of each class's two terms: ASTM E230 special limits '±1.1 or ±0.4%' (Endress+Hauser TI00111R, PDF p. 9, [bdih-download.endress.com](https://bdih-download.endress.com/files/DLA/005056A500261EDFBFB741D8560379DB/TI00111REN_1725-00.pdf)), IEC 60584 class 1 '±1.5 °C (-40 to 375 °C)' and class 2 '±2.5 °C (-40 to 333 °C)' (Endress+Hauser TI00251T, PDF p. 8, [bdih-download.endress.com](https://bdih-download.endress.com/file/27de9692e42dffca83d7947e32ca98af/TI00251TEN_1625-00.pdf)) |
| `slow_zone_probe` | generic | First-order response on the zone temperature (obs 0), in series with the design's | 1.9 | 3.8 | 5.7 | s (time constant) | test only | a known high-pressure polyethylene probe's time constant 'reached after 7.7 seconds' (BASF, US 6,543,934 B1, FIG. 2 and 5, for plants at 500 to 5000 bar: [patents.google.com](https://patents.google.com/patent/US6543934B1/en)) against the design's 2 s lag; the extra 5.7 s taken as a first-order response in series with it |
| `initiator_pump_calibration` | generic | Scale of `I_f_max`: the pump delivers its command times 1 + v | ±0.01 | ±0.02 | ±0.03 | of rate | dev, test | the pump delivers its command times 1 + v: API 675's steady-state accuracy ±1 % at level 1 and linearity ±3 % of rated capacity at level 3, as Wanner's metering glossary states them (pp. 4-5, [wannerpumps.com](https://wannerpumps.com/wp-content/uploads/partner-portal/us-documents/technical-misc/hcms-glossary-03-10.pdf)) |
| `plug_flow_tail` | deviation | Shift of `tail_share` | 0.1 | 0.2 | 0.3 | of the vessel | dev, test | PHYSICS.md D1: Caliani et al. fit Chan et al.'s mixing model to the Politeno autoclave [L1, p. 5, [skoge.folk.ntnu.no](https://skoge.folk.ntnu.no/prost/proceedings/icheap8-pres07/icheap8webpapers/191%20Caliani.pdf]), the mixed segment 'of 0.70 for all sections', so up to 0.30 of the vessel in plug flow |
| `zone_recycle` | deviation | Shift of `recycle` | 0.1 | 0.2 | 0.3 | Q_rec / (Q + Q_rec) | dev, test | PHYSICS.md D1: Caliani et al. fit Chan et al.'s mixing model to the Politeno autoclave [L1, p. 5, [skoge.folk.ntnu.no](https://skoge.folk.ntnu.no/prost/proceedings/icheap8-pres07/icheap8webpapers/191%20Caliani.pdf]), recycle ratios '0.15, 0.30, 0.15, 0.15 and 0.05', 0.15 and 0.30 in the sections held at 513 K; level 3 the largest |

<!-- transfer record: generated by `python scripts/record_transfer.py pages` from data/transfer/unstable_cstr.json; edit the record, not this section -->
## Record figures

`data/transfer/unstable_cstr.json` (commit `0fbd8058`) holds the reference's certified value on the design model and on every plant, eight per split and level: method `auto` (`certified.AUTO`'s pick for each scenario), 256 episodes a scenario, 8 replicates where the pick is RQMC. On the design model the reference costs 0.007827 ± 1.8e-05 a step. A gap is a plant's cost less the design model's on the same random numbers, as a share of that design value; the worst plant is the worst of the eight.

### The catalogue

Dev plants carry instrument, actuator and dynamics errors; test plants carry the same classes, with entries dev never shows. 5 of 5 entries rest on a published figure for this case.

### The reference on the plants

| Split | Level | Median gap | Worst plant's gap | Worst trip rate | Plants that trip |
| --- | --- | --- | --- | --- | --- |
| dev | 1 | +764 % | +5 907 % | none | none |
| dev | 2 | +1 830 % | +11 020 % | none | none |
| dev | 3 | +11 738 % | +12 145 % | none | none |
| test | 1 | +1 195 % | +5 420 % | none | none |
| test | 2 | +5 661 % | +12 145 % | none | none |
| test | 3 | +11 493 % | +12 145 % | none | none |

Test-split figures are exploratory until the confirmation on a fresh test seed ([the track page](../transfer-track.md#the-test-results-are-exploratory-for-now)).

The gates, on the level 1 dev plants, reported and never tuned: the reference trips on 0.00 % of episodes on its worst plant, against 1 in 30 allowed (passes); null policies that beat it at the median plant: none (passes).

Lines in the record: `nothing`, `null: constant 0.0`, `null: constant 0.5`, `null: constant 1.0`, `null: table`, `reference`. Run on the level 1 dev plants only: `nothing`, `null: constant 0.0`, `null: constant 0.5`, `null: constant 1.0`, `null: table`.

The record is stale: `catalogue`, `env`, `expert`, `mpc`, `operators`, `reference` changed since it was run (`transfer.report.stale`), so these figures wait for a re-record.
<!-- /transfer record -->

## The reference on these plants

The record (`data/transfer/unstable_cstr.json`, rqmc as AUTO picks it, 256 episodes in 8 replicates a scenario) runs the reference on the design model, where it costs 0.007827 ± 1.8e-05 kg a step, and on every plant. The gap is the plant's cost less the design's on the same random numbers, as a share of the design's; the worst is the worst of the eight plants. Off grade is the share of the design production the median plant loses. On the level 1 dev plants the reference trips on 0.00% of episodes on its worst plant (the gate allows 1 in 30), and no null policy beats it at the median.

| Split | Level | Off grade, median plant |
|---|---|---|
| dev | 1 | 7.1 % |
| dev | 2 | 15.8 % |
| dev | 3 | 96.6 % |
| test | 1 | 10.6 % |
| test | 2 | 47.0 % |
| test | 3 | 94.6 % |

**The worst figure saturates.** At dev level 3 and test levels 2 and 3 the worst plant is off grade 99.9 % of the time, at the cost of the constant 0 demand, a cold reactor. The +12 145 % on those rows is that ceiling, not a measure of how far the plant moves the reference, so the worst column cannot rank plants or policies there: read the median, and the count of plants off grade more than 90 % of the time (below).

No plant trips. The gaps are large as shares because the design loses so little: there the reference keeps the zone off its band 0.8 % of the time, so the median level 1 dev plant, off grade 7.1 % of the time, is a gap of +764 %. Two entries drive them.

**The thermocouple's bias.** The reference holds the reading at the setpoint, so the zone sits the bias away from it, and the reading's noise and the loop's swings carry it past the band's edge more often. On dev plant 0 at level 1, a bias of 0.63 K keeps the zone off grade 13.7 % of the time in the normal scenario, and 4.7 % with the bias zeroed (4 seeds, 2026-12-08). A bias past 1 K, the band itself, keeps it off grade all the time (below).

**The plug-flow tail.** The reset lines the plant out at its own steady state: on dev plant 6 at level 3, a tail of 0.27 needs the initiator pump at 74 % of its range. The reference's first step sets its initiator bias, 44 %, frozen on the design model, whatever the reset left. With no tail the zone dips 9 K and comes back, and with a tail of 0.15 it dips 24 K and comes back. With a tail of about 0.2 or more the mixed zone is small enough to cool past ignition within 30 s, and full initiator no longer relights it. The zone then sits at the feed temperature, 353 K, for the rest of the episode: off grade every second, without a trip. On that plant the zone is off grade 99.9 % of the time as drawn, and also with the bias or the recycle zeroed, but 4.9 % with the tail zeroed (normal scenario, 4 seeds, 2026-12-08). A policy that starts from the initiator the reset reports (observation 1) avoids the quench.

At level 3 the two leave five of the eight plants off grade more than 90 % of the time on each split (95 to 100 % of the time on dev, 91 to 100 % on test). The five dev plants each carry a tail over 0.25 or a bias over 1 K, three of them both. On the test split they are five of the six plants with a bias over 1 K, one of them with a tail of 0.30.

## Left out, and why

The thermocouple's drift (no in-service rate found); the operating pressure (the Repsol Sines autoclave's grades run at 1250 to 1950 barg [L2, Table 1, PDF p. 37], but an operator sets and reads a grade's pressure, so it is no hidden error: records before transfer v2 drew it as a spread, audit s2r-20); extra reading noise (no figure beyond the design's 0.5 K); the six literature kinetic sets of [L2, Table 4] as a spread (their propagation constant at 513 K spans fifty times, and the thesis gives their units three ways, so they need the original papers first); the initiator's efficiency and the mixture's heat capacity (ours, no family range: ours.json); the events and the 1 K band (the scenarios' and the job's).

A thermocouple at standard tolerance can read the zone more than the score's 1 K band off. On such a plant a controller holding the reading at its setpoint makes polymer off grade all the time: at level 1 on about one plant in eleven, at level 3 on three in five. That is the band the job defines, not a defect of the plant.
