# PWR load follow: plant reality record

This record describes how pressurised-water reactors of the large Western family
(EDF's 900 to 1450 MWe units, Westinghouse 2 to 4-loop plants and their licensees)
follow load: what operators read, what they move, which limits they keep and what a
day of load follow looks like. It pools sources across the family (charter rule 19),
listed at the end as [S1] to [S24] (no S5) and [ST1] to [ST4]. EDF practice is the
frame; a Westinghouse figure is used where EDF's was not found, and says so. Numbers
read off a figure are labelled "read from fig. N".

## 1. The job

Follow the grid's load plan through the day, keeping the average coolant temperature
on its program and the axial offset inside its band, at the least lost output and
wear. Rods are fast but tilt the power; boron barely tilts it but arrives late
[S1, annex II-3; S2, section 2.2]. How fast the unit can follow is the family's
struggle: operators "strive to quickly return to higher power levels once electricity
prices become profitable again. Unfortunately, this is not always easy or possible to
achieve, as flexibility can be limited by the core control system" [S2, section 1.1].

## 2. What operators read

- **Power and delta I.** Ex-core detectors in two sections give power and delta I,
  the top minus bottom power over rated; the axial offset is delta I over power
  [S3, eqs. 2 and 3; S11].
- **Tavg and its program.** The rods' controller compares Tavg with a program in
  load [S6; S2, section 2.2].
- **Boron.** An on-line boronmeter, "provided after a significant delay, of the
  order of some twenty minutes", with noise "of the order of 7%" [S12]. A newer
  vendor meter claims under a minute [S13].
- **The plan.** The dispatch's load plan is known in advance [S2, section 1].
- **Xenon.** Operators plan dilution with a xenon tool run on the power history
  [S2, section 1]; the history is theirs to read.
- **The offset's penalty time.** The process computer accumulates the penalty
  deviation time, "that allows the operator to assess the status of the penalty
  deviation time", and alarms past 1 h in the previous 24 h [ST1, B 3.2.3A-1].
- **The core's burnup.** Results "can vary significantly from one transient to
  another, depending on ... the reactor core history and the fuel burnup"
  [S2, section 1.2]; the target flux difference and its band are given by burnup
  [ST1, B 3.2.3A-3]. That operators read their core's point in its cycle off a
  display: not found, taken as known to them.

## 3. What they move, and in which mode

- **Mode A (EDF, and the Westinghouse procedure).** One black group on Tavg; the
  operator "must manually adjust the boron concentration" to keep the rods from
  moving too far [S2, section 2.2]. The black rods move only "if |Δθ| > 1.6°C"
  [S1, annex II-5.1]. Westinghouse: rods on Tavg, "Flux difference limits should be
  maintained by boration" [S7].
- **Rod speed program (Westinghouse).** 1.5 F dead band, 8 to 72 steps/min [S6].
- **Boron.** Dilution about 10 kg/s and boration about 3 kg/s; 5 to 15 min from the
  command to the core [S2, section 2.2].
- **Mode G** (48 of EDF's 56 units) uses grey and black power-shimming groups plus an
  R group in a 27-step band [S14]. Not modelled; recorded in
  docs/proposals/reactor-coupling.md.
- **The turbine.** One operator runs the core and another the turbine island, who
  "has to set the power target and the power variation rate of the turbine according
  to the grid dispatcher instructions" [S2, section 1.2]. The reactor's power "will
  naturally follow the turbine power until they balance out again" [S2, section 2.1].
- **The turbine's valves.** A turbine's rating is guaranteed short of its valves
  wide open: Wolf Creek's heat balances are at the manufacturer's guaranteed rating
  and at valves wide open, 105 % of the manufacturer's guaranteed rating, and
  River Bend and Clinton give valves wide open as 105 % of rated steam flow [S19].
  For a condensing turbine the flow against its design flow is the inlet pressure
  against its design pressure, times the square root of the inverse temperature
  ratio (Stodola's cone law with a negligible outlet pressure) [S18]. Saturated
  steam is at 5.503, 6.417, 7.442 and 8.588 MPa at 270, 280, 290 and 300 C [S20].
  So a unit whose Tavg runs under its program, on colder steam, cannot take its
  full load.
- **What boron allows through the cycle.** "The effectiveness of dilutions decreases
  over the fuel burnup cycle because the boron concentration of the primary coolant
  is gradually reduced to counterbalance uranium depletion (the lower the boron
  concentration, the less boron is removed for a given volume of injected fresh
  water). Therefore, in Mode A, the maximum turbine power variation rate is
  theoretically limited to 1-2 %NP/min at the beginning of the fuel cycle and only
  0.1-0.3 %NP/min at 80 % of the fuel cycle. Flexibility is often even more limited
  in practice, since the operator can struggle to control the AO properly"
  [S2, section 2.2].
- **What a predictive assistant gains** on Mode A, on simulators [S2, section 3.2]: a
  shorter return to full power at 80 % of the cycle, "by gradually increasing the
  turbine power variation rate as the xenon concentration decreases"; axial
  oscillations cancelled about 50 % faster by steering the iodine imbalance, which
  "cannot be measured"; and about 25 % less water and boron injected over a daily
  cycle by relaxing the offset's limits at low power. These are the room the family
  documents, not a claim about any agent.

## 4. Limits

| limit | kind | form | sources |
|---|---|---|---|
| axial offset | band, penalty clock and outer limits | the flux difference, delta I in % of rated power, within 5 % of a target that scales with power (EDF's +-0.05 [S1, annex II-4.3]; Krsko's +-5 % [S3]; the standard's figure shows the band 10 % wide at every power). Outside it, penalty time accumulates a minute a minute at 50 % of rated power and above and half a minute a minute from 15 % to 50 %; 1 h in the previous 24 h is allowed, then the unit must be under 50 % within 30 min. At 90 % and above the flux difference must be inside the band: 15 min to restore it, then 15 min to be under 90 %. From 50 % to 90 % it must also stay inside the acceptable operation limits, which a plant's core report gives; the standard's figure, "for illustration only", draws them from 11 % at 90 % power to 31 % at 50 % | ST1, B 3.2.3A and Figure B 3.2.3A-1 |
| Tavg minimum for criticality | timed | 15 to 30 min to restore in the family's specifications (older custom specs 15 min, STS 3.4.2 30 min, from the reviewer's memory, not opened) | review |
| rod insertion limit | timed | straight lines in power; KAIST's lead gives 22 % of the bank in at full power to 78 % at half; 2 h to restore (STS 3.1.6, from memory) | S4, review |
| power, fuel, hot leg | trip | reactor protection | general |

- **The turbine loading stop on low Tavg (C-16).** In a rapid loading, a drop in
  the coolant's temperature is sometimes used to raise the core's power, when the
  rods are not deep enough to supply the reactivity and the boron is too slow: the
  turbine keeps loading past the rods' full withdrawal, and a dilution afterwards
  recovers the temperature. Interlock C-16 bounds that drop. It compares the
  coldest loop's Tavg with the reference programmed from the turbine's impulse
  pressure and stops the turbine's loading once the drop reaches its setpoint, so
  that the cooling stays clear of the cooldown accident's limits; loading resumes
  once the dilution has raised the temperature [S21, read in full]. The report
  gives no setpoint. A training card for a plant it does not name gives two
  conditions for C-16, Tavg at or under 552 F or Tavg 10 F under Tref [S22,
  opened]; its vocabulary is a newer design's, so the number is flagged, and it is
  the tighter of the figures seen: a 1982 demonstration at Tihange gained 230 MWe
  on a 9 K drop, and units count the return on colder water as a design
  transient, 2,000 over a unit's life [S23, search summaries]. The plant carries
  the stop at 10 F under the program (PHYSICS.md section 1 and D14).

- **The steam side bounds a hot primary.** The steam generators' safety valves
  protect the secondary side from overpressure and are the heat sink when the
  condenser is not: heat the reactor makes beyond what the turbine takes raises
  the steam's pressure until they open, and they are sized to hold it under 110 %
  of the steam generators' design pressure, on staggered set pressures so that
  only the valves needed lift [ST1, Bases B 3.7.1, read in full].
  The atmospheric valves below them are for cooldown and are opened by hand [ST1,
  Bases B 3.7.4]. The condenser steam dump (40 % of the full-load steam) acts on
  Tavg over its reference only once a load rejection has unblocked it, a 10 %
  step or 5 %/min sustained, and the control system is designed to take 10 %
  steps and 5 %/min ramps with no steam dump and no relief [S21, 7.7.1.8 and
  7.7.1.1]. The lowest valve's set pressure is 1176 psig at North Anna 1 and V.C.
  Summer [S24, search summaries], units whose no-load Tavg is this plant's 557 F;
  Indian Point 2's is 1065 psig, an older design's. The plant carries one bank at
  1176 psig (PHYSICS.md section 1 and D10).

## 5. Costs

- Lost production at $80 to $100/MWh on 1 GWe [owner's range].
- A scram's restart: Doel-3 ran 18 h at reduced power after a 6 h scram [S15];
  APR1400 restart windows run 22 to 70 h with dilution rate and burnup [S16].
- Effluent treatment: US plants paid $0.15 to $0.60 a gallon to process liquid
  radwaste in 2005, typically under $0.25 all included (EPRI 1011728, pp. 3-4 and
  3-15), $0.040 to $0.159 per kg; the task's $0.0628 is inside.
- Rod wear: no price per rod step found, only the mechanisms' design lives
  (AP1000's 9 million steps, from a search summary; the U.S. EPR's prototype tests
  ran 3 million steps and 6 million more, FSAR Tier 2 section 3.9.4.4). The task
  prices a step at $0.
- Lost output's price: PJM's 2022 real-time load-weighted average, $80.14/MWh,
  against $75.35 to $75.44 day-ahead (IMM report to the Members Committee, January
  2023, slides 12 and 13); Germany's day-ahead averaged EUR 78.51/MWh in 2024 and
  EUR 95.18 in 2023 (Bundesnetzagentur, 3 January 2025).

## 6. A day of load follow

| shape | ramp | hold | source |
|---|---|---|---|
| 100-50-100 | 2 %/min (Mode A 1 to 2 %/min at the start of a cycle) | plateaus of at least 2 h, at most two deep moves a day | S1, section 2.2.4 and annex II-4.3; S2, section 2.2 |
| 100-50-100 | about 8 %/h, no hold | none | S3, section 3 (day 1) |
| 100-75-100 | about 4 %/h, no hold | none | S3, section 3 (day 2) |
| return from 50 % | 3 to 5 %/min (EUR); 5 %/min from 50 % | | S3 quoting the EUR; S8 |
| baseload with frequency control | none | | S1, section 2 |

Through a day of 100-50-100 at 8 %/h, bank D travels from 225 to about 190 steps
while delta I stays inside +-5 % (read from figs. 3 and 6), and xenon reads 110
against 96 at full power at the 50 % point (read from fig. 5) [S3]. Xenon peaks
about 6 h (S9) to 7 to 8 h (S10) after a reduction.

## 7. How often each day comes

EDF's units spend, per unit and year, 1400 h in frequency regulation, 250 h in load
following (7.1 TWh) and 41 h in short hot shutdowns; about 4 % of available
generation goes unproduced for modulation [S17, slide 7]. An EDF load-follow day is
off full power for about 6.3 h, so 250 h is about 40 days a year, 11 % of days. The
task weighs baseload days (with frequency control) at 0.892 and the five load-follow
days at 0.0216 each, an equal split that no source gives (ours).

## 8. The stream: regimes, restarts and the cycle

Searched for the continuing plant (docs/proposals/long-strata.md, S1 and R8). A
figure counts when it was read twice on separate fetches; "seen once" marks the
rest.

- **The offset's allowance is a rolling day.** Westinghouse's CAOC bases: between
  50 % and 90 % of rated power the flux difference may sit outside its target band
  for "a 1 hour cumulative penalty deviation time limit, cumulative during the
  preceding 24 hours", alarmed past "1 hour in the previous 24 hours"; below 50 %
  the time counts half [ST1, B 3.2.3A]. The task's clock looks back 24 h and
  counts by the power as these bases state it (section 4).
- **How load-follow days come.** EDF's units load-follow 250 h a year [S17]; units
  stood at their minimum on weekend nights "and sometimes longer", and one made two
  variations a day down to 20 % [S17, slides 4 and 5]. How many days in a row a unit
  load-follows, and the gaps between: not found. Seen once: downward modulation now
  comes more at midday in spring and summer, historically more at night and at
  weekends (RTE, 2025); day-ahead programmes are due the day before at 16:30 (CRE
  deliberation 2024-45), which would make a day's notice hours rather than the
  task's 0.5 to 2 h. The stream keeps the day as a 24 h regime and the window's
  notice, ours, and delivers one day a load-follow visit, so EDF's 39.5 days a year
  (PHYSICS.md, the stream).
- **Load following through the cycle.** EDF's units keep the full range, an 80 %
  amplitude down to 20 % of rated power, up to 90 % of the normal cycle, and only
  the floor rises after [S17, slides 6 and 12]. Seen once: past about 90 % of the
  cycle units take part only in frequency control (World Nuclear Association); EDF's
  1300 MWe campaigns went from 12 to 18 months; below about 100 ppm boron, removal is
  too slow to follow xenon (US 4,432,930). So the task's core sits anywhere in the
  first 90 % of its cycle, and a stream's core burns through that range and then
  refuels (PHYSICS.md section 4).
- **Restart after a trip.** Restart times as in section 5 [S15; S16]. After a
  refuelling outage most plants ramp at 10 to 30 % an hour below about 20 % of rated
  power and 3 % an hour above it [ST2]; Exelon's plants about 15 % an hour below the
  threshold and at most 3 % above, with 0.5 % an hour recommended from 75 to 100 %
  [ST3]. Seen once: for EDF, time shut down leaves the fuel's damage margin where it
  was, so a mid-cycle trip does not restart the conditioning (IRSN 2023-00018). The
  post-trip state operators restart from: not found. The restart's xenon is the
  plant's own zero-power decay over the lump's time (PHYSICS.md section 4).
- **The return to power after a trip.** Doel-3's return after its 6 h scram was
  held at 15 % of rated power, because the xenon
  built while it was down put the axial offset off its band, and the unit ran 18 h
  at reduced power before it reached full power again [S15]. APR1400's restart time
  of 22 to 70 h runs from the scram to the withdrawal of the rods for the restart:
  the earliest restart that keeps the core critical over the next five days at a
  given dilution rate, 69.6 h at 0.1 ppm/h [S16]. KEPCO NF's fuel conditioning
  guideline ramps at 3 %/h above a 50 % threshold (2 to 4 %/h tested) and finds
  that the rate below the threshold does not matter to the fuel (5 to 50 %/h
  tested) [ST4]. All three were read twice. Seen once: typical limits of 3 to 4 %/h
  above a threshold of 20 to 40 % (EPRI TR-112140-V2, a search summary). Ramp
  limits written for a trip rather than a startup: still not found, so the task
  uses the startup limits.
- **Not found.** EDF's critical boron at the start and end of a cycle; post-trip
  ramp limits specific to a trip. NRC, OECD-NEA, IAEA and some EDF documents could
  not be opened by an automated reader.

### Sources for section 8

- [ST1] US NRC, NUREG-1431 Rev. 3.0, Standard Technical Specifications,
  Westinghouse Plants, Bases B 3.2.3A, pp. B 3.2.3A-1 to -8, with Figure B 3.2.3A-1
  on the last (copy at
  https://naygn.org/wp-content/uploads/2013/09/PWR-TS-Basis.pdf). Read again on
  2026-11-15, twice, the figure off the rendered page.
- [ST2] EPRI 1000847 (2001), report summary: power ascension after refuelling.
- [ST3] EPRI 1012915 (2006), summary and section 1: fuel reliability and power
  ascension rates.
- [ST4] Lee et al. (KEPCO Nuclear Fuel), *FALCON code simulation for verification of
  fuel preconditioning guideline*, KNS Autumn 2015, 15A-200, Table 3 and section 2.6.
  <http://www.kns.org/files/pre_paper/34/15A-200%ec%9d%b4%ed%9d%ac%ed%9b%88.pdf>

## Parameter notes (env.py)

Longer reasons behind the values in `ReactorParams`, moved out of the code.

- **Boron meter delay.** Areva's patent US 8,489,338 gives the reading "after a
  significant delay, of the order of some twenty minutes". Framatome's COMBO meter
  claims under a minute. The French family's 20 min is used. The queue holds one
  extra slot so the oldest entry is exactly 40 steps old.
- **Cycle end values.** The moderator coefficient runs from 0 to -80 pcm/K over the
  family, and -80 is a typical specification limit. BEAVRS measures 10.8 to 10.9
  pcm/ppm at lower boron. Boron, coefficient and boron worth move together along
  straight lines (PHYSICS.md section 3).
- **Valve limit.** 105 % of rated flow at the full-load program's steam (Wolf
  Creek's heat balance), scaled by pressure over the square root of temperature
  (Stodola's cone law). Saturated steam follows `ln p = a - steam_slope / T`
  through 5.503 MPa at 270 C and 8.588 MPa at 300 C. The fit is ours.
- **Loading stop.** Interlock C-16 stops loading while Tavg is 10 F under its
  program. The stop covers a return to power on the moderator alone, faster than
  the dilution follows (Vogtle UFSAR 7.7.1.4.3 and 7.7.2.4). It stops loading only.
  The 10 F comes from a training card, not a plant document.
- **Steam relief.** The lowest safety valve opens at 1176 psig (8.21 MPa, 570.0 K
  on the steam curve), so the valves bound how hot the primary can sit at part
  load (NUREG-1431 Bases B 3.7.1). The set pressure comes from search summaries.
  The 3 % accumulation is the code's, not read from a source.
- **Reward prices.** `imbalance_multiple` is spot x 0.23 %/K, the Carnot slope at
  547 K steam and 305 K condenser. $80/MWh on 0.23 % of 1 GWe per K is $184/h per K,
  or $1.533 per K over a 30 s step, linear. Spot prices this as every other lost
  output (PJM's real-time prices ran 1.01 to 1.06 of day-ahead in 2022). Rod wear
  has no published price, so `rod_step_price` is $0 and the card reports rod
  travel. A trip is charged its dead time, `restart_steps` or `standby_steps`, at
  `failure_cost` a step.
- **Offset limits.** Constant axial offset control (NUREG-1431 Rev. 3.0, Bases
  B 3.2.3A and its figure): the target is `ao_ref` times the power (0 here, by
  construction), with a band of 5 % of rated delta I (EDF and Krsko). Penalty time
  runs 1 s/s at or above `ao_half_power`, 0.5 s/s down to `ao_free_power`, and 0
  below. `ao_allowed` per 24 h is free, and the clock looks back 24 h in whole
  control hours (`roll_offset_clock`). Past it the unit derates to `derate_to`,
  priced as lost output at spot. At `ao_strict_power` and above, 15 min to restore
  the band plus 15 min to drop below that power (Required Actions A.1, B.1) gives
  `ao_strict_allowed`. Between the two powers delta I must also stay inside a line
  from `ao_limit_high` at `ao_strict_power` to `ao_limit_low` at `ao_half_power`
  (the figure's (11, 90) and (31, 50)), for at most `ao_limit_allowed` (Required
  Action C.1).
- **Rod insertion limit.** A line from 22 % of the stroke in at full power to 78 %
  at half (KAIST's lead). STS LCO 3.1.6 gives 2 h to restore (Condition B), then
  MODE 2 with keff < 1.0 within 6 h (Condition D; NUREG-1431 Rev. 5.0,
  ML21259A155). The turbine unloads along a straight line to no load, then the
  unit goes to hot standby at `ril_allowed`.
- **Tavg upper limit.** The DNB parameter of STS LCO 3.4.1 (NUREG-1431 Rev. 5.0,
  page 3.4.1-1): 2 h to restore (Condition A), else MODE 2 within 6 h (Condition
  B). Restoring it earlier ends the action (LCO 3.0.2). Past `dnb_restore` the
  turbine unloads along a straight line to `mode_2_load` (Table 1.1-1) at
  `dnb_allowed`, then hot standby. The margin is Braidwood's COLR, 588.0 F nominal
  against a 593.1 F limit (a search summary), the only plant found with both
  numbers.
- **Effluent price.** Boiling off a kg is 2.26 MJ, 0.628 kWh, at $100/MWh: $0.0628.
  US plants paid $0.15 a gallon to $0.60 for a filter and demineralizer system to
  process liquid radwaste in 2005, typically under $0.25 all included (EPRI
  1011728, pp. 3-4 and 3-15): $0.040 to $0.159 per kg.
- **Restart reload.** After a restart the turbine reloads from `restart_load`.
  Doel-3 held its return at 15 % after a 6 h scram (INIS 1ypr9-dk595). KEPCO NF's
  conditioning guideline ramps at 3 %/h above 50 % (KNS 15A-200). Below 50 %,
  Exelon's practice is about 15 %/h ([ST3]).

## Sources

- [S1] IAEA Nuclear Energy Series NP-T-3.23 (2018), *Non-baseload operation in
  nuclear power plants*. <https://www-pub.iaea.org/MTCD/Publications/PDF/P1756_web.pdf>
- [S2] Barbier et al., OAPS, ICAPP 2025. <https://arxiv.org/pdf/2605.20169>. Sections
  1.1, 1.2, 2.1, 2.2 and 3.2 read again on 2026-11-15, twice.
- [S3] Krsko, NENE 2022 paper 911.
  <https://www.djs.si/nene2022/proceedings/htm/pdf/NENE2022_911.pdf>
- [S4] Moon et al., KNS Autumn 2018, 18A-534.
  <https://www.kns.org/files/pre_paper/40/18A-534문상래.pdf>
- [S6] NRC Westinghouse Technology manual, HRTD 8.1 and 5.0 (rod control, Tavg
  program), as read by an earlier session.
- [S7] US 4,057,463 (Westinghouse). <https://patents.google.com/patent/US4057463A/en>
- [S8] US 4,222,822 (Westinghouse). <https://patents.google.com/patent/US4222822A/en>
- [S9] US 4,582,669 (Westinghouse), xenon suppression.
- [S10] NRC Generic Fundamentals Examination, PWR item 192006.
- [S11] nuclear-power.com, axial flux difference (definition only).
- [S12] US 8,489,338 (Areva NP). <https://patents.google.com/patent/US8489338B2/en>
- [S13] Framatome COMBO boron meter datasheet (vendor).
- [S14] Muniglia et al., ICAPP 2016, hal-01355257; arXiv 2107.11201.
- [S15] Delayed return to full power at Doel-3, INIS record 1ypr9-dk595.
  <https://inis.iaea.org/records/1ypr9-dk595>
- [S17] P. Mercel (EDF), *For a low carbon electricity generation: flexibility of the
  French nuclear fleet*, IEA workshop on nuclear power, 25 February 2019.
  <https://iea.blob.core.windows.net/assets/imports/events/260/Session3.3_Mercel_Philippe.pdf>
- [S16] Castro Monteiro et al., KNS Spring 2020, 20A-065, APR1400 restart.
  <https://www.kns.org/files/pre_paper/44/20A-065-Rafael-Castro-Monteiro.pdf>
- [S18] Stodola's cone law, <https://en.wikipedia.org/wiki/Stodola%27s_cone_law>,
  opened 2026-11-15: for condensing turbines the flow ratio is the inlet pressure
  ratio; the temperature term is the general formula's. It cites Cooke, *J. Eng.
  Gas Turbines Power* 107 (1985), doi:10.1115/1.3239778.
- [S19] Wolf Creek USAR chapter 10 (NRC ML16203A425), River Bend USAR chapter 10
  (ML24340A015), Clinton USAR chapter 10 (ML13016A339): valves wide open at 105 %.
  Search summaries of 2026-11-15; nrc.gov refused the fetch, so none was opened.
- [S20] Saturation pressures of water, IAPWS-IF97 values as tabulated at
  <https://roymech.org/Related/Fluids/Fluids_Water_Props.html>, opened 2026-11-15;
  a second table gave the same four values in a search summary.
- [S21] Vogtle Electric Generating Plant units 1 and 2, Updated Final Safety
  Analysis Report, revision 20 (9/16), section 7.7 (NRC ML16330A412): 7.7.1.4.3
  "Turbine Loading Stop", 7.7.2.4 "Loading and Unloading" and Table 7.7.1-1. Read
  in full from the file on 2026-11-16 (the owner saved it; nrc.gov refuses
  fetches). 7.7.2.4 also gives loading and unloading ramps of 5 %/min over 15 to
  100 % of power, and points to paragraph 3.9.N.1.1.1.5 for the transient, which
  is in another file and was not read.
- [S22] "Setpoints Turbine Trips Ps and Cs combined", a set of training cards at
  <https://knowt.com/flashcards/63bfb8d3-fc46-40f5-b153-97fb19acdfa0>, opened
  2026-11-16 (seen first in a search summary, then fetched): card 11, C16. No plant
  is named; other cards speak of the "PLS" and of "AO" rods, a newer design's.
- [S23] Search summaries of 2026-11-16, not opened: "Reduced Temperature
  Return-to-Power Demonstration", Nuclear Technology 59(1), 1982 (Tihange, 230 MWe
  on a 9 K drop); an EPRI materials report and V.C. Summer's licence renewal
  update listing "Reduced Temperature Return to Power" at 2,000 design cycles.
- [S24] Search summaries of 2026-11-15 and 2026-11-17, not opened (nrc.gov):
  main steam safety valve lift settings in the plants' technical specifications,
  Table 3.7.1-2 or its older form: North Anna 1, 1176 psig the lowest; V.C.
  Summer, 1176 psig; Indian Point 2, 1065 psig the lowest. [ST1]'s copy
  (NUREG-1431 Bases, the naygn.org file) was read again on 2026-11-17 for B 3.7.1,
  B 3.7.4 and B 3.4.1; it gives no set pressure, which is in the specifications'
  own volume.

Not opened, and not bypassed: NRC technical specifications and course chapters on
nrc.gov, EDF's HAL documents and ScienceDirect, which block automated readers.
