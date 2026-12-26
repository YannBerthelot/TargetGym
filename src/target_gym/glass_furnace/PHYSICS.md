# Glass furnace: physics model, provenance and validation

Reference plant: a **regenerative side-port fired float-glass furnace**, about 500 t/day,
natural gas, its melter, waist and working end in one long section. Registered as
`glass_furnace-v7` and frozen as `TargetGym/glass_furnace-v1` on 2026-12-14 (attempt 3
of the rebuild, charter Amendments 1 to 3; v5 made fining a time-temperature integral;
v6, first released in 0.8.0, also charges the defects a temperature move makes, section
10 of `REALITY.md`; v7 reads the gas's heating value from the plant's chromatograph).

**Status.** Scored. The frozen task's lines, recorded on 2026-12-14, are in
`src/target_gym/data/v1_records/glass_furnace.json` and on the card
(`docs/cards/glass_furnace.md`). The agent has four levers (`docs/proposals/glass-furnace-levers.md`):
the valve, electric boost, the firing's tilt along the ports, and the cullet share
from a silo held by supply. The crown's wear is priced by its cycling under a
1630 C limit. The gas's CO2 is priced at the ETS's price.

This document is the task's contract. The plant record it rests on is `REALITY.md`
(sources S1 to S44); the cold review is `COLD_REVIEW.md`; the design, the measurements and
every decision are in `docs/proposals/glass-furnace-task.md`, from "Attempt 3" on. Method:
`docs/PHYSICS_METHODOLOGY.md`. The plants of v1 to v3 are retired (charter D2); their
contract is in this file's git history.

## 1. Model

`physical.py`, from the equations: every term is a conservation law or a sourced relation.
Temperatures are in K unless a name says otherwise.

- **Tank.** A long section on 20 columns and 8 depth layers, 1.2 m deep: the fired melter
  (21.5 m, six ports, two columns each), the unfired zone past the last port (20.5 m at
  the melter's 11 m width), the waist (7.5 m by 3.5 m) and the working end (20 m by
  7.9 m), where the refiner's cooling air takes heat from the glass.
- **Melt.** Energy in depth and length, with the long-tank flow: forward at the surface,
  back at depth, driven by buoyancy, and the pull. Advection is flux limited (Sweby, van
  Leer's limiter), conduction includes the Rosseland term. The step, 120 s, keeps the
  surface current's Courant number under 1.
- **Combustion space.** Zone radiation between the flame gas, the crown's hot face and
  the load, bay by bay; the crown is 8 brick cells by conduction. Each port takes its
  share of the firing (1, 1, 1, 1, 0.7, 0.4).
- **Regenerators.** Four checker nodes per chamber, averaged over a reversal: each node
  takes half its flue duty and half its air duty, and the 40 s firing gap enters as its
  mean (`mean_firing`).
- **Batch and foam.** The blanket, its cullet ratio and the heat it has taken from below,
  per melter column; it melts at 2.2 MJ/kg to 1450 K. Foam grows with the fining gas and
  decays with its lifetime.
- **Fining.** Each cell carries the share of its sulfate fining its glass has done,
  carried with the flow. Fining is a time-temperature integral [S45], not the peak: in
  the 1420 to 1500 C band [S31] a cell's unfined share falls at the band's share over
  `fining_time`, 1 h at the band's top (`fining_after`). Glass that cools keeps what it
  fined, since the gas it released is spent.
- **Tank blocks.** The blocks each cell touches follow its glass over 2 h. A block at or
  above 1450 C that rises gives off defects (bubbles, knots, stones) in proportion to
  its rise and to the wall and floor area its cell touches per kg of glass [TR4; S7].
  A block that cools, holds, or is colder gives off nothing.
- **Reboil.** Past the last port the fining that still runs makes new bubbles [S45;
  TR3]: each share of fining done there adds defects in proportion.
- **Defects.** Counted per plate, carried with the glass as the fining share is, batch
  glass arriving with none. Nothing clears them on the way to the canal.
- **Boost** (2026-12-08). Electrodes put 85 % of their power into the bottom half of the
  melt under ports 2 to 4, by volume (`ELECTRODE_BAYS`); the rest is lost outside the
  books. Convection answers through the melt's own buoyant flow.
- **Firing's tilt** (2026-12-08). The port shares are tilted along a ramp from +1 at the
  charging end to -1 at the last port, normalised so the fuel's heat is unchanged
  (`port_shares`). Front firing melts the batch sooner; rear firing pushes fining past
  the last port, where it is reboil.
- **Checkers against the reversal** (2026-12-08). A node's effectiveness is the plant's
  0.80 at 25 minutes, scaled by a side-port furnace model's regenerator efficiency
  against the reversal time [N8, Fig. 11, read off the figure]. The reversal stays fixed
  at 25 minutes (owner), so the task runs at the plant's own.
- **Cullet silo** (2026-12-08, `env_jax`). It fills at the design share (0.25) of the
  pull charged, with the cullet walk as the supply's wander, and gives the share asked,
  never below empty.

| Quantity | Value | Source |
|---|---|---|
| Geometry | 21.5 + 20.5 m, 11 m wide, six ports | W2000b |
| Waist and working end | 7.5 by 3.5 m, 20 by 7.9 m | A 1300 t/d furnace's ratios to its melter [S18], scaled (ours) |
| Glass depth | 1.2 m | Materials 17 (2024) 4989 |
| Gas absorption | 0.08 /m | Hoogendoorn, side-fired |
| Melt conductivity | 1.31 + 5.90e-4 T plus Rosseland; bands 42.8 and 459.2 /m | Liu 2016 eqs 5 to 7, Table III |
| Foam thickness | Eq 19, K = 2905 | Pilon, Fedorov, Viskanta 2001 |
| Foam lifetime | 50 s half life at 1200 C, 58 kJ/mol | Kappel 1987 Tables 2, 3 |
| Foam extinction | 267 /m, 20 % through 2 cm by two-flux | Fedorov and Pilon 2002 |
| Fining band | 1420 to 1500 C | Beerkens review [S31] |
| Sulfate | 1 wt % batch, 0.27 wt % SO3 retained | Laimbock via Pilon; Rudolph 1990 |
| Batch | 2.2 MJ/kg to 1450 K, speed from the charger | Pilon II; UV1986 |
| Regenerator casing | 1.4 W/(m^2 K), from 1726 W/m^2 | ICG slides 12 to 14 |
| Refiner crown | 6.8 W/(m^2 K), four times insulated | Ford float, seen once |
| Combustion, regenerator nodes, reversal | LHV 50 MJ/kg, 10 % excess air, 25 min reversal, 40 s gap | As v1 to v3 had them |
| Emissivity, firing shares, couple depth, height | `ours` | None found |
| Block lag and release temperature | 2 h, 1450 C | The dwell and the coolest temperature of Dunkl's cycles [TR4] |
| Block release, reboil | 270 and 10.5 defects per plate | `ours`, see the unsourced numbers |
| Boost into the glass | 85 % of its power | Suppliers' 80 to 90 %; one system measured 63 to 69 % (Barroso, FEUP thesis) [N2] |
| Regenerator efficiency against the reversal | 76.0 % at 10 min to 72.9 % at 44 min | Hamzeh and Sadrameli 2004, Fig. 11 [N8] |

**The design state.** Every episode starts from `design_state.npz`, the plant settled for
30 days at the fuel that holds the crown's face at 1590 C in bay 3 (W2000b's peak) and the
refiner cooling that holds the canal 1 K over its target (`scripts/glass_slow_settle.py`):
0.4772 kg/s and 0.770 MW. `env_jax.DESIGN_STATE_SHA256` pins the file, so changing it
changes the version stamp.

**Regime of validity.** Established operation near the design pull, within the walks and
the scenarios below. Not heat-up, hot hold, a colour change or a campaign's end.

## 2. The task

### Task: `glass_furnace`

Keep a float furnace's glass fined and at forming temperature where it leaves for the
bath, at the least cost, by setting the fuel valve, the electric boost, the firing's
tilt along the ports and the cullet share drawn from the silo. Quality is read only at the cold end,
about 18 minutes after the glass leaves; the melt answers a valve move over about two
days; the gas's heating value is read every 4 minutes, and the batch blanket and the
sulfate walk unseen. Backing off too far
from the defect limit costs fuel, too little loses glass. Every rise of the bath where
it touches its hot blocks, and fining pushed past the last port, costs plates.

| obs | meaning |
|---|---|
| 0 | crown couple in bay 3, K |
| 1 | floor couple under bay 3, K |
| 2 | floor couple at the melter's end, K |
| 3 | canal, K |
| 4 | fining share read at the cold end, 0.3 h late |
| 5 | fining pass mark, 0.5 |
| 6 | refiner cooling, share of its capacity |
| 7 | valve after the crown override, kg/s |
| 8 | pull charged, kg/s |
| 9 | pull planned `pull_notice_h` ahead, kg/s |
| 10 | cullet ratio charged |
| 11 | batch line, m, every 30 min |
| 12 | defects per plate read at the cold end, 0.3 h late |
| 13 | boost power, MW |
| 14 | cullet silo, t |
| 15 | gas heating value read by the plant's chromatograph, MJ/kg, one 4 min cycle late |

**Scenarios.** Five, weighted by their share of operating time (`physical_scenarios.py`):
the normal day (0.7), a planned 10 % rise or fall in pull shown 8 h ahead (0.05 each),
and an unannounced 6 % rise or fall in the gas's heating value (0.1 each), each starting
at a time the seed draws between 24 and 96 h.

**The stream** (docs/proposals/long-strata.md, S1). As a continuing plant
(`target_gym.stream`) each scenario is a regime of a week on average. In a pull
regime the line plans one pull change a visit on average: announced when it comes
(`start_event`), it starts `pull_notice_h` later as the plan shows it, ramps over
`pull_ramp_h`, holds `event_hold_h` (3 days) from its start and goes back over the
same ramp. In a gas regime a swing comes 1.5 times a day on average and holds 8 h
from its start before it ramps back over `gas_swing_h`, as LNG did at one French
site: three episodes in about two days, each about 8 h above half its rise
(REALITY.md section 9, [ST1]). Each change carries the size it started with, so it
runs to its return through a switch of regime, and the events' clock is rebased at
each event, so it stays exact however long the furnace runs. One change of each
kind runs at a time: one drawn while its kind is under way, from its announcement
until its return has ramped, is absorbed (ours). So the stream draws faster than
these rates, at the rate that delivers them (`physical_scenarios.draws_per_h`): gas swings at 9.3 a day, each keeping its kind
busy 14 h, and pull changes at 0.0097 an hour, each busy 82 h. Drawn at the rates
themselves they came 0.82 a day and 0.72 a visit. A scoring run pinned to a regime
is one long visit and draws at its own rate, 0.500 swings and 0.0116 pull changes an
hour, which deliver the same rates there (`pinned_events_per_h`). A
stream starts with no change of its own window, the walks already at their
stationary spread. The dwells, the pull rate and the pull hold are ours, set once
without tuning (REALITY.md section 9).

**Trips.** None: the crown is held by the plant's override and the canal and the
fining are priced zones, so the furnace never leaves an envelope. Long-strata R8's
restart ("a cooled crown") has nothing to restart here, and the task has no
`restart_plant`.

**Job and score (rule 15).** Keep the glass fined and at forming temperature at the canal
at the least cost (REALITY.md, section 6). Cost per step: fuel at 60.5 EUR/MWh [S21] and
its CO2 at 74 EUR/t [N10] (56.1 t per TJ, the IPCC 2006 default for natural gas); the
boost's electricity at 183.7 EUR/MWh (Eurostat, the gas price's release); cullet drawn
beyond the silo's supply at the gas it would save later, 2.5 % of the design's gas per
10 points [S22] (credited alike under the supply, so a recipe drawing the supply pays
nothing for it); the crown's wear, one campaign (35 MEUR over 18 years [S37]) times
`(s / 9.72 K)^2`, `s` its hottest face's deviation over a day; plus
the charged pull at 600 EUR/t (`ours`, the owner's pick) when the canal is under 1100 C
[S16] or the fining share leaving is under 0.5, and otherwise the plates the cold end
rejects: a share `1 - exp(-d)` of the pull at `d` defects per plate in the glass leaving
(REALITY.md, section 10). The named property: lower variance lets
the fuel drop toward the defect limit, worth 2 to 4 % of fuel in the family [S1; S2; S3].

**Limits by kind (rule 14).** Fining: a zone, priced as lost glass. Defects: priced by the
plates they reject, with no mark. Canal: a zone, held by
the refiner's cooling loop. Crown: its wear priced by its cycling, the
one dependence a source gives (swings of 25 to 30 K doubled one crown's corrosion [TR5]),
and its hot side a limit at silica's theoretical 1630 C [S13], held 5 K under by the
plant's override. No source prices a kelvin of steady crown, and the sourced mechanism,
alkali vapour, attacks a hotter crown less up to the brick's own limit (REALITY.md,
section 7). The 1400 C
low side is not modelled: it never binds, since the hottest face sits far above it.

### Cold review, item by item (rule 13)

| # | What differs from the plant | Status | Effect on the score |
|---|---|---|---|
| 1 | The agent moves the valve; operators move crown and bottom setpoints, with firing following the crown [S4] | Known deviation, for the owner | The agent must also do a crown loop's fast work against gas swings, which a setpoint action would hand to an inner loop |
| 2 | Quality is read as the fining share, 0.3 h late with 0.005 noise; real lines count defects at the cold end [S38], with no unit or resolution found | Known deviation | The loss variable is nearly observed; only the transit and noise hide the margin |
| 3 | Crown: its cycling priced by a square law anchored on one furnace's doubling, its hot side a protected override at 1630 C | Known deviation (owner's picks, 2026-12-08); the square is ours, accepted | Steady running hot costs only fuel; swinging the crown costs wear |
| 4 | Lost glass at 600 EUR/t, a step on the canal and fining at that moment, on the charged pull | Known deviation; the price is the owner's | The step makes full back-off optimal; the challenge found any price from 300 to 700 EUR/t gives the same back-off |
| 5 | The fining criterion is a flow-weighted mean share of 0.5, where bubbles leave only with complete fining [S12; S31] | Known deviation; fixed before any run, as asked | Looser than the source; defects from the fastest streamlines are averaged away |
| 6 | The canal is held by a cooling loop the task builds; no source shows that loop | Known deviation | The canal never binds; overheating costs fuel only, and cooling is free |
| 7 | Reset draws the walks from the seed but starts from a state settled at nominal | Known deviation | A start transient the agent did not cause, common to all policies |
| 8 | Walks are smooth first-order processes; real pull wander is stepwise | Known deviation | Slow, smooth disturbances favour a constant valve with a margin |
| 9 | No couple lag, drift or reversal ripple; the reversal is fixed at 25 min, the checkers' effectiveness following a model's efficiency against it | Partly fixed | Readings are cleaner than real. The hidden plants carry the lag, an aged couple's offset and the ripple (`transfer/hidden/glass_furnace.py`, docs/transfer/glass_furnace.md) |
| 10 | Batch islands as a wedge; no level loop, tweel, waist coolers or boost; forward flow into the waist 2.6 times the pull against 1.2 to 2.5 [S17] | Known deviation | The refiner is slightly more coupled to the melter than the range allows |
| 11 | Unsourced numbers | Listed below with their family ranges | See the list |
| 12 | A constant valve with a margin may do nearly as well as a controller | Measured on v5 (2026-11-09): the fining PI costs 232,043 EUR a 7-day episode against 242,995 for the best constant valve (the conformance test's two seeds), and the ladder's kept rung costs 1.14 % more than the oracle's best paths, weighted (0.8 to 2.0 % per scenario, `data/oracle_ceilings/glass_furnace.json`, 2026-11-10). No solve converged, so the room is a lower bound; on every scenario-seed the oracle's kept plan costs less than the rung. The oracle holds its last knot 24 h past the episode under the limits and pays that tail's fuel, because the furnace runs on. Without the tail the room was 3.05 %, half of it in the last 24 h; with the tail's fuel free, 1.69 %. Paying for the fining it leaves, the oracle now spends 0.26 point more than the cascade over the last day, as the cascade leaves its furnace as it is. 0.8 point is the first knot, which coasts on the design state's fining margin (0.603 against a 0.5 pass), and 0.6 the middle five days | Small room, as the family's 2 to 4 % saving says |
| 13 | Crown wear | Fixed: priced by its day variance (2026-12-08) | A policy that swings the crown pays for it |
| 14 | Cooling air power and scanner rejects are not charged; the agent sees the valve after the override; the batch's own price and its process CO2 cancel, since the silo's supply fixes the cullet used over time | Known deviation; the third is by design | Small |
| 19 | Boost: one zone of bottom electrodes, 2.4 MW, efficiency fixed; no electrode wear or redox effect | Known deviation; 2.4 MW unsourced, accepted | Boost acts on the bottom glass alone |
| 20 | Per-port firing as one tilt of the design shares; no per-port valves | Known deviation; no float split was found | The fuel's shape along the tank has one degree of freedom |
| 15 | The defect rates have no source: no figure was found for defects per kelvin of block rise or per share of reboil (REALITY.md, section 10) | Known deviation; `ours`, for a practitioner to replace | The lost glass scales with them. Measured on the plant (2026-11-15, `scripts/glass_room/plant_runs.py`): held on its tables the furnace loses 1.0 % of its glass on the normal day; a loop on the bath's true mean temperature, which no instrument reads, loses 0.48 % |
| 16 | Every block at or above 1450 C releases alike and colder blocks never do; the source's tests ran at 1450 to 1550 C. Nothing clears defects, though bubbles given off ahead of the fining zone would fine out | Known deviation | An upper bound on what reaches the canal from the hot blocks; nothing from the floor |
| 17 | Reboil is the plant's own fining reaction past the last port. Bubbles made near the surface there might still leave, and the small ones re-dissolve on cooling between 1350 and 1275 C [TR1], which is not modelled | Known deviation | Running the unfired zone hot costs plates: 0.04 % of the glass in normal work, 1.9 % with the crown 20 K hotter (prototype, `p1` 10 %) |
| 18 | The agent reads the defects per plate, 0.3 h late with scatter 0.005; real lines count core bubbles, stones and scratches at the cold end [S38], with no unit or resolution found | Known deviation (owner's go for the reading, 2026-11-15) | A smooth reading with constant scatter, where a real count is noisier the fewer defects there are |

### Unsourced numbers and their family ranges (rule 19)

| Number | Value | Family range or reason |
|---|---|---|
| Cold-end transit | 0.3 h | 14 to 20 min: a 50 m bath and 100 m lehr at 7.5 to 10.4 m/min [S40; S41; S42], arithmetic |
| Planned pull change | +-10 % | Inside 2 % float wander [S5] to a container plant's 29 to 42 % [S3, slide 8] |
| Gas swing | +-6 % of heating value | 3 MJ/m3 within a day [S20] on a Wobbe index of about 50, arithmetic |
| Pull ramp, notice, gas ramp, event window | 2 h, 8 h, 6 h, 24 to 96 h | Not found; ours |
| Stream: regime dwells, pull change rate and hold | A week each; one change a visit, held 3 days | Not found; ours (REALITY.md section 9). The gas swings' rate and hold, 1.5 a day held 8 h, are sourced [ST1] |
| Fining pass | 0.5 | Middle of Beerkens' 1420 to 1500 C band [S31] |
| Lost glass price | 600 EUR/t | Not found; the owner's pick near one market figure seen once |
| Crown override margin and gains | 5 K, 0.0101 kg/s per K, 2 h | Ours, a protection's design; SIMC on the fuel step |
| Refiner cooling capacity, setpoint offset, gains | Twice design, 1 K, by SIMC | Not found; ours |
| Walk spreads and memories | Gas 2 %, pull 1 %, cullet 5 points, blanket 10 %, sulfate 17 %; 24 or 12 h | Gas: ENTSOG's 4 to 6 MJ/m3 read as four spreads [S20]; pull: the 2 % wander as two [S5]; cullet and blanket: the owner's +-10 points and +-20 %; sulfate: ours |
| Quality reading noise | 0.005 | Not found; ours, for the fining share and for the defects per plate |
| Waist and working end widths | 3.5 and 7.9 m | A 1300 t/d furnace's ratios to its melter [S18], scaled |
| Surface emissivity, port shares, couple depth and bay, combustion height | 0.8; ports 1 to 4 even then 0.7, 0.4; 36 mm in bay 3; 2.4 m | Not found; ours |
| Bubble radius | 8.3 mm | Top of the laboratory range [S32] |
| Fining time | 1 h at the band's top | Not found; ours. By Stokes at this plant's viscosity, a 0.5 mm bubble (radius ours) rises half the 1.2 m depth in 1.0 h at 1500 C and 1.7 h at 1420 C. At 3 h the plant could not pass 0.5 under its crown cap |
| Block release | 270 defects per plate for each K a block rises, per m2 of block per kg of glass in its cell | Not found. Set so that the furnace held on its tables loses 1 % of its glass to block defects on the normal day, the low end of what the family reports as recoverable: yield up to about 8 % better under supervisory control [S7] |
| Block release temperature and lag | 1450 C, 2 h | The coolest temperature and the dwell of Dunkl's cycles [TR4]; whether colder blocks release was not found |
| Reboil | 10.5 defects per plate per unit of fining share done past the last port | Not found; ours: glass doing 1 % of its fining there loses one plate in ten |
| Boost power and zone | 2.4 MW, a tenth of the design firing; bottom half under ports 2 to 4 | Inside container furnaces' up to 25 % (Barroso [N2]); no float figure in MW found. Owner, 2026-12-08: accepted |
| Tilt range | -0.3 to 0.3 | Not found; ours. The design tilt, 0, is the normal day's steady optimum (`glass_slow_settle.py tilt`, 2026-12-08: least cost at 0 among -0.3 to 0.3) |
| Cullet share range, silo start | 0.10 to 0.45; a day of the design supply, 125 t | Ours, around AGC's average close to 30 % [N3] |
| Crown wear's square law | `(s / 9.72 K)^2` campaigns per 18 years | The doubling at a 27.5 K peak-to-peak swing is sourced [TR5]; the square is ours. Owner, 2026-12-08: accepted |
| Chromatograph cycle, sample line | 240 s (`env_jax.GAS_CYCLE`); no delay | Ours, inside the 3 to 5 min of the two instruments found (Emerson 770XA, ABB NGC8206 [S50]). The sample line's dead time is named but not sized [S49, p. 25]; the hidden plants add up to 10 min |
| Scenario weights | Normal 0.7; pull up and down 0.05 each; gas rich and lean 0.1 each | Gas swings: none at stable entry points to weekly where LNG blends [S19; S20], each 0 to 0.3. Pull changes: none on a steady float line [S5] to about 20 job changes a month on a container line [S9], each 0 to 0.3. Normal: the rest, 0.4 to 1 |

### The reference ladder's row (rule 3, for `scripts/reference_ladder.py`)

- **Registered** as `glass_furnace-v7`, frozen as `TargetGym/glass_furnace-v1`
  (2026-12-14): `env_jax.GlassFurnace` with `GlassFurnaceParams`,
  the scored configuration as `default_params`, starting from the packaged
  `design_state.npz`. Its scenarios are `EnvSpec.scenarios`, five, weighted
  (`physical_scenarios.suite`), and their overrides `pull_change` and `gas_swing` are
  fields of the params.
- **Action:** four raw values in [-1, 1]: the valve (0.25 to 0.75 kg/s), the boost (0 to
  2.4 MW), the tilt (-0.3 to 0.3) and the cullet share (0.10 to 0.45). Step 120 s,
  episode 5040 steps (7 days).
- **The levers' recipe** (2026-12-08): the boost off, raised by an override when the
  floor couple under bay 3 falls 5 K under its design value (trimmed by bottom
  temperatures [S5]); the tilt held at its design value (a fixed ratio per port,
  changed by hand over weeks [S2; S4]); the cullet share at the design 0.25, trimmed by
  P-only averaging level control on the silo.
- **Controlled variable:** the fining share read at the cold end, observation 4, its pass
  mark observation 5. Zone 0.5 to 1; the cheap side is low (less fuel, lower share), so
  the setpoint sits 2 sigma above 0.5.
- **Other limits:** the canal (held by the plant's loop) and the crown (held by the plant's
  override) need no rung of the reference.
- **Measured disturbances for feedforward:** pull (observation 8) and planned pull (9),
  cullet ratio (10), batch line (11), the gas's heating value (15). The balance reads the
  pull and cullet charged and the heating value: the gas set point is the energy set
  point over the net heating value measured, as STG's energy-based control does on
  glass furnaces [S49, pp. 109-111]. Observation 6 is the refiner cooling's share of its
  capacity, 7 the valve after the override.
- **Readings:** couples and canal at 0.36 K; the fining share and the defects per plate
  (observation 12) 0.3 h late at 0.005; the batch line sampled every 30 min. All through `target_gym.base`'s instruments, so they
  are a function of the state and the episode's key.

### The observation-only MPC's filter: what is ours (v1 item 5)

The room line (`oracle.observation_only_mpc`) plans on a particle filter's estimate:
512 copies of the plant, weighed on the readings and resampled. No source sets these
choices. They are ours, set on traces of single episodes, and the v1 record's room
(+2.36 %, 1.22 to 3.48, on ten seeds a scenario) is the room this filter gets.

- **The heating value is weighed at about 6 times its scatter.** `oracle.GAS_WEIGHED`,
  0.0744 MJ/kg, is the gas walk's own step over one 240 s cycle, against the analyser's
  0.0125 MJ/kg. At 0.0125 the weights fell on one copy, the 512 copies collapsed onto one
  history, and two filter tests failed (2026-12-11).
- **The walk jitter after a resample.** Each walk moves by one step of its own wander;
  the pull and the cullet, which the readings tell, do not move. Each copy's gas onset
  is jittered by 0.2 times its range over the copies times 512^(-1/6) (`ROUGHEN_K` and
  `ROUGHEN_DIMS`, after Gordon, Salmond and Smith 1993, section 4.2), kept inside the
  reset law's window. A jitter sized on the copies' range made the blanket's walk run
  out to 40 of its spreads on gas_rich seed 200, and the episode crashed (2026-12-12).
- **Known weakness: the filter is overconfident about fining.** Its estimate is close
  (rms error 0.0012 to 0.0013 of share on seed 202), but only 8 to 15 % of the true
  values fall inside two of its standard deviations, where a calibrated filter holds
  about 95 %. Every variant tried before (2026-12-11) held 21 to 57 %. The planner
  prices the fining mark on the spread of these copies, so it plans on a narrower risk
  of missing the mark than there is. A better-calibrated filter could move the room
  either way. It is left as it is, measured and reported.

### What the registration retired (charter D2)

- **The old plants:** v1 to v3's lumped crown plant (`env.py`, the old `env_jax.py`, its
  renderer) and attempt 1 (`rebuilt.py`) are deleted with their tests and scripts. The
  plant's combustion and regenerator constants moved into `physical.PhysicalParams`.
- **PID slot:** a fining PI on this plant (`experts.py`), the ladder's first rung: SIMC on
  the valve's step test, setpoint 2 sigma above the pass mark, gains in `pid_gains.json`
  under `glass_furnace`, provisional until the ladder measures its own sigma.
- **MPC slot:** the oracle (`oracle.py`), which plans the valve on the env's own step and
  reward with the episode's foresight. It does not converge on this plant (row 12), so its
  plans bound the ceiling from above; `scripts/glass_slow_oracle.py` runs the suite.
- **Scoring:** `scoring.SPEC_BAND["glass_furnace"]` is None, as HVAC's: a zone the reward
  prices itself. The legacy ceiling and settle band are one step's lost glass, 416.88 EUR,
  since any shortfall loses the step's whole pull. The consumption ratio reads the fuel
  bill.
- **Records:** the recorded rows under `src/target_gym/data/` for `glass_furnace`
  (baselines, null policies, hold measurements, credibility, oracle horizons and widths)
  describe the valve-only plant. They are superseded by the v1 record
  (`data/v1_records/glass_furnace.json`), which is what the card and `tg.score` read.

## 3. Reward (version 2)

`compute_reward = -(tracking + running + failure)`, in EUR per step, see
docs/reward-shaping.md. `running` is the fuel burnt at its heating value and price;
`tracking` is the lost share of the step's charged pull at `lost_glass_price`: all of it
when the canal is under `canal_target` or the fining share leaving is under
`fining_pass`, else the plates rejected, `1 - exp(-defects)`, all read on the true
state. Neither goes through `reward.tracking_cost`, so there is no exponent and no hold.

| parameter | value | source |
| --- | --- | --- |
| `gas_price` | 60.5 EUR/MWh | Eurostat, EU non-household, H2 2025 [S21] |
| `lost_glass_price` | 600 EUR/t | Not found; the owner's pick near one market figure seen once |
| `canal_target` | 1373.15 K | "minimum 1100 C before entering the bath" [S16] |
| `fining_pass` | 0.5 | The middle of Beerkens' 1420 to 1500 C band [S31], fixed before any run |
| `e_floor` | 0.005 | The fining reading's scatter, set in closed form; the tolerance `TaskInfo` tells a controller. The reward does not read it |
| `failure_cost` | 0 | No trip: the crown is protected and the canal and fining are priced zones |
| `restart_steps` | 0 | No trip |
| `co2_price`, `gas_co2` | 74 EUR/t, 0.20196 t/MWh | ESMA 2025 average EUA [N10]; IPCC 2006 default, 56.1 t per TJ |
| `electricity_price` | 183.7 EUR/MWh | Eurostat, EU non-household, H2 2025, the gas price's release |
| `cullet_saving` | 0.25 | 2.5 % of the gas per 10 points of cullet [S22] |
| `crown_campaign_cost`, `crown_campaign_years`, `crown_sd_ref` | 35 MEUR, 18 years, 9.72 K | A float rebuild in 2008 [S37]; a 27.5 K peak-to-peak sine [TR5] |

`reward_version = 1` gives the share of the step's glass that is good: 1 for all of it, 0
for a step lost.

## 4. Actuators and timing

| figure | value | status | source |
| --- | --- | --- | --- |
| step | 120 s | Model | the surface current's Courant number reached 1 at 180 s near the batch tip |
| valve range | 0.25 to 0.75 kg/s | Ours | about half to one and a half times the design fuel |
| valve slew | none | Ours | the valve is not what limits a furnace; the glass is |
| reversal | 25 min, 40 s gap, averaged | Read | 20 to 30 min and 30 to 60 s, Hubert, Lehigh glass lecture 3 |
| crown override | PI on the hottest face, 5 K under 1630 C | Ours, the owner's pick | a known deviation: no source shows such a protection |
| boost | 0 to 2.4 MW, no slew | Owner's pick (2026-12-08) | 25 % of melting power on container furnaces [N2] |
| tilt | -0.3 to 0.3 of the port shares' ramp | Ours | no per-port split found |
| cullet share | 0.10 to 0.45, from the silo | Ours | the batch plant's loops hold it by feed rate [S30] |
| refiner cooling loop | PI on the canal, 1 K over target, up to 1.54 MW | Ours | SIMC on a 5 % cooling step (`scripts/glass_slow_settle.py tune`) |

## 5. Readings

The observation is the table in section 2. The blanket's thickness and the sulfate stay
hidden; the gas's heating value is read by the plant's process chromatograph, not split into its wander and its swing. `sensor_noise_scale = 0` gives the noise-free task.

| reading | sigma | timing | status | source |
| --- | --- | --- | --- | --- |
| crown couple | 0.36 K | | Read | Type B thermocouple with an E+H iTEMP TMT82 transmitter: its accuracy, stated at 2 sigma, taken as the scatter, an upper bound |
| floor couples, canal | 0.36 K | | Ours | the crown couple's figure, for want of their own |
| fining share | 0.005 | 1080 s late | Ours | the cold end is 14 to 20 min downstream: a 50 m bath and a 100 m lehr at 7.5 to 10.4 m/min [S40; S41; S42] |
| batch line | 0 | every 30 min | Read for the cadence | Klemiato 2021 |
| defects per plate | 0.005 | 1080 s late | Ours | the fining share's figures, from the same scanners, for want of their own [S38] |
| boost power | 0 | | Ours | the meter is exact here; the hidden plants add its error |
| cullet silo | 0 | | Ours | hopper load cells weighed about every 2 min [S43] |
| gas heating value | 0.0125 MJ/kg | every 240 s, the sample taken at the cycle's start | Read; the cycle ours within the range | a process chromatograph's cycle is 3 to 5 min (Emerson 770XA, 3 min; ABB NGC8206, about 5 min [S50]); its scatter is the ABB's repeatability over its temperature range, 0.025 % of the value [S50]; the sample line's own delay, given by no source, is taken as none (ours) |

`reward`, the override and the refiner loop read the true state.

---

<!-- BEGIN GENERATED FACTS -->

<!-- Written by scripts/generate_physics_facts.py. Do not edit by hand:
     `make ci-docs` fails if this block does not match the code. Prose
     about *why* these numbers are what they are belongs outside it. -->

### Facts, generated from the code

| environment | steps | step (s) | episode | action | obs | float state |
| --- | --- | --- | --- | --- | --- | --- |
| `glass_furnace` | 5040 | 120 | 168.0 h | 4 in [-1, 1] | 16 | 88 |

`float state` counts the scalar and array float fields the state carries,
`time` excluded; the gap between it and `obs` is what the controller cannot
see. Episode lengths are the scored configuration's (`env.default_params`),
which is what the recorded baselines use.

<!-- END GENERATED FACTS -->

## Code comment notes

Longer reasons behind values and steps in the code, moved out of comments.

- **oracle.py: convergence of the planner.** On the registered plant it does not converge by that certificate (measured on
  the plant with its defects, the five scenarios on seeds 100 to 104,
  ``data/oracle_ceilings/glass_furnace.json``): none of 51 solves did, a start from the
  design valve and a restart from its plan on each seed, and a third start on one. On 24
  of the 25 kept plans it reads 1 for want of an active limit: ``ACTIVE`` is under one
  float32 step of the canal and headroom rows. Read with a band of 1e-4, the normal plans'
  stationarity is 0.003 to 0.04 (``scripts/glass_room/plan_certificate.py``), still over
  ``KKT_TOL``. The plant is not smooth in the valve: the fining band has two ends
  (``physical.fining_done``), the refiner's cooling loop clamps at zero and the blocks
  release on a rise only, so the Jacobians jump. SLSQP stops on its own tolerance (46
  solves, after 1 to 233 iterations) or at its cap of 300 (5). Past its best plan its
  iterates wander, up to 8 EUR per step dearer and outside the limits, and what it returns
  is, on every solve, no dearer than the cheapest iterate its log shows inside the limits.
  A last iterate that loses glass is repaired: the knots cheapest to first order raised,
  or every knot alike, whichever costs less, and the cheaper stands against the best
  iterate that lost none. Four last iterates lost glass and were raised alike, by under
  1e-6 kg/s. Of 25 restarts, 23 moved the replayed cost by 0.003 EUR per step or less and
  two found 0.5 and 1.9. The plan is replayed and its replayed cost reported, an upper
  bound on the ceiling, so the room from it is a lower bound. On every scenario and seed
  it costs less than the reference ladder's kept rung, by 3.8 to 7.1 %, and it holds the
  valve between 0.40 and 0.54 kg/s. On the plant without defects (measured) the
  iterates dropped the valve for a knot every 12 to 20 h, since a temperature move cost
  nothing, and the last one mostly lost glass.

- **oracle.py: roughening.** Roughening after a resample (Gordon, Salmond and Smith, IEE Proc. F 140, 1993,
  section 4.2): each copy's gas onset jittered by a normal of sd ``ROUGHEN_K`` * (its
  range over the copies) * N^(-1/``ROUGHEN_DIMS``), their K and d the five walks and the
  onset; each walk is jittered by one step of its own wander instead
  (``roughened``). Without roughening the copies collapse onto one history: on
  pull_up seed 202 the fining estimate sat up to 0.0043 off with a spread of 1e-4;
  roughened, its daily rms error was 0.0004 to 0.0012.
- **oracle.py: observation-only MPC.** The observation-only MPC (v1 item 5): the line ``scripts/record_v1.py`` records as
  ``mpc``. It is the planner above without foresight, handed a particle filter's
  estimate in place of the true state, and run on the host.
  
  - The filter is 512 copies of the plant on paths of the walks of their own, started
    from the task's reset law on a key no episode runs on, weighed on the crown, floor
    and canal couples (1 K), the fining share and the defects, the batch line (0.5 m)
    and the chromatograph's heating value (at its own scatter), and resampled under
    half the effective count. It is told what the
    controller knows exactly: the pull and cullet charged (observations 8 and 10), and a
    planned pull change once the pull planned ahead (observation 9) announces it, its
    start read off the ramp (``PullAnnouncement``). Before that no copy expects one. A
    gas swing is never announced: each copy keeps the onset its reset drew, and the
    readings weigh them, the chromatograph's most of all.
  - The planner gets the filter's weighted mean, a new plan each knot, the fining mark
    priced at the spread of the filter's own copies on sampled paths of the walks (64
    of them). It plans a gas swing only once most of the weight says it has started, at
    their weighted onset (``planned_gas_onset``).
  
  Ours, all of it tuning: the particle counts, the couples' weights, the 0.5 rule on the
  gas onset. Measured on seeds 200 to 209 (4 h knots, 512
  particles): 1.18 % under the frozen cascade, 95 % interval 0.76 to 1.60 %, 4.3 to 7.3
  h an episode on one smithers lane.
- **oracle.py: repairs.** The last iterate loses glass. Two repairs, and the cheaper kept: the raise of the
  knots cheapest to first order that lifts every limit row a little past its
  limit, from the Jacobians, repeated from there; and the least raise of every
  knot alike, by bisection. The cheaper stands against the best iterate that
  lost none.
- **oracle.py: tail hours.** Hours the last knot is held past the episode, under the limits, its fuel charged: the
  fining's dead time (11.8 h, src/target_gym/reference/rows/glass_furnace.py) plus a knot, with a
  margin (ours). Without a tail, the plans' end effect spans the last 24 h
  (measured). Industrial MPC predicts past its last move until the moves' effects have
  settled (Qin and Badgwell 2003, p. 747); decision D4 lines out at the horizon's end.
- **oracle.py: objective scale.** The objective's scale for the solver: SLSQP's first quasi-Newton step is the scaled
  gradient itself, so the objective is scaled at each solve's start to move no knot by
  more than this, kg/s (ours). On the fuel alone the gradient is 2.4 EUR per step per
  kg/s on its largest knot and the scale comes to the hundredth the first ceilings ran
  with. With the rejected plates it is 88 on a knot whose blocks are rising (normal,
  seed 100, measured, scripts/glass_room/oracle_scale.py): at a hundredth
  the first steps threw the knots between the valve's minimum and 0.54 kg/s, and the
  solve took three times the iterations to come back to the same plan.
- **oracle.py: back-offs.** Inside the pass mark (fining share) and the canal target (K): the planner's scan and
  the runner's step-by-step replay round apart in float32, by up to 7e-5 of share and
  0.028 K of canal over an episode (measured four kept plans, where a
  1e-3 K backoff let the runner lose 1 to 4 steps), so about three and two times that
  (ours).

- **physical_scenarios.py: busy hours.** How long a change keeps its kind busy, h: a draw from its announcement until its
  return has ramped is absorbed (``env_jax.start_event``). A gas swing starts at once
  and holds 8 h, then ramps back over ``gas_swing_h`` (6 h); a pull change is
  announced ``pull_notice_h`` (8 h) ahead, holds 72 h, then ramps back over
  ``pull_ramp_h`` (2 h).
- **physical_scenarios.py: stream numbers.** The stream's numbers (docs/proposals/long-strata.md, S1): how long each
  regime lasts (``dwell_h``), how often its event comes (``events_per_h``) and how
  long a change holds before it goes back (``event_hold_h``). REALITY.md section 9
  gives the sources and the searches; a number marked ours was set once, without
  tuning.
- **physical_scenarios.py: scenario shares.** Shares of operating time (charter J4), ours inside the family's ranges, which the
  family sweep draws from. No source says how often a float line changes pull or meets a
  gas swing of this size:
  - gas swings: none at entry points that stay within 4 MJ/m3 over two years [S20], up to
    weekly where LNG and biomethane blend in [S19; S20]: each direction 0 to 0.3;
  - planned pull changes: none on a float line holding its pull within 2 % [S5], up to
    about 20 job changes a month on a container line [S9]: each direction 0 to 0.3;
  - the normal day: the rest, 0.4 to 1.

- **physical.py: Courant limit.** The along-tank Courant number a step may reach: ``carried``'s flux limiter is
  total-variation-diminishing up to 1 (Sweby). A step whose current passes it is split
  into equal pieces (``guarded_step``). Issue 310: a valve held full open on seed 209
  ran the surface current from 27 to 85 m/h, past 1 from step 2054, and the plant to
  NaN at step 2153.
- **physical.py: block release.** What a temperature move costs the glass (REALITY.md section 10). A tank block
  follows the glass it touches over ``block_lag`` (ours: the 2 h dwell of Dunkl's
  cycles). At or above ``block_release_T`` (1450 C, the coolest his blocks gave off
  at) it gives off ``block_release`` defects per plate for each K it rises, per m^2
  of block per kg of glass in its cell (ours, PHYSICS.md). Past the last port the
  fining still running is reboil: ``reboil_plate`` defects per plate per unit of
  the fining share done there (ours).

- **env_jax.py: readings.** Crown and bottom couples and the canal pyrometer at the shipped couple's 0.36 K
  (ours for the three without a figure); the fining share at the cold end 0.3 h
  late (ours, family range 14 to 20 min: a 50 m bath and a 100 m lehr at 7.5 to
  10.4 m/min), its noise ours; the batch line every 30 min (Klemiato 2021); the
  defects per plate from the same scanners, as late, at the fining reading's
  scatter for want of their own (ours); the gas's heating value from the plant's
  chromatograph, a result each ``GAS_CYCLE`` reporting the sample taken at the
  cycle's start, so one cycle old (the sample line's own delay, given by no source,
  taken as none: ours).
- **env_jax.py: gas cycle.** The plant's process gas chromatograph (REALITY.md section 1): one
  result a cycle, its sample taken at the cycle's start, s. Cycles of 3 to 5 min are
  read (Emerson 770XA, 3 min; ABB NGC8206, about 5 min): two control steps here. Its
  scatter, MJ/kg: the ABB's repeatability over its temperature range, 0.025 % of the
  value, at the fuel's 50 MJ/kg.
