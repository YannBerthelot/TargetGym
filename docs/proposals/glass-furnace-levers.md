# glass_furnace: four new levers (design proposal, 2026-12-08)

The owner asked for four levers on glass_furnace: per-port fuel or boosting, batch or
cullet as decisions, air preheat, and pricing crown wear instead of capping it. This
page proposes how, before any code. Glass is unreleased, so `glass_furnace-v6`
re-stamps in place. The v1 record of 6a11687d and its item-5 verdict are held, and the
redesign supersedes them.

Source labels: **read** (figure read on the page), **read once** (read in this pass,
to be re-read before the build, per the two-pass rule), **ours** (no source found).
S-numbers are `REALITY.md`'s; N1 to N9 are new and listed at the end.

## The rule for every new lever

Each lever's design value is its steady optimum on the normal day, found by the settle
that builds `design_state.npz`. So a recipe that holds a lever at its design value
leaves no static saving on the table, and any room the MPC finds is dynamic: holding
the fining tighter through gas swings, pull changes and the walks, so the fuel can
drop toward the defect limit. That is the family's named property (REALITY.md
section 7), not a recipe set badly by us.

## 1. The levers

### 1a. Electric boosting (recommended first)

- **How a float furnace uses it.** Electrodes in the melt heat the glass directly
  (Joule heat). AGC fitted three float lines (Moustier 2022, then Seingbouse and
  Osterweddingen) and calls it "twice as efficient" as gas, read once [N1]. Boost is trimmed
  by bottom temperatures [S5], and its share is set by "convection currents and
  localised heat dissipation", not by energy prices, read once [N2].
- **Range and effect.** Container furnaces boost up to 25 % of the melting power, read
  once [N2]. A fossil-fired furnace runs near 45 % efficiency and an electric one up to
  85 %; one measured boost system ran 63 to 69 % overall, read once [N2]. No float
  boost power in MW was found. Proposal: 0 to 2.4 MW, a tenth of the design firing
  (23.9 MW), ours inside the 25 %.
- **Price.** Electricity at 183.7 EUR/MWh, EU non-household H2 2025, read once in
  coverage of the same Eurostat release as the gas price [S21]. That figure is for the
  500 to 2000 MWh band; a float plant's band is larger and cheaper, so the band's own
  figure is to be read from `nrg_pc_205` before the build. Per MWh delivered into the
  glass, boost costs 216 EUR (183.7 at 85 %) against gas's 134 (60.5 at 45 %). Boost
  never pays in steady state, so its design value is 0 and it is a transient lever only.
- **Model.** A heat source of the boost power times its efficiency (0.85) in the
  bottom layers of the melt columns under ports 2 to 4 (electrode zone, ours).
  Convection answers through the existing buoyant flow, so its effect on the fining
  path comes out of the physics. One study found boosting shortened the shortest
  residence from 12.3 h to 8.0 h [S11], a validation target.
- **Spaces and score.** Action +1 (boost power). Observation +1 (boost power read).
  Running cost + boost energy at the electricity price.

### 1b. Per-port firing

- **How it is used.** The fuel split between ports sets where the hot spot sits and how
  large it is [S15]. Fuel goes "by fixed ratio per burner or per zone", changed by hand
  or automatically [S2]; operators tune it over weeks [S4].
- **Range.** Per-port shares on a float furnace: not found again (searched 2026-12-08).
  The plant already carries the six shares as `port_shares` (1, 1, 1, 1, 0.7, 0.4, ours).
- **Model.** One tilt knob, not six valves: the shares move along a linear ramp from the
  charging end to the last port, tilt in [-0.3, 0.3] (ours), the total fixed by the
  valve. Front firing melts the batch sooner (shorter batch line); rear firing raises
  fining but pushes it past the last port, where it is reboil and costs plates
  (section 10 of REALITY.md, already modelled). That is a real trade on both sides.
- **Spaces and score.** Action +1 (tilt). Observation: none new; the crown and floor
  couples and the batch line show its effect. No new cost.

### 1c. Cullet as a decision

- **How it is used.** The batch plant holds the cullet ratio by feed rate [S30]. A float
  plant remelts its own cutting losses and rejects; AGC's average is close to 30 %,
  aiming at 50 % by 2030, read once in search [N3].
- **Effect and price.** 10 points of cullet save 2.5 % of the energy (AGC [S22], also
  Deloitte, read once [N4]); the plant has it as `cullet_gain`. A tonne of cullet
  replaces 1.2 t of raw materials and saves 300 kg of direct CO2, read once [N4].
  Glass makers pay at most 50 to 80 EUR/t for building cullet, 65 EUR/t assumed, read
  once [N4]. Batch raw materials: only a 2008 trade article's assumed prices (sand 30,
  soda ash 200, dolomite 30 EUR/t), read once in search [N5]; by our arithmetic on a
  float batch, about 75 EUR per tonne of glass. So cullet and batch cost about the same
  per tonne of glass, and cullet saves the energy.
- **Why a silo.** Priced so, more cullet always pays, and a free share would sit at its
  top. A real plant is held by supply: what it remelts is what it cuts and rejects, plus
  what it can buy. So: a cullet silo, filled at the supply rate (the design 25 % of the
  pull), drawn by the decision, with its level in the observation and an end charge on
  the level's change at 65 EUR/t (the reactor's end rule). The decision is then *when*
  to use cullet: drawing more cuts the melting energy at the charger within hours,
  where the valve acts over two days.
- **Batch line.** More cullet melts sooner, so the batch line shortens. This is in the
  plant already (`H_melt` falls with the blanket's cullet), and observation 11 reads it.
- **Spaces and score.** Action +1 (cullet share charged, 0.10 to 0.45, ours). The
  cullet walk becomes the supply's wander. Observation +1 (silo level); observation 10
  becomes the decision as charged. Running cost + cullet at 65 EUR/t + batch at 75 EUR/t
  of glass made from it.

### 1d. Air preheat

- **What the operator sets.** The reversal timer: 15 to 30 minutes on most glass
  furnaces, capped because the exhaust regenerator's refractories heat the longer
  firing runs one way, read once [N6]; reversal may also be triggered on the flue
  temperature with a time cap [N7]. And the excess air (flue O2). The regenerator's
  temperature is read, not set.
- **Effect.** On a 380 t/d side-port furnace model, regenerator efficiency and air
  preheat both fall as the reversal lengthens; its figures span 72.5 to 76.5 % and
  1390 to 1490 K over 12 to 44 minutes, read once off the axes [N8]. At 20 minutes, one
  furnace's air arrives at 1000 to 1300 C, read once in search [N7]. Less excess air
  raises the flame temperature and NOx, more raises NOx too [N8].
- **The difficulty.** Today the regenerator is averaged over a reversal, so the period
  changes nothing but the 40 s firing gap. With the checkers' swing modelled, shorter is
  always better in the sourced figures, down to the plant's limit, and no source prices
  a reversal (valve wear, the gap, NOx peaks). As a decision it would sit at its bound:
  a setting, not a trade. Excess air has the same shape, bounded by a NOx permit that
  is not modelled.
- **Proposal.** Model the checkers' swing (a Hausen-type correction on the averaged
  stack, validated on [N8]'s trend), with the timer fixed at 20 minutes. Add the
  timer as a lever only if a reversal cost or a NOx permit is sourced; the NOx
  permit is the likelier route.

### 1e. Crown wear, priced

- **What is sourced.** A campaign runs up to 16 years and more [S36]; one float rebuild
  cost 35 MEUR in 2008 for a furnace expected to last 18 years [S37]. An oxy-fired float
  crown lasts about 7 years, "about five years" less than air-fired, so about 12, read once
  [N9]. On one furnace, cyclic crown swings of 25 to 30 K doubled the corrosion rate,
  read once [TR5]. Silica degrades visibly above 1620 C, theoretical limit 1630 C [S13].
- **What is not.** No wear rate against crown temperature in air-fired furnaces was
  found (searched again 2026-12-08). The one mechanism sourced, alkali vapour, attacks
  a hotter crown less up to the brick's limit (REALITY.md section 7). A price rising
  with temperature would contradict it.
- **Price per unit of wear.** One campaign is the unit. 35 MEUR over 18 years is
  222 EUR an hour, 7.40 EUR a step at the nominal rate (J is about 49 EUR a step). The
  nominal part is the same for every policy, so only the rate's dependence on operation
  matters.
- **Proposal.** Price the cycling, the one sourced dependence: the rate is
  `1 + (s / s_ref)^2` campaigns per 18 years, `s` the crown face's standard deviation
  over a day (a running moment carried in the state), `s_ref` 9.7 K (a 27.5 K
  peak-to-peak sine, the doubling point). The square is ours. For scale: operators hold
  the crown at 2.21 K and an MPC at 1.2 K [S1], which this prices at 0.38 and
  0.11 EUR a step. The hot side stays a limit: the override moves to the brick's
  theoretical 1630 C less its 5 K margin, so it protects and no longer shapes normal
  running. The cycling price penalises the MPC's crown moves as much as the expert's.
- **Spaces and score.** Observation: none (the crown couple is there). Running cost +
  the wear charge.

### Not proposed now, for the owner

- **A CO2 price.** The EU ETS averaged 74 EUR/t in 2025, read once [N10]. It is the main
  reason plants move to boost and cullet, and Eurostat's gas price excludes it. It
  would add 15 EUR/MWh to gas and price the batch's process CO2. A score change on
  every scenario, so the owner's call.
- **An hourly electricity price** (day-ahead), which would make boost a storage lever
  against the bath's inertia. That needs new price scenarios; later, if at all.

## 2. Recipe expert and reference ladder

Each lever gets a recipe a practitioner would run, as fixed steps:

| Lever | Recipe | Source |
|---|---|---|
| Valve | the cascade as frozen (crown on fuel, fining over crown) | ladder |
| Boost | off at design; a PI on the bottom couple (obs 1), on only when the bottom falls under its design value by a deadband, SIMC on a boost step | trim by bottom temperatures [S5] |
| Tilt | held at its design value | fixed ratio, changed by hand over weeks [S2; S4] |
| Cullet | drawn at the supply rate, holding the silo level | batch plant loops [S30] |
| Reversal | fixed 20 minutes | [N7] |

The ladder adds one rung (the boost trim) above the cascade and keeps the cheapest
rung as now. The fixed levers need no rung.

## 3. Where the room should come from (a hypothesis to probe)

The current room is thin because the valve is the only lever and the glass answers it
over two days: the cascade already holds the fining near its mark. The new room should
come from fast levers in transients:

1. **Boost** puts heat in the glass in minutes. On an announced pull rise the planner
   can boost ahead of the fining dip (the 8 h notice), and back out after, where the
   cascade waits for the fining reading. Seed 202's loss on pull_up is this case.
2. **Cullet** cuts melting demand at the charger within hours: the same help on a pull
   rise or a lean gas swing, paid back from the silo later.
3. **Tilt** moves heat between the batch and the fining zone without changing the total.
4. Tighter fining on all of them lets the setpoint sit closer to the mark on every day,
   so the normal day (weight 0.7) carries most of the saving.

Probe before the build is finished, through the pre-flight gate: the planner on the
true state first (upper bound), then the observation-only MPC, 2 seeds a scenario on bob
through labd, against the extended recipe. If the true-state planner finds under 1 %,
report before recording.

## 4. Budget and what is redone

**Code** (measured after, against this):

| Part | Lines |
|---|---|
| `physical.py`: boost source, tilt, checker swing | 60 |
| `env_jax.py`: 4-D action, params, silo and crown moment in the state, 2 readings, costs | 100 |
| `oracle.py`: filter channels, planner on four levers (cullet and tilt on 8 h knots) | 80 |
| expert and ladder row: boost trim, fixed levers | 40 |
| transfer catalogue: boost meter, cullet scale, tilt dead band | 30 |
| settle and probe scripts | 60 |
| tests (written red first) | 250 |
| PHYSICS.md, REALITY.md, this page | 200 of prose |

About 370 lines of code and 250 of tests.

**Compute.** Re-settle the design state (minutes), re-freeze the ladder (about an
hour), the probe (2 seeds by 5 scenarios, about a day on bob), the v1 record (the MPC
on 50 episodes; with four levers an episode may take 2 to 3 times today's 7 h, about
1000 core-hours on bob), the transfer record (a day on flanders), AUTO and the census
(hours).

**What becomes of today's pieces.** The v1 record, the card and item 5 are re-recorded
after the build. The lens stays in shape: the catalogue gains three entries, and the
transfer record, AUTO, the census and `value_at` are re-run on the new plant. The
current record stays in git as history until the new one replaces it.

## Open choices for the owner

1. Air preheat: model the checkers with the timer fixed (recommended), or make it a
   lever now with an unsourced reversal cost.
2. Crown: price the cycling and keep the 1630 C limit (recommended), price an
   unsourced temperature law, or keep the crown a limit.
3. Cullet: a silo held by supply (recommended), or a free share (it would sit at its
   top).
4. A CO2 price at 74 EUR/t: yes or not now.

## The owner's picks and the build (2026-12-08)

Picks: (a) "Model checkers, fix timer"; (b) "Price cycling, 1630 C limit"; (c) "Silo held
by supply"; (d) "Yes, ETS 74 EUR/t". Boost and the tilt as proposed. The crown's square
law and the boost's 2.4 MW are accepted unsourced.

Where the build differs from the text above, and why:

- **The timer stays at the plant's 25 minutes** (Hubert's 20 to 30 [S15], the plant's
  value since v1), not the 20 minutes above, which came from a search summary.
- **Cullet beyond the supply pays the gas it would save later**, 2.5 % of the design's
  gas per 10 points, at the gas price and its CO2 (21 EUR/t), not 65 EUR/t. Since the
  supply fixes the cullet used over time, the batch's price and its process CO2 cancel
  out. At 65 EUR/t a tonne drawn early would have saved about 111 EUR (batch 75, its CO2
  15, gas 21), so emptying the silo would have paid: a static saving the rule above
  forbids.
- **The crown is charged only for its cycling**, `(s / s_ref)^2` of a campaign: the
  nominal campaign is the same for every policy and is left out of the score.
- **Electricity is the gas price's own release and band** (Eurostat, H2 2025), so the
  two prices compare like for like.
- **The design tilt is 0**: on the normal day, held at the reference's fining setpoint
  for 40 days, the least steady cost among tilts -0.3 to 0.3 is at 0
  (`scripts/glass_slow_settle.py tilt`, bob, 2026-12-08). The design state is unchanged.

## New sources

- [N1] AGC Glass Europe, electro-boosting, https://www.agc-glass.eu/index.php/en/sustainability/decarbonisation/electro-boosting (read once)
- [N2] P. Barroso, Electrical boosting: assessment of the electric energy transfer in glass furnaces, MSc thesis, FEUP, https://repositorio-aberto.up.pt/bitstream/10216/152394/2/637974.pdf, section 2 and abstract (read once)
- [N3] AGC Glass Europe, recycling, https://www.agc-glass.eu/en/sustainability/environmental-achievements/recycling (search summary, to read)
- [N4] Deloitte for Glass for Europe, Economic study on recycling of building glass in Europe (2016), https://www.glassforeurope.com/wp-content/uploads/2018/04/Economic-study-on-recycling-of-building-glass-in-Europe-Deloitte.pdf, savings list and cullet price (read once)
- [N5] Glass International 2008 no. 6 p. 33, https://ilis.de/wp-content/uploads/pdf/en/glass_intl_2008_6_033.pdf (search summary, to read)
- [N6] A furnace patent giving 15 to 30 minutes, found by search, to identify and read
- [N7] A furnace control patent (20-minute reversal, air at 1000 to 1300 C), and US3527445A, reversal triggering, https://patents.google.com/patent/US3527445A/en (search summaries, to read)
- [N8] Hamzeh and Sadrameli, Modeling and simulation of a side-port regenerative glass furnace, Iran. J. Chem. Chem. Eng. 23 (2004), https://www.ijcce.ac.ir/article_8142_649dd3c8fa74220a40d4b54e38ec9d21.pdf, Figs. 5, 7, 11, 12 (read once)
- [N9] US6313057B1, alkali resistant silica refractory, https://patents.google.com/patent/US6313057B1/en, background (read once)
- [N10] ESMA, carbon markets report 2026, https://www.esma.europa.eu/sites/default/files/2026-07/ESMA50-481369926-34622_Carbon_markets_report_2026.pdf (search summary, to read)
- [TR5] Balandis, Nizeviciene, Science of Sintering 43 (2011) 295-303, silica crown corrosion (read once; REALITY.md's [TR5])
