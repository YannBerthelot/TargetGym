# cement_kiln to v1

The owner un-paused the kiln on 2026-12-05 ("Un-pause and build"), after a probe
found the only room of the four process and energy candidates: an
observation-only MPC 95 % under the expert on 4 seeds, in the old dimensionless
score (`scripts/prototypes/process_energy_probes/REPORT.md`). This page is the
build's contract: the job, the score and its prices, the owner's picks, and what
stays open.

## The job (item 1)

A kiln operator holds the clinker's free lime under the day's quality limit
while firing as little coal as the kiln allows, without stopping the kiln. The
agent sets the kiln burner's coal rate and the kiln speed every 30 s, reading
two pyrometers, the exhaust thermocouple, the feed weigher and the hourly lab
assay.

## The score (item 2): euros per 30 s step

| Term | Charges |
|---|---|
| `fuel` | the kiln burner's coal at its delivered price |
| `carbon` | the coal's CO2 at the EU allowance price |
| `off_spec` | the clinker made while discharge free lime is over the day's limit, at its whole value |
| `failure` | a trip: 24 h of the kiln's nominal clinker, once |
| edge charge | the heat the kiln ends the window without, at the coal's fuel and carbon cost per joule, and a fuller kiln credited at the same value (owner, 2026-12-07) |

The score reads every step after an hour's burn-in. Process CO2 and kiln speed
are not charged.

### Prices

Each figure was read by one agent and re-opened by a second on 2026-12-05.

| # | Price | Value | Source |
|---|---|---|---|
| P1 | coal | USD 113/t at 6,000 kcal/kg (25.1208 GJ/t), 2024 | IEA, Coal 2025, Prices and costs (ARA CIF) |
| P2 | exchange rate | 1.0824 USD per EUR, 2024 | ECB reference rate, EXR.A.USD.EUR.SP00.A |
| P3 | coal's CO2 | 94.6 t CO2/TJ (other bituminous coal) | EU 2018/2066, Annex VI, Table 1 (IPCC 2006) |
| P4 | EU allowance | EUR 64.8/t, 2024 average | EEA, use of auctioning revenues indicator |
| P5 | clinker | EUR 58.8/t, 2024 | Eurostat Comext DS-045409, extra-EU imports of CN 25231000 |
| P6 | free-lime limit | rejected above about 2 % ("for example"); 0.6 to 2.0 %, preferably 1.0 to 1.5 % | US 6,790,034 (Pretoria Portland Cement); US 5,650,005 (Lafarge) |
| P7 | free lime and strength | +1 % free lime, -2 % of 28-day strength | ZKG 1/2021 (N. Mahmud), from Alsop's handbook (2019) |
| P8 | a restart | preheating up to 30 h after long stops (re-bricking); restart heat up to 1,500 kcal/kg after a stop of 3 h or more | US 4,910,684 (FLSmidth) |

At the nominal rates a step's coal costs about EUR 5.8, its CO2 EUR 8.5, and the
step's clinker is worth about EUR 61.9.

### The owner's picks (2026-12-05)

1. Off-spec clinker: "Whole value if room holds both ends". Scored at EUR
   58.8/t. The task freezes only if the room holds at both ends of the bracket,
   EUR 1.2/t per % of free lime over the limit (P7, `off_spec_per_percent`) to
   EUR 58.8/t. The card's `unsourced_accepted` names the owner, 2026-12-05.
2. Free lime: "Drawn limit, agent's own margin". Each window draws its limit
   in 1.0 to 2.0 % (P6); the expert's setpoint is the limit less a margin from
   the zone rule ("Lowest with no exit", 2026-11-23, mirrored for an upper
   limit): `scripts/cement_kiln_margin.py`.
3. Restart: "Keep 24 h, noted unsourced". The card shows that tripping never
   pays at 3 h or at 30 h.
4. Chatter: "Sourced feeder rate limit". The search found no published rate
   limit for the coal feeder or the kiln drive in operation (the drive's 60 s is
   a start-up ramp; the 0.1 rpm a minute and "0.5 t/h" are controllers' own
   settings), so actuator wear stays unpriced and documented.

## Found while building, for the owner

- **PPO reaches most of the room (v1 record, 2026-12-07).** At the protocol's
  204,800 steps, PPO saves +10.1 % [+4.8, +16.0] over the frozen expert, and
  all 30 runs save between 2.5 and 12.7 % with no trip (147 s of training each).
  The observation-only MPC saves +12.3 % [+6.2, +17.6]. The room left past a
  plain learner is about 2 points. The weak point is the rule-scaled expert,
  which makes off-spec clinker on 9 of the 10 scoring seeds at the whole value.
- **A gameable end, closed (gate, 2026-12-06; owner, 2026-12-07).** With the
  edge charge one way only, holding the fuel at its minimum over the window's
  last 1 to 3 min paid on all ten scoring seeds, up to 0.5 % of a window: on 4
  of 10 seeds (203, 206, 208, 209) the expert ends the window with more heat than
  it started with, so a cut's lost heat was free. Elsewhere the heat a cut takes
  out is 88 to 96 % of the coal and CO2 it saves; the rest would have left with
  the exhaust. The owner picked "Charge both ways": a fuller kiln is credited at
  the same value, so a cut keeps only that exhaust share, and filling the kiln
  at the end loses it (`scripts/prototypes/process_energy_probes/kiln_end.py`).
  Re-measured on the scoring seeds (2026-12-07): a 1 min cut keeps EUR 0.3 to
  1.4 (5 to 8 % of the coal and CO2 it saves), 2 min EUR 0.9 to 3.7 (7 to 10
  %), 3 min up to EUR 6.4 (8 to 12 %, and costs on two seeds), at most 0.065 %
  of a window; 5 min pays on one seed only, and longer cuts trip.
- **Burn-in.** The reset lines the kiln out at its nominal fuel, 1.72 % free
  lime, whatever the day's limit. On about 72 % of windows any policy starts
  over the limit and needs 25 to 30 min to come under it. The score reads from
  step 120 (an hour, about two transport delays).
- **The zone rule's outcome.** With the grid-scaled expert, at every margin
  from 0 to 0.5 % under the limit (the zone's centre) the expert made off-spec
  clinker on at least 3 of the 10 placement seeds (110, 115, 116) after the
  burn-in. With the rule-scaled expert (below) the rule again keeps the centre,
  0.5 %: it holds 111 and 118, and 110, 115, 116 and 117 go over the limit from
  every candidate (unheld).
- **The expert's scaling.** The two scaling factors of the fuzzy supervisor
  were picked by a grid on cost (audit of 2026-11-02), not by a written recipe.
  They are now set by the two rules below.

- **Room on the money score** (observation-only MPC planned at the whole value,
  seeds 200 to 209, trip-free; `scripts/prototypes/process_energy_probes/
  kiln_room.py`, raw episodes in `results/kiln_room/`):

  Against the grid-scaled expert (2026-12-05):

  | Re-plan, seeds | Scored at the whole value | Scored at the bracket's low end |
  |---|---|---|
  | every 10 steps, 200 to 209 | +5.3 % [+1.6, +8.7] | +3.6 % [+3.1, +4.0] |
  | every 10 steps, 200 to 203 | +9.0 % [-0.1, +16.1] | |
  | every step, 200 to 203 | +11.7 % [-1.2, +21.3] | |

  Against the rule-scaled expert, frozen as the reference (2026-12-06; the
  MPC's episodes are the same, only the reference changed):

  | Re-plan, seeds | Scored at the whole value | Scored at the bracket's low end |
  |---|---|---|
  | every step, 200 to 209 | +12.2 % [+6.2, +17.5] | |
  | every 10 steps, 200 to 209 | +9.6 % [+5.3, +13.4] | +3.8 % [+3.3, +4.2] |

  With the window's edge charged both ways (owner, 2026-12-07), re-planning
  every step on seeds 200 to 209, no trip: +12.3 % [+6.2, +17.6] at the whole
  value (the v1 record's MPC line, bob, 87a43a02) and +3.4 % [+2.8, +3.9] at
  the bracket's low end.

  The rule-scaled expert costs more than the grid's (it makes off-spec clinker
  on 9 of the 10 scoring seeds, EUR 0 to 2,800 a window), so the room grew. The
  room holds at both ends of the bracket, the owner's condition for the freeze.

  The room was +95 % in the old dimensionless score: that score charged the
  squared free-lime error, which the money score does not. What is left is the
  expert's off-spec clinker (EUR 0 to 1,700 a window) and 2 to 3 % of its coal.
  At the low end the MPC still plans at the whole value, so +3.6 % is a lower
  bound on an MPC priced there. An MPC episode costs about 4 min re-planning
  every 10 steps and 9.5 min every step.
- **Tripping never pays** at a 24 h or 30 h restart (lump EUR 178,000 and
  223,000 against the worst surviving episode's EUR 50,300 under random and
  extreme actions, `tests/test_failure_cost_bound.py`'s method), but it can at
  a 3 h restart (lump EUR 22,300).
- **Rate limits.** No published actuator rate limit was found for the coal
  feeder or the kiln drive in operation: actuator wear stays unpriced.
- **Spreads for the catalogue** (each re-read by a second agent): secondary air
  800 to 1050 C, 1250 C from the newest coolers (Hegde, ICR 2022; CII manual
  2012, p. 43); 90 to 95 % calcination after the lowest cyclone, at 850 to 900
  C held to +-10 C (Hegde), so the model's 800 C hot meal sits below the
  sourced range; free lime +0.33 points per LSF point at 1400 C (Miller, via the
  CII manual, p. 28), with an LSF standard deviation of 1 a best-practice target
  (Wilson, ZKG 2013); kiln shell loss 25 to 35 kcal/kg (CII, p. 54); belt
  weighfeeders 3 to 8 % in practice (one plant, ZKG 2018). Not found: a coal's
  lot-to-lot heating value, the feed's short-term scatter.

## The expert's two scaling factors, by rule (owner, 2026-12-05)

The owner picked "Re-derive by a rule": expert parameters come from a
practitioner recipe, never a search (2026-11-02). Both rules were written here
and committed before anything ran; the tuner runs them once on the training
seeds 100 to 109 and ships what they give. The burning-zone fuel PI (SIMC from
a fuel step), `T_bz_base`, `sp_trim_max` and `speed_halfwidth` stay as shipped.

1. **Free-lime half-width.** Half the sourced ideal free-lime band: 1.0 to 1.5
   % (P6, Pretoria Portland Cement's "ideal", Lafarge's "preferably"), a band of
   0.5 %, so `lime_halfwidth` = 0.25 % (0.0025). The owner's example ("half of
   it").
2. **Set-point step.** The rule block's design method: a fuzzy supervisor made
   linear (Jantzen 1998, as `docs/proposals/expert-protocols-process.md`
   section 5 writes it) is an integral controller, tuned by SIMC on a
   supervisory step test.
   - Test, on each training seed: the fuel PI closed, the trim frozen (step 0),
     400 steps at the shipped setpoint (eight residence times), then the
     burning-zone setpoint raised 12 K (5 % of the trim's 2 x 120 K range) for
     240 steps (2 h, about five residence times). Free lime is read every step
     from the discharge (a test samples more often than the hourly assay;
     ours), against an unstepped run on the same keys.
   - Fit a first-order-plus-dead-time model to each seed's response, take the
     median (k, tau, theta), and SIMC's PI with tau_c = theta (tight):
     Kc = tau / (k (tau_c + theta)), tau_I = min(tau, 4 (tau_c + theta)).
   - K_I = |Kc| / tau_I, in K per s per unit of free-lime fraction. On the rule
     base's linear part (trend OK) the trim moves 2 `step` e / `lime_halfwidth`
     a 30 s sample, an integrator of that gain, so
     `step` = K_I x `lime_halfwidth` x 30 s / 2.

Then the margin is placed again by the zone rule, the expert re-frozen, and the
room re-checked on seeds 200 to 209 before any record. If the room's interval
is not clear of zero, the build stops and the figures go to the owner.

What the rules gave (2026-12-06, `tune_industrial_experts.py --kiln-scaling`):
free lime moves -0.0304 % per K of setpoint, with tau 103 s and theta 155 s
(medians over seeds 100 to 109). SIMC then gives Kc = 1,089 per unit of
free-lime fraction and tau_I = 103 s, so K_I = 10.6 K per s per unit, and
`step` = 10.6 x 0.0025 x 30 / 2 = 0.398 K a sample (the grid had 0.1 K on a
0.4 % half-width). The zone rule keeps the margin at 0.5 %, and the room
re-check above is clear of zero.

## The rest of the build

| Item | State |
|---|---|
| 3 expert | Swain and Subudhi's rule base over the burning-zone PI, margin 0.5 %, frozen as the reference |
| 4 baselines | nothing, expert, observation-only MPC (10 seeds, every step), PPO, SAC |
| 5 room | observation-only MPC re-planning every step (owner, 2026-12-05), +12.2 % [+6.2, +17.5] on seeds 200 to 209 |
| 6 checks | published figure: specific heat about 3.3 GJ/t; tripping never pays; expert beats nothing; determinism; jit and vmap |
| 7 speed | 0.15 s an episode in a batch (probe) |
| certified | plain MC; the certified evaluator's RQMC cannot script the kiln's reset (its 4,000-step steady-profile march unrolls into 4.66 M equations) |
| catalogue | generic errors, sourced spreads, one or two PHYSICS.md deviations |
| gate, records | census, cross-stack canary, 1-seed MPC; labd jobs `tg-proc-kiln-*` |
| 8, 9 | card, Gymnasium ID, a plain-language page, the freeze as a draft PR held until the 0.8.0 tag |
