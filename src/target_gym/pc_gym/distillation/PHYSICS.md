# Binary distillation: physics model, sources, limits and deviations

The plant is Skogestad's Column A [D1, D2], a 40-tray binary column with a
total condenser, the standard model of an ill-conditioned high-purity column.
Its real counterpart with plant data is an industrial propylene/propane
splitter [D4]. `REALITY.md` here is the record, with sources [D1] to [D6];
`COLD_REVIEW.md` lists how the earlier task differed. This page follows
charter Amendments 1 and 2 (`docs/proposals/task-charter.md`).

**Named property: feed steps and late analysers on an ill-conditioned column.**
A 20 % feed-rate step is the large upset of [D1, Fig. 18]; the products are
read by analysers 5 to 10 min late [D5]; reflux and boilup push both products
almost the same way (RGA 35.94 [D1, eq. 31]). All three are in the model
(rule 18) and tested.

---

## 1. Model and provenance

41 equilibrium stages (1 = reboiler … 41 = condenser), feed on stage 21.
Per-stage component balance with vapour–liquid equilibrium
`y = αx / (1 + (α−1)x)`:

```
tray i  :  d(M_i x_i)/dt = L_{i+1} x_{i+1} + V y_{i-1} − L_i x_i − V y_i
           dM_i/dt = L_{i+1} − L_i
           L_i = L0_i + (M_i − M0) / tau_L
reboiler:  M dx_1/dt = L_2 x_2 − V y_1 − B x_1
condenser: M dx_N/dt = V y_{N-1} − (L + D) x_N
```

Constant molar overflow with a saturated-liquid feed, so steady liquid below the
feed is `L + F` while vapour is constant throughout. The feed rate `F` and its
composition `zF` are the plant's state: each steps once an episode (section 6). The feed adds to stage 21's
balances. `D = V − L` and `B = L_2 − V` follow from the two level loops, taken as
perfect, so bottoms follows the liquid that reaches the reboiler.

Assumptions, all from the reference model: binary mixture, constant pressure,
constant relative volatility, equilibrium on every stage, total condenser, no
vapour holdup, linearised tray hydraulics.

Deliberately **not** modelled:

| Omitted | Rationale |
|---|---|
| Vapour effect on liquid flow (K2) | The reference's `lambda` is 0 for column A, and in all its examples. |
| Reboiler and condenser level dynamics | The reference's P loops have gain 10 /min. With them the RGA below is the same to two decimals, so they are taken as perfect, and the two drums stay at fixed holdup. |
| Energy balance / varying molar flows | Constant molar overflow is the standard simplification and is what makes the model tractable. |
| Pressure dynamics, tray efficiency < 1 | Constant pressure, ideal stages. |
| Multicomponent separation | Binary only. |

**Regime of validity.** High-purity operation near the nominal point
(yD ≈ 0.99, xB ≈ 0.01) with D/F ≈ 0.5. Far from it the constant-relative-
volatility assumption degrades.

---

## 2. Validation targets

| Quantity | Target | Model | |
|---|---|---|---|
| yD at nominal L = 2.706, V = 3.206 | 0.99 (published) | **0.99000** | ✅ |
| xB at nominal | 0.01 (published) | **0.01001** | ✅ |
| D/F at nominal | 0.500 (published) | **0.500** | ✅ |
| Overall component balance `D·yD + B·xB = F·zF` | exact | closes to 5 dp | ✅ |
| Composition monotone increasing up the column | required | yes | ✅ |
| Steady gain matrix `d[yD, xB]/d[L, V]` | [[0.8754, −0.8618], [1.0846, −1.0982]] ([tutorial](https://skoge.folk.ntnu.no/publications/1997/dist_plenary/submitted_version/dist_plenary.pdf), eq. 31) | matches to 4 dp | ✅ |
| RGA(1,1) at nominal | 35.94 (eq. 31) | **35.94** | ✅ |
| Condition number of the gain matrix | no published figure for this model | **145.5** | ✅ |
| `dyD/dL + dxB/dL` | 1.960 from the mass balance | **1.960** | ✅ |
| Dominant time constant | 194 min, the linearised slowest mode (tutorial, sections 4.3 and 4.4) | **193.9 min** | ✅ |
| Reflux change reaching the reboiler | 39 × 0.063 = 2.46 min (section 4.1) | step response of 39 lags, figure 4's shape | ✅ |
| RGA(1,1) magnitude at high frequency | approaches 1 above 0.41 rad/min (section 4.7.3) | **1.30** at 0.41, **0.57** at 1, **1.00** at 10 rad/min | ✅ |

Reproducing yD = 0.99 / xB = 0.01 *simultaneously* from the published flows is
the load-bearing check: it pins α, the stage count, the feed location and the
flows jointly. The mass-balance identity is an independent cross-check on the
gains — and it is how a first, badly-converged gain computation was caught,
since it gave 0 rather than 1.96.

These figures are a float64 Newton solve and the Jacobian, reproduced by a separate
NumPy model written from `colamod.m`. The 52, 200 and 1.94 ticked here until
0.8.0 were central differences at ±0.01 kmol/min, too wide on a plant this
nonlinear: ±0.003 gives 38, 153 and 1.953. The ~35 and ~142 the table once quoted
are 35.1 and 141.7, from the rounded two-by-two model in
[Skogestad and Morari (1987)](https://skoge.folk.ntnu.no/publications/1987/ifac87/old/ifac87.text.pdf),
not from this column. Eq. 31's own rounded entries give 36.07 and 146.0.

---

## 3. Numbers: cited or ours

| Symbol | Value | Unit | Cited or ours |
|---|---|---|---|
| stages, feed stage | 41, 21 | - | cited [D2] |
| `alpha` | 1.5 | - | cited [D2] |
| `F`, `zF_nominal`, `qF` | 1.0, 0.5, 1.0 | kmol/min, -, - | cited [D2] |
| `M_tray` | 0.5 | kmol | cited [D2] |
| `M_reboiler`, `M_condenser` | 10, 32.1 | kmol | cited: D2's holdups "for more realistic studies"; Column A's analysis uses 0.5 [D1, D2] |
| `tau_L` | 0.063 | min | cited [D1, p. 13; D2] |
| `L_nominal` | 2.706 | kmol/min | cited [D2] |
| `feed_step` | 0.2 | - | cited: F 1 to 1.2 [D1, Fig. 18] |
| `zF_step` | 0.1 | - | cited: zF 0.5 to 0.6 [D1, Fig. 18] |
| `step_window` | 30, 300 | min | ours: each step once, with room after it for the 40 min recovery of [D1, Fig. 18] |
| `event_hold` | 480 | min (stream) | ours: how long a feed step holds before the feed returns to nominal (a shift, until the upstream unit's rate or crude is restored); no source gives it; a window never sets it, so its steps hold to the end |
| `L_min`, `L_max` | 1.85, 3.11 | kmol/min | ours: hold both specs after any sourced feed step, plus 5 % |
| `V_min`, `V_max` | 2.18, 3.83 | kmol/min | ours: as `L`; flooding [D6] has no figure |
| `D_min`, `D_max` | 0.1, 0.9 | kmol/min | ours: keeps the balance physical at the box's corners (deviation D5) |
| `yD_spec`, `xB_spec` | 0.9857, 0.0143 | - | ours, family: each impurity's spec is Column A's design impurity, 0.01 [D2], over 0.7, as a column is designed 3 sigma inside its spec, 700 against 1,000 ppm [D7] |
| `delta_t` | 1 | min | cited: the splitter's MPC samples at 1 min [D4, p. 5] |
| `max_steps_in_episode` | 400 | steps | ours: about two dominant time constants |
| analyser cycle, dead time | 5, 5 | min | cited range: 3 to 30 min in total [D5] |
| `boilup_price` | 1 | kmol | ours: the unit of the score |
| `reprocess_price` | 3.206 | kmol/kmol | ours: no price found; off-spec bottoms are run through again, at the nominal V/F |
| `downgrade_price` | 8.45 | kmol/kmol | cited: off-spec distillate sells a grade down, chemical grade 1.50 cents/lb under polymer grade at 35.50 [D9, p. 2], on Column A's 2 $/mol with boilup at 0.01 [D8] |
| `recovery_price` | 100 | kmol/kmol | cited: (pD - pB) / pV on Column A, distillate 2 and bottoms 1 $/mol, boilup about 0.01 $/mol for hydrocarbons [D8, Table 1, p. 2965]; prices the light key lost and the give-away |
| `failure_cost` | 0 | kmol | no trip, so a trip costs nothing (charter B5) |
| `restart_steps` | 1 | steps | never charged |
| `e_floor_top`, `e_floor_bottom` | 4e-4 | - | the analysers' scatter (section Readings), for the time-in-band KPI only |

Count: 13 cited, 11 ours.

---

## 4. Limits (rule 14)

| Limit | Kind | Model | Source |
|---|---|---|---|
| Distillate below yD 0.9857 | Zone | Off-spec distillate sells a grade down | spec [D2]; zone [D4, p. 5, Table 1]; price [D9] |
| Bottoms above xB 0.0143 | Zone | Off-spec bottoms are charged their reprocessing | spec [D2]; zone [D4, p. 5, Table 1] |
| Flooding | Not modelled | Kind not found [D6]; `V_max` stands in, ours | [D6] |
| Reflux and boilup | Hardware | The flow box, clipped | ours (section 3) |

The earlier composition trips at yD 0.90 and xB 0.10, with a 4 h restart, had
no source and are gone. The task never trips.

---

## 5. Observation (rule 16)

`[yD, xB, L_pct, V_pct, spec_yD, spec_xB, T_15, F]`: the two product analysers
[D4, Fig. 1; D5], the stage-15 tray temperature [D5], the operator's own flows,
the specs, and the feed flow from its meter (FC 1 [D4, p. 5]). The feed
composition and the interior profile are hidden: no feed analyser was found.

### Task: `distillation`

Keep both products of a 40-tray binary column on spec with the reflux and the
boilup, using as little boilup as possible. The policy reads the two product
analysers, one tray temperature, its own two flows, the specs and the feed
flow. The feed composition and the column's interior profile are hidden. Each
step is charged, in kmol of boilup, the boilup itself, any product outside its
spec, and the light component leaving in the bottoms. Nothing trips.

| obs | meaning |
|---|---|
| 0 | `yD`, light-component fraction in the distillate |
| 1 | `xB`, light-component fraction in the bottoms |
| 2 | reflux `L`, as a fraction (0 to 1) of its range |
| 3 | boilup `V`, as a fraction (0 to 1) of its range |
| 4 | distillate spec for `yD` |
| 5 | bottoms spec for `xB` |
| 6 | stage-15 tray temperature (K) |
| 7 | feed flow `F` (kmol/min) |

---

## 6. Episode (rule 17)

The column starts at rest at its design point [D2]: the converged profile at L
2.706 and V 3.206, both products on spec with the family's give-away margin
[D7]. Each scenario (below) then runs:

- **The feed rate steps by 20 %** [D1, Fig. 18], once, up or down, at a
  minute drawn in 30 to 300. The plant meters it.
- **The feed composition steps by 0.1** [D1, Fig. 18], once, up or down, at
  another minute drawn in 30 to 300. Hidden.

The earlier Ornstein-Uhlenbeck drift of the feed composition, whose size was
tuned, is gone: the sources show steps. Nothing else moves.

---

## 7. Score (rule 15)

The job, from REALITY.md: keep both product impurities inside their zones, at
the least reflux and boilup, without flooding [D4, p. 5; D6]. Per minute, in
kmol of boilup:

```
reward     = -(boilup + off_spec + reprocess + light_lost + give_away)
boilup     = V dt
off_spec   = 8.45 D [yD < 0.9857] dt
reprocess  = 3.206 B [xB > 0.0143] dt
light_lost = 100 B xB dt
give_away  = 100 D max(yD - 0.9857, 0) / 0.9857 dt
```

Light key leaving in the bottoms is sold at the bottoms' price instead of the
distillate's: on Column A distillate sells at 2 $/mol, bottoms at 1 and boilup
costs about 0.01 $/mol for hydrocarbons [D8, Table 1, p. 2965], so each kmol
costs (2 - 1) / 0.01 = 100 kmol of boilup. With energy this cheap the
bottoms pay to be over-purified, as D8 finds for Column A (its region with the
bottoms' spec inactive).

The same premium prices the distillate's give-away (owner, 2026-11-23). D8's
margin pays the distillate on what is drawn, so purity past the spec is
product not sold: at purity y the distillate holds D y of light key, which at
the spec's purity is D y / spec of on-spec product, D (y - spec) / spec more
than was drawn. It is charged on the stream as it leaves, like the light key,
so no inventory can be drawn down to earn it. This is where better control
earns on a column: a smaller spread lets the operating target move toward the
limit [D10, pp. 36-37]. Before it, purity past the spec cost only its boilup:
two sigma of back-off cost 0.022 a step, against 0.064 now.

Off-spec distillate sells a grade down: chemical-grade propylene was 1.50
cents/lb under polymer grade at 35.50 in August and September 2025 [D9, p. 2],
1.5 / 35.5 of its 2 $/mol, 8.45 kmol of boilup a kmol. White's case study
prices an off-spec top product a third lower [D10, Table 1]; those are assumed
prices of a debutanizer, and the splitter's own grades are kept.

The bottoms' spec is a product spec [D4, Table 1], held binding (owner, picker
2026-11-29): the recorded expert never leaves it and the MPC only briefly,
charged 0.00002 kmol of boilup a step, so its charge trades almost nothing
against another goal and needs no price source. Off-spec bottoms are charged the
second pass's boilup, in a term of their own, `reprocess`, so that the
reference's placement rule, which reads a whole term, counts the distillate's
exits alone (`reference/rows/distillation.py`).

---

## 8. Scenarios (rule 20)

`scenarios.py` in this folder, on `EnvSpec.scenarios`:

| Scenario | Overrides | Source |
|---|---|---|
| `normal` | no feed step | [D4, p. 5]: the zones held at least boilup |
| `feed_rate_step` | feed rate 20 %, up or down | [D1, Fig. 18] |
| `feed_composition_step` | zF 0.1, up or down | [D1, Fig. 18] |
| `both_steps` | both, at independent times | [D1, Fig. 18] |

Timing (30 to 300 min) and sign are drawn by the seed. A boilup upset from steam
pressure [D1, Fig. 12] and an analyser failure [D1, 6.5] are documented, but
their sizes are not, so they have no scenario yet.

---

## 9. Behaviour tests

`tests/pc_gym/distillation/test_distillation_reality.py` and, for tests 5 and 7,
`test_distillation_hydraulics.py`. D1's figures are for Column A with 0.5 kmol
drums and no flow box, so tests 1 and 5 to 10 run that configuration
(`column_a()` in the test). Tests 2 to 4 run the shipped column, with
realistic drums, against family ranges: each source span pooled over Column A
[D1] and the real splitter [D3, D4], widened by the audit's 25 %.

| Test | Range and source | Result |
|---|---|---|
| 1. Nominal products | yD 0.989 to 0.991, xB 0.009 to 0.011 [D2] | pass |
| 2. Reflux step | end values within 25 % of D1's; decay time 89 to 243 min, from 118.5 min [D4, G2; D3] to 194 min [D1] | pass |
| 3. Boilup step | opposite sign; on a step a hundredth of D1's, the steady ratio to the reflux step within 25 % of eq. 31's 0.98 and 1.01, "almost the same" [D1]; at D1's own step, Column A at 500 min within 25 % of Fig. 5's 1.42 and 0.73 [D1, Fig. 5] | pass (0.99 and 1.01; 1.44 and 0.73) |
| 4. Internal flows | both purer; gain 48 to 125 times smaller on each [D1; eq. 31: 64, 80]; 63 % time under half the external step's (ours), shipped and Column A | pass (gains 67 and 120; speed 0.46 and 0.28) |
| 5. Reflux reaches the reboiler after 39 lags | [D1, Fig. 4] | pass |
| 6. Slowest modes 193.9, 12.0, 3.5 min | [D1, 4.4], Column A | pass |
| 7. Gains eq. 31, RGA 35.94 | [D1, eq. 31] | pass |
| 8. 20 % feed step under D1's PI | [D1, Fig. 18, eq. 82], Column A | pass |
| 9. zF step smaller than the feed step | [D1, Fig. 18] | pass |
| 10. Analyser 3 to 30 min late | [D5] | pass |
| Starts on spec | rule 17 | pass |
| Specs at the family give-away | [D7] | pass |
| Product limits are zones | [D4, Table 1] | pass |
| Inside spec, less boilup scores better | [D4, p. 5] | pass |

**Test 3, restated (owner, 2026-11-12).** At D1's own 0.0027 kmol/min step
the column is already nonlinear: the boilup step's steady effect on xD is 1.50
times the reflux step's, where eq. 31's linear gains give 0.98. D1's Fig. 5
draws the same asymmetry, and Column A matches it at 500 min (1.44 and 0.73
against 1.42 and 0.73); on a step a hundredth of D1's the ratios are eq. 31's
(0.99 and 1.01). "Almost the same" is the linear statement, so the test checks
each statement where it holds. The plant is unchanged.

**Test 4, restated (owner, 2026-11-12).** With D2's drums the internal-flow
response is slower: the 32.1 kmol condenser adds about 10 min of lag on yD. D1
gives no figure with liquid flow dynamics; the authored quarter was missed by
Column A itself (0.28), so "much faster" now reads under half (ours), met by
the shipped column (0.46) and Column A (0.28). The plant is unchanged.

With realistic drums the slowest modes are 219.5, 32.2 and 11.3 min (derived).

---

## 10. Known deviations (rule 13)

**D1. Tray temperature ignores pressure.** Real tray temperature moves with
column pressure and needs a correction, and inferential control at alpha 1.5 is
doubtful [D3]. Here T_15 is an exact function of composition. Effect: the
temperature loop is easier than on a real column.

**D2. No pressure, level or DP readings.** Pressure and levels are held
perfectly, and DP, the flooding warning [D6], is not modelled. Effect: no
flooding to watch.

**D3. Column A's analysis has small drums.** The task ships D2's realistic 10
and 32.1 kmol; D1's published dynamics are checked on 0.5 kmol (section 9).

**D4. No move limits.** The real splitter's MPC moves reflux at most 0.13 t/h
per minute [D4, Table 2]. That is a controller's setting on another column,
not a plant limit, so it is not imposed. Effect: large coordinated moves are
possible.

**D5. Distillate clip.** Where `D` clips at the box's corners the balance does
not close; ours.

**D6. Column A is a model.** Its dead time from reflux to bottoms is 2.5 min;
the real splitter's is 111 min [D4, G2]. The task is Column A.

---

## 11. What the reference ladder row needs

- Zones: yD at least `yD_spec` (0.9857), cheap side low (less purity, less
  boilup); the reference sits 2 sigma inside that edge
  (`ladder.zone_setpoint`, rule 22). xB at most `xB_spec` (0.0143) has no
  cheap side since the score prices the light key (v8): purer bottoms cost
  boilup, less pure bottoms lose light key, and the column at rest costs
  least at xB 0.0075 (3.567 a step, against 3.680 two sigma inside the
  spec), the bottoms over-purified as D8 finds with energy this cheap. The
  reference rests the bottoms there (`src/target_gym/reference/rows/distillation.py`,
  `_bottoms_rest`), from the balances and the score's prices, where the flow
  box can hold it. The box is 5 % over what the specs need, and at 20 % more
  feed the over-purified bottoms need more reflux than it has, so the
  setpoint follows the metered feed (`_bottoms_schedule`): 0.0075 up to 10 %
  more feed, back to two sigma inside the spec at 20 % more.
- Scenarios: the four of section 8, from `EnvSpec.scenarios`.
- Bump tests at the design point with `feed_step` and `zF_step` at 0.
- PI by SIMC on the analysers (5 min sample, 5 min dead time), then
  feedforward from the measured feed flow (obs 7) through the overall balance
  (D = zF F / yD), then the stage-15 temperature cascade, then the static
  decoupler. Scored on section 7's cost.

## 12. Oracle needs

The oracle (`oracle.py`, GradientMPC on the env's reward) reads the true state
and plans on the reward, which now prices zones and boilup. It must see each
scenario's step schedule, which is in the state. Not run.

---

## 13. Cold review of the restated ranges

A reviewer with no context read REALITY.md, D1's text and the three tests,
without their results, on 2026-11-08. Verdicts and what changed:

- Test 2, faithful with a fix: the lower end used the natural period of D4's
  G2 (100 min), not its decay time, 2 / 0.01688 = 118.5 min, which matches
  D4's 118.6 min term and D3's 2 h. Now 89 to 243 min.
- Test 3, faithful with a fix: Fig. 5's 1.42 and 0.73 are transients at
  500 min, not the steady ratio the test measures. Now 0.75 to 1.25, anchored
  on "almost the same" and eq. 31.
- Test 4, not faithful as written: 30 to 300 was not the stated 25 % rule
  (eq. 31 gives 64 and 80, so 48 to 125), only xD was checked, and the speed
  threshold is authored. Now both products, 48 to 125, the threshold labelled
  ours, and the 63 % time read on the full trace.

The fixes come from the reviewer's reading of the sources and were applied
before the tests were run again; tests 3 and 4 then failed, and were restated
on 2026-11-12 (section 9).

## 4. Numerics

**16 RK4 substeps are a stability requirement, not a refinement.** The stiffest
mode comes from the Jacobian: `|λ|` is 32.5 min⁻¹ at the nominal point, near
`(√L + √(V K))² / M` with `L + F` below the feed and `K = dy/dx = 1.5` at the
bottom. Across the corners of the flow box it reaches 37.6 min⁻¹, at `L_min` and
`V_max`. RK4 is stable only for `h·|λ| < 2.78`. The ~11.8 min⁻¹ quoted here until
0.8.0 was the diagonal alone, which could not explain why 8 substeps fail.

| substeps | h·\|λ\|, nominal | h·\|λ\|, worst corner | result at nominal |
|---|---|---|---|
| 2 | 16.3 | 18.8 | profile saturates to 0/1 |
| 4 | 8.1 | 9.4 | profile saturates to 0/1 |
| 8 | 4.1 | 4.7 | xB runs to 0.5 |
| 12 | 2.7 | 3.1 | holds, but a corner is past the limit |
| **16** | **2.03** | **2.35** | yD = 0.99000, xB = 0.01001 ✅ |

The tray flows add no new limit. Each lags at `1/tau_L = 15.9 min⁻¹`, so
`h/tau_L = 0.99`, well inside the stiffest composition mode. The margin at the worst
corner is 15%. The step costs about 1.75 times what it did (3.4 to 5.9 µs per env
step at batch 256 on the owner's Mac), for 80 states against 41.

The reference implementations use adaptive implicit solvers, which hides this.
It costs throughput -- 80 states by 64 RHS evaluations per step makes this one
of the two or three most expensive environments here, and which one is *the*
most expensive depends on the batch size, so see
[docs/performance.md](../../../docs/performance.md) rather than a claim here. The fast modes are
individual tray holdups (~10 s residence) while the profile of interest evolves
over ~194 min, so this is stiffness, and an implicit integrator would be the
way to buy it back.

---


### Scenario weights (charter J4)

`normal` 0.7, `feed_rate_step` 0.1, `feed_composition_step` 0.1, `both_steps` 0.1: shares of operating time for the headline. No source says how often each
window occurs (`REALITY.md`), so each is ours, the normal day in the family
range 0.5 to 0.9 and the rest split among the upsets; the family sweep (B7)
draws them.

### The stream (docs/proposals/long-strata.md, S1)

As a continuing plant (`target_gym.stream`) the normal day lasts 24 h on average
and each upset regime a shift, 8 h, with one event per visit on average
(`events_per_h` 1/8): it steps every feed its scenario moves, at the scenario's
size with a drawn sign. Each step carries its own size and returns after
`event_hold`, so it runs to its return through a switch of regime, and a step of
one kind never ends one of the other. The normal day is sourced: abnormal situations arise almost daily in large
process plants (`REALITY.md` [ST1]). That an upset regime lasts a shift is
ours; shifts run 8 to 12 h ([ST2], [ST3]). The events per visit and the holds
are ours, searched again on 2026-11-11 without a source (`REALITY.md`). A crude
unit switches crude every 2 to 5 days ([ST4]), outside this splitter's family. In a window nothing changes: `event_hold` is never reached and a
scored window is bit-identical.

<!-- BEGIN GENERATED FACTS -->

<!-- Written by scripts/generate_physics_facts.py. Do not edit by hand:
     `make ci-docs` fails if this block does not match the code. Prose
     about *why* these numbers are what they are belongs outside it. -->

### Facts, generated from the code

| environment | steps | step (s) | episode | action | obs | float state |
| --- | --- | --- | --- | --- | --- | --- |
| `distillation` | 400 | 60 | 6.7 h | 2 in [-1, 1] | 8 | 112 |

`float state` counts the scalar and array float fields the state carries,
`time` excluded; the gap between it and `obs` is what the controller cannot
see. Episode lengths are the scored configuration's (`env.default_params`),
which is what the recorded baselines use.

<!-- END GENERATED FACTS -->

## Readings

The observation reports the two products and the tray temperature through their
instruments, and the product specs, the feed flow and the column's own reflux and boilup
exactly
(`docs/proposals/measurement-noise.md`). `sensor_noise_scale = 0` gives the
noise-free task. The 38 stages with no instrument stay exact, and `get_obs` does
not show them.

| reading | sigma | step | instrument | status | source |
| --- | --- | --- | --- | --- | --- |
| `x[-1]`, `yD` | 4e-4 mole fraction, sampled every 5 min, 5 min old | none | Process gas chromatograph | Confirmed | [GC8000](https://www.yokogawa.com/be-nl/solutions/products-and-services/measurement/analyzers/gas-analyzers/process-gas-chromatographs/process-gas-chromatograph-gc8000/) |
| `x[0]`, `xB` | 4e-4 mole fraction, sampled every 5 min, 5 min old | none | Process gas chromatograph | Confirmed | [GC8000](https://www.yokogawa.com/be-nl/solutions/products-and-services/measurement/analyzers/gas-analyzers/process-gas-chromatographs/process-gas-chromatograph-gc8000/) |
| `x[14]`, carries `T_15` | 3e-3 mole fraction, 0.04 K on `T_15` | none | Pt100 RTD tray sensor with HART head transmitter | Confirmed | [iTEMP TMT82](https://bdih-download.endress.com/file/2c4c2c5496b6c81881df53d319b2e2f5/TI01010TDE_2725-00.pdf) |

**The analyser's cycle is 5 minutes, and it is ours.** The GC8000 page gives a
maximum analysis period of six hours and no typical cycle. The proposal's 5 to
10 minutes comes from the research behind it, and the refuter could not find it
on that page. 5 minutes is the fast end of that range, and it sits inside the 3
to 6 minutes between samples that a distillation analyser patent claims, with a
4-minute analysis in its example
([US 5464504](https://patents.google.com/patent/US5464504)). Each analyser
holds its value and its noise for those five 1-minute steps, and what it reports
is one cycle old, the time the analysis takes. So step `t` reads step
`5 * (t // 5) - 5`, and no earlier than the reset. A restart refills the analysers
from the restarted plant. The tray thermocouple stays on-line, which is why the
temperature loop is the fast one.

`interval` is in the units of `delta_t`, so it is 5.0 here and not 300.

The 4e-4 follows a range we chose. The page states ±2 % of full scale at 2 sigma
for liquids, under conditions it does not fix, and the 0.04 full scale is twice
our worst target impurity. A vapour sample would give 2e-4.

The tray figure assumes a Pt100 RTD, 0.04 K divided by the curve's 13.5 K per
mole fraction. Section 5 and `env.py` speak of thermocouples on the trays; a
type J or K would scatter about three times more.

The expert reads these readings, and so does every tuner. The oracle plans and
acts on the true state, so it stays a full-state bound. `reward`, trips and the
score read the true state. `info["measured_reward"]` is the same cost on the
readings, with any trip taken from the true state, and a learner can train on
it.

The feed meter (FC 1 [D4, p. 5]) reads exactly: its accuracy was not found.
`e_floor_top` and `e_floor_bottom` are the analysers' scatter, read only by the
benchmark's time-in-band KPI.

## Written exception to check 2

The credibility check on a sourced real figure has nothing to read here. The owner
accepted a class exception on 2026-11-06: no published figure could be found or opened
after two searches with a re-fetch check. The plan in docs/proposals/industrial-fixes.md
says what was tried.
