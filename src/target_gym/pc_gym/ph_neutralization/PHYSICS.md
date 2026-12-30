# pH neutralisation: physics model, sources, limits and deviations

The plant is a two-stage continuous pH neutralisation: a strong acid
neutralised by a strong base with a carbonate buffer, in two stirred tanks in
series, a member of the industrial effluent neutralisation family. Its
chemistry is the Hall and Seborg and Henson and Seborg bench rigs'; its
staging and retention are the family's. `REALITY.md` in this folder is the plant's record, with
sources [P1] to [P10]; `COLD_REVIEW.md` lists how the earlier task differed.
This page follows charter Amendments 1 to 3 (`docs/proposals/task-charter.md`).

**Named property: the titration curve.** The process gain swings by an order
of magnitude across the operating range, and the unmeasured buffer moves the
curve [P1; P2]. It is in the model below (rule 18).

---

## 1. Model and provenance

**Reaction-invariant formulation** (Gustafsson & Waller; Henson & Seborg).
Acid–base reactions are fast enough to sit at equilibrium, so the
thermodynamic state is fully determined by two quantities that the reaction
*cannot change* and which therefore obey ordinary CSTR mixing:

```
Wa = [H+] − [OH−] − [HCO3−] − 2[CO3²−]      (charge-related invariant)
Wb = [H2CO3] + [HCO3−] + [CO3²−]            (total carbonate)

V dWa/dt = q1(Wa1 − Wa) + q2(Wa2 − Wa) + q3(Wa3 − Wa)
V dWb/dt = q1(Wb1 − Wb) + q2(Wb2 − Wb) + q3(Wb3 − Wb)
```

That is stage 1, which also receives the basin's pump-back. Stage 2 is fed by
stage 1's outflow and its own trim valve, with the same mixing law
(`env.staged_velocity`); its outlet is the discharge.

pH is then the root of the charge balance — an *implicit algebraic* equation:

```
Wa + 10^(pH−14) − 10^(−pH) + Wb·(1 + 2·10^(pH−pK2))
                             / (1 + 10^(pK1−pH) + 10^(pH−pK2)) = 0
```

This split is what makes the model both cheap and brutal: two **linear** mixing
states per tank, with every bit of the nonlinearity in a scalar root-find. Solved
by 20-step bisection on [0, 14], to 1.3e-5 pH (`env.PH_BISECTION_STEPS`). The
residual is monotone in pH so bisection cannot fail, and a fixed step count keeps
it `jit`/`vmap`-friendly. Newton is unsuitable: the residual is near-vertical at
the equivalence point and Newton overshoots the bracket.

Deliberately **not** modelled:

| Omitted | Why |
|---|---|
| Temperature dependence of pK1, pK2 | Isothermal, as the bench rig. |
| Mixing dynamics | Each stage is perfectly mixed; the mixing delay is lumped into its probe's dead time (section Readings). |
| Electrode drift and fouling | Named failures [P5, pp. 2-3; P6], not modelled. Deviation D1. |
| Several buffer species | Carbonate only. Deviation D2. |

---

## 2. Numbers: cited or ours

Rule 1, with Amendment 3's rule 19: a number is cited, or ours inside the
family's documented range, or ours with a reason.

| Symbol | Value | Unit | Cited or ours |
|---|---|---|---|
| `V_s1`, `V` | 20000, 20000 | mL | ours, family: two stages [P3; P7], each over the 10 min retention [P4, p. 2] at the nominal 32.8 mL/s (10.2 min) |
| `q1`, `Wa1`, `Wb1` | 16.6, 3.0e-3, 0 | mL/s, M | ours: acid stream as the benchmark copies [P2], unverified |
| `q2_nominal`, `Wa2`, `Wb2` | 0.55, -3.0e-2, 3.0e-2 | mL/s, M | ours: buffer stream as copied from [P2], unverified |
| `Wa3`, `Wb3` | -3.05e-3, 5.0e-5 | M | ours: base stream as copied from [P2], unverified |
| `pK1`, `pK2` | 6.35, 10.25 | - | cited: carbonic acid constants at 25 C, as in [P2] |
| `q3_min` | 0 | mL/s | cited by absence: no source gives a floor on reagent flow |
| `q3_max` | 22 | mL/s | ours: valve size not found; covers the upsets |
| `q3_trim_max` | 2.2 | mL/s | ours, family: a tenth of stage 1's, as the 1 and 0.1 GPM final elements of [P4, p. 2] |
| `q2_noise_std`, `BUFFER_OU_THETA` | 0.35, 2e-3 | mL/s, 1/s | ours: buffering changes are sourced [P1; P2], their size and rate are not |
| `q2_min`, `q2_max` | 0, 2.5 | mL/s | ours: keeps the buffer flow physical |
| `acid_upset_size`, `acid_upset_ramp` | 0, 600 | -, s | ours: large acid changes are sourced [P3, p. 4], their size is not. 0.2 on the bad day; none by default, the normal day, the heaviest scenario |
| `flow_swing` | 0 | - | ours: influent flow swings (Amendment 3), metered [P3, Figure 2]; size not found. 0.2 on the bad day, none by default |
| `event_hold` | 2 | h (stream) | ours: how long an influent upset holds before it ramps back, until the producing unit's batch ends; no source gives it; a window never sets it, so its upsets never return |
| `window_upsets` | 1, 0 | - | the window's own upsets on (1), or off in a stream (0), which starts its own |
| `permit_low`, `permit_high` | 6, 9 | pH | cited: secondary treatment, "within the limits of 6.0 to 9.0" [P11] (was [P7]'s example product spec, pH 7 +- 1) |
| `excursion_limit` | 3600 | s | cited: no single excursion over 60 min [P8] |
| `sewer_floor` | 5.0 | pH | cited [P9] |
| `basin_volume` | 236.2 | L | ours, family "hours of flow" (Amendment 3): 2 h of nominal discharge |
| `pumpback_flow` | 4.15 | mL/s | ours: a quarter of the influent, so the basin drains in about 16 h |
| `setpoint_pH` | 6.45 | pH | ours: where the reference's rule places it (section 10), the lowest step of the permit's grid (6.0 to the centre 7.5 in ten steps of 0.15) at which the reference never leaves the permit; the set point is the operator's [P3, p. 4], lowered toward the limit while the discharge stays comfortably above it [P3, pp. 4-5] |
| `delta_t`, `max_steps_in_episode` | 5, 1440 | s, steps | ours: 2 h, past the 60 min excursion [P8] |
| `reagent_price` | 1 | L/L | ours: the score is reagent litres, the field plant's metric [P3, p. 9] |
| `excursion_price` | 1.667 | L/s | ours: no price found; a minute outside costs 100 minutes of hold reagent |
| `diversion_price` | 2 | L/L | ours: above reagent (Amendment 3): a diverted litre is pumped back and treated again, about 1 L of this dilute base per litre, plus the pumping |
| `failure_cost` | 13.0 | L | ours: the 720-step restart's 9360 L is above the worst episode the plant survives, 8879 L on its normal day under random actions (`tests/test_failure_cost_bound.py`). 9 L, the worst surviving step (outside, both valves full, diverting at full flow, 8.96 L), held for a step but not for that episode |
| `restart_steps` | 720 | steps | ours: a violation is charged another hour; no fine found |
| `e_floor` | 1.5 | pH | cited: the permit's half-width [P11], around its centre, which the observation shows; read by the time-in-band KPI only |
| `precision_floor`, `pH_min`, `pH_max`, `reagent_cost_weight` | 0.01, 2, 12, 0 | - | the retired version-1 reward only |

---

## 3. Limits (rule 14)

| Limit | Kind | Model | Source |
|---|---|---|---|
| Discharge outside pH 6 to 9 | Zone, timed | Priced per second outside; one excursion past 60 min is a violation, the trip. The clock runs whether or not the effluent is diverted (Amendment 3) | [P8]; range [P11] |
| Discharge below pH 5.0 | Protected | Diverted into a finite basin, priced per litre at 2 L of reagent, pumped back to stage 1 when the discharge recovers; an overrun basin is a violation | [P9]; diversion [P3, pp. 4-5]; basin Amendment 3 |
| Reagent valves | Hardware | 0 to 22 and 0 to 2.2 mL/s, clipped | ours (section 2) |
| Level | Not modelled | Continuous overflow tanks | [P4, p. 1] is a batch interlock |

The monthly allowance of 7 h 26 min outside [P8] is longer than an episode,
so only the 60 min rule is modelled. A violation restarts the plant on its
steady state at the set point (`base.failure_kernel`); a real one is reported
and the plant runs on (D5).

---

## 4. Observation (rule 16)

| obs | meaning | source |
|---|---|---|
| 0 | discharge pH, stage 2's probe (section Readings) | [P5, p. 1; P6] |
| 1 | stage-1 reagent valve, percent | the operator's own |
| 2 | the permit's centre, pH 7.5 | the permit [P11]; the operator's set point is the expert's own and the score never reads it, so the observation does not carry it |
| 3 | minutes outside the permit in this excursion | the monitor [P5, p. 2; P8] |
| 4 | stage-1 pH, its probe | a transmitter per stage [P3, pp. 4-5] |
| 5 | stage-2 trim valve, percent | the operator's own |
| 6 | influent flow, mL/s | the waste flow transmitter [P3, Figure 2] |
| 7 | basin level, percent | ours: an operator reads a basin's level |

The buffer flow, the acid strength and the invariants are hidden: no source
shows them measured.

### Task: `ph_neutralization`

Keep the discharge of a two-stage acid neutralisation inside its permit, pH 6
to 9, with a reagent valve on stage 1 and a trim valve on stage 2, without
overdosing. The policy reads both stages' pH probes, its two valves, the
influent flow, the time spent outside the permit and the diversion basin's
level. The buffer flow and the acid strength are hidden. Each step is charged,
in litres of reagent, the reagent used, the time outside the permit, and the
effluent diverted while the discharge is below pH 5, on the metered flows (the
influent and both valves; the unmetered buffer stream, about 2 % of the outflow
at nominal, is not charged, so a measured reward can compute the cost; audit
tasks-process-3, ph_neutralization-dev7). One excursion longer than
60 min, or an overrun basin, is a violation and is charged as a restart.
Most of the room between the reference and the ceiling comes from where the set
point sits, not from riding the disturbances. The reference holds pH 6.45, the
lowest set point at which it leaves the permit on none of its seeds. The ceiling
holds the permit's edge, pH 6.00, because it knows the hidden buffer flow and acid
strength. Placing a set point safely without that knowledge is a real control
skill, and it is most of what this task scores.

| obs | meaning |
|---|---|
| 0 | discharge pH, stage 2's probe |
| 1 | stage-1 reagent valve, percent of its range |
| 2 | the permit's centre, pH 7.5 |
| 3 | minutes outside the permit in this excursion |
| 4 | stage-1 pH, its probe |
| 5 | stage-2 trim valve, percent of its maximum |
| 6 | influent flow (mL/s) |
| 7 | diversion basin level, percent of its volume |

---

## 5. Episode (rule 17)

Both tanks start on the steady state that holds the operator's set point, pH
6.45 (section 10), under the buffer flow they meet, the trim valve shut and the
basin empty, as a loop in automatic leaves them. What then moves is set by the scenario (section 6): influent acid
strength [P3, p. 4], influent flow, and the buffer's Ornstein-Uhlenbeck drift
[P1; P2]. Each upset comes twice, at times drawn over the episode, to a level
drawn within its size, ramped over 10 min.

---

## 6. Scenarios (rule 20)

`scenarios.py` in this folder, on `EnvSpec.scenarios`:

| Scenario | What moves | Source |
|---|---|---|
| `normal` | buffer drift only | [P5, p. 1]; [P2] |
| `bad_day` | acid strength and influent flow together, each +-20 %, the flow metered | [P3, p. 8]; acid [P3, p. 4]; flow [P3, Figure 2] |
| `buffer_loss` | buffering falls away: no buffer flow and no wander of one, from the reset on (until ph_neutralization-dev7 the wander, clipped at 0, kept a mean of 0.28 mL/s against the nominal 0.55) | [P1]; [P2] |

**The evaluation cut**: a scenario stays only if removing it
would hide a named behaviour or change which controller looks better. Each kept
one shows one: the edge held against the unmetered buffer (`normal`), the permit
held through an unannounced upset (`bad_day`), the steep curve (`buffer_loss`). The
acid-only and flow-only windows repeated the bad day: the reference's cost over the
ceiling's was 1.138 and 1.139 against the bad day's 1.139 on seeds 200 to 249, and
every exit that set the reference's back-off was on the bad day or the acid window
on the same seeds. They are folded into the bad day. On the cut suite, under the
6 to 8 permit then shipped, the reference was placed at 6.5 on every rung, the feedforward is kept, the best null wins 2 seeds
of 10, and the room on seeds 200 to 209 is 1.167 (1.154 to 1.179), as on the full
suite (1.167, 1.154 to 1.180). Windows stay 2 h: the permit's 60 min clock is the
only trip. The scoring seeds are the ten anchor seeds 200 to 209: the stop rule that added blocks
of 10 after each look is dropped.

Probe coating [P5, pp. 2-3; P6] is documented as a bad day but has no sourced
rate, so it is not a scenario yet (D1).

---

## 7. Score (rule 15)

The job: keep the discharge inside the permit by adding reagent [P5, p. 1],
without overdosing [P5, p. 2]. Per step, in litres of reagent:

```
reward    = -(reagent + excursion + diversion + failure)
reagent   = (q3 + q3_trim) dt / 1000
excursion = 1.667 dt                       while the discharge is outside 6 to 9
diversion = 2 (q1 + q2 + q3 + q3_trim) dt / 1000   while it is below 5.0
failure   = 720 x 9.0                      on a violation (60 min, or basin overrun)
```

Inside the permit only reagent counts. Adding no reagent now costs far more
than holding the band (section 8), where the review measured it within 1.1 to
1.4 times a perfect hold.

**The tanks' capacity at the window's edges**. The two tanks hold reagent: the base above the pH an episode starts at, in
litres of the base stream (`env.stored_capacity`, `env.stored_value`). Spent at the
episode's end it was free: both valves shut for the last 5 min saved 4.1 % on the
normal day, where the same cut mid-episode cost 344 %. The evaluation scores every
step but the first, which marks the start, and charges once the capacity the window
lost, at the reagent's price, crediting at that price what it gained
(`scenarios.ph_neutralization_evaluation`). The credit is safe here, unlike on hvac:
near the start's pH the tanks' content leaves with no base above that pH, so
restoring a litre of capacity takes a litre of reagent and filling one cost a litre,
and nothing lies between the two to trade. The planner takes the same charge
(section 11). The reward carries none.

Measured with the frozen reference on the scoring seeds (2026-11-28): every cut of
5 to 40 min at the end loses on the score (`test_ph_capacity.py`). Cuts of 0.5, 1
and 2 min change it by -0.0001 %, +0.00005 % and +0.0025 %. On the normal day alone
the 5 min cut still gains 0.045 %: while the discharge falls below the start's pH in
the last minutes, the outflow carries less base, as holding a lower pH earns
anywhere, and the excursion the fall would bring comes after the window. Refilling
the tanks at the end never paid. A charge with no credit, as hvac's, left 0.1 to
0.7 %: each run's own end state varies by seed, so a run that would end fuller could
drain the surplus for nothing. Measured against the permit's low edge rather than
the start's pH, the capacity moves by up to 2.5 L with the buffer flow's drift.

---

## 8. Behaviour tests

`tests/pc_gym/ph_neutralization/test_ph_reality.py`:

| Test | Source | Result |
|---|---|---|
| Each stage holds at least 10 min | [P4, p. 2]; [P3; P7] | pass |
| Mixing and measurement delay 5 to 20 s on the stage-1 probe | [P7, p. 2] | pass |
| Buffer shifts the curve by at least 0.1 pH | [P1; P2] | pass |
| Every step below pH 5.0 is diverted | [P9; P3] | pass |
| An excursion under 60 min is no violation | [P8] | pass |
| An excursion past 60 min trips within one step | [P8] | pass |
| Diverting does not stop the hour | Amendment 3 | pass |
| An overrun basin is a violation | Amendment 3 | pass |
| Inside the band, less reagent scores at least as well | [P5; P3] | pass |
| No reagent costs at least five times a hold, and trips | Amendment 3 (five times is ours) | pass |
| Influent flow swings are metered and move the plant | [P3, Figure 2] | pass |

`test_ph_experts.py` checks that the oracle plans on the buffer flow it reads.

---

## 9. Known deviations (rule 13)

**D1. Electrode drift and fouling.** The probes lag and report late, with
noise, and stay that fast. Coating and junction blockage make real probes
sluggish and drive overdosing [P5, p. 2; P6]. Effect: easier. The transfer
track's hidden plants carry it, a further first-order lag on both probes
(`transfer/hidden/ph_neutralization.py`, `coating_lag`).

**D2. One buffer species.** Carbonate only. Effect: a smoother curve than a
real effluent's.

**D3. Ideal valves.** No resolution, stick-slip or split-range limit cycles
[P3, p. 4]; no on/off or timer dosing [P4]. Effect: easier near equivalence.

**D4. Bench chemistry at industrial retention.** The streams are the bench
rig's [P2] in tanks sized to the family's retention; the flows are millilitres
per second. The dynamics scale with residence time, so this picks a family
member, not a plant.

**D5. A violation restarts the plant.** A real violation is reported and the
plant runs on. Effect: after a violation the episode resumes from a good state,
at the charged cost.

**D6. Rig constants unverified.** The streams are the benchmark's copy of [P2]
(REALITY.md, owner list).

**D7. The limits never act at the shipped upsets** (owner, 2026-11-24: kept as a
known deviation). The upset sizes (acid strength and influent flow within 20 % of
nominal) are ours, and no source found gives one. At those sizes no working
controller diverts, fills the basin or trips: the placed reference leaves the
permit on 1 episode of 250 on fresh seeds, for 45 steps, and nothing reaches the
sewer floor. The basin, the diversion's price and the 60 min rule price failing
policies only. Effect on the score: none for a controller that holds the permit;
the task measures the reagent saved on the permit's edge, not the defence of a
limit. A source for larger upsets would make the limits part of the job.
The exit count above was measured under the 6 to 8 permit.

Search for a sourced upset (2026-11-25, two fetches each): the nearest is a
design basis, not plant data. Faanes and Skogestad's neutralisation design
example assumes the influent acid concentration varies by up to +-50 % and its
flow by up to +-50 % (Comput. Chem. Eng. 28, 2004). A vendor's neutralisation
system lists the influent pH it accepts (1 to 13), a capacity, not an upset. No
measured upset size from a plant was found. The owner kept D7 (2026-11-25): an
assumed design basis does not size the task's upsets. At +-50 % acid, stage 1
would need more than its 22 mL/s valve.

**Sensitivity** (`scripts/ph_sensitivity.py`). None of the 29
`ours` numbers has a documented family range, so the charter's sweep (B7) runs the
shipped member alone. In its place, a sensitivity with stated spans, not sourced
ones: each group scaled by 0.5 and 1.5, the ladder climbed afresh on each, the nulls
on the ladder's seeds, the room against the ceiling on scoring seeds 200 to 209.
Measured under the 6 to 8 permit then shipped, with the grid in tenths; not re-run
on 6 to 9.

| Member | Kept set point | Room (95 %) | Best null's wins of 10 |
|---|---|---|---|
| shipped | 6.5 | 1.167 (1.154 to 1.180) | 1 |
| buffer x0.5 | 6.5 | 1.073 (1.068 to 1.078) | 1 |
| buffer x1.5 | 6.5 | 1.302 (1.273 to 1.331) | 1 |
| residence x0.5 | 6.6 | 1.183 (1.171 to 1.195) | 0 |
| residence x1.5 | 6.4 | 1.143 (1.130 to 1.157) | 1 |
| upsets x0.5 | 6.4 | 1.134 (1.123 to 1.144) | 0 |
| upsets x1.5 | 6.6 | 1.199 (1.183 to 1.214) | 1 |

Every member keeps the feedforward rung and a room whose interval is above 1, and no
null beats the reference on more than one seed. The reference trips on no seed of
any member. On `buffer x1.5` (every scenario with a buffer) and on `upsets x1.5`
(the bad day) the hold asks stage 1's valve for more than its 22 mL/s on some step;
the ceiling stays a lower bound there, reached only with the trim's help, so those
two rooms are upper estimates. The room comes from the buffer: it
is the bicarbonate a hold on the edge uses that a reference held higher pays for.

---

## 10. What the reference ladder row needs

- Zone: the discharge pH in 6 to 9 [P11]; the cheap side is low (pH 6), since
  less base holds a lower pH (19 % less at pH 6 than at 7 at nominal buffer).
  The score charges every step outside the permit at the price of a violation
  (section 7), so the reference is not placed 2 sigma inside the edge: each rung
  holds the lowest step of the permit's grid (6.0 to the centre 7.5 in ten steps
  of 0.15) at which it leaves the permit on none of the ladder's seeds, in any
  scenario, and the ladder keeps the cheapest rung (`ladder.zone_grid`,
  `ladder.first_without_exit`; charter J1). Each candidate is
  run from episodes started on
  it, and every rung takes over from the valves as the reset left them: stage 1's
  valve there depends on the buffer flow the tanks meet, which is hidden, so no
  balance gives it. Measured on 2026-11-25 on the 6 to 9 permit, of 30 episodes
  (10 seeds, three scenarios): the pi rung leaves on 30, 14, 2 and 0 at 6.0, 6.15,
  6.3 and 6.45, the feedforward and the override on 30, 13, 2 and 0. All three
  keep 6.45, which is `setpoint_pH`. (Under the 6 to 8 permit,
  in tenths, all three kept 6.5.) A seed no candidate could hold would not
  constrain a rung's placement and would be listed; here every seed is held at
  6.45, so none is.
  Stage 1 has no zone and follows the same
  setpoint.
- Scenarios: the three of section 6.
- Two valves: stage 1 coarse, stage 2 trim. Bump tests on the steady state at
  the permit's centre, pH 7.5, with `acid_upset_size`, `flow_swing` and
  `q2_noise_std` at 0: between the cheap edge and the centre the titration curve
  is steepest at the centre, so the most sensitive point is there whatever set
  point is placed, and the gains do not depend on the set point they place.
- Feedforward is now available from the metered influent flow (obs 6), through
  the steady balance (`steady_base_flow`), as the field case names [P3, p. 3].
- The expert (`experts.py`) runs the linearised PI on stage 1 and a trim PI on
  the discharge with the same gains, to the operator's set point `setpoint_pH`,
  which it holds in its own parameters. Its demand is fed
  forward from the metered influent (obs 6): the bias and both readings are
  linearised at the flow the meter reads, as a loop on a metered stream is. The gains are tuned on the two-stage plant at its steepest
  point, the buffer off (`scripts/tune_process_experts.py`).

## 11. The oracle

The oracle (`oracle.py`, on the shared solver, `oracles.controller.Oracle`) reads
the true state, the buffer flow and the influent's acid strength included, and
knows no future: it plans the buffer on its mean path and holds the influent as the
state carries it (tested). Its objective is the reagent both valves use on the
scored steps, and the evaluation's charge for the tanks' capacity (section 7): its
change over each scored step, at the reagent's price; the permit
is a limit on the planned discharge, backed off by the planner's error over the base
valve's dead time (`data/oracle_widths/ph_neutralization.json`), and the excursion,
diversion and trip terms are charged by the replay if a plan leaves the permit. Its
plan runs to the end of the episode, in moves of 11 steps
(`data/oracle_horizons/ph_neutralization.json`).

**The ceiling is the perfect hold**, not a solve:
`oracle.perfect_hold(env, params, reset_key, step_keys)` holds the discharge
exactly on the permit's low edge, pH 6.00, through the episode those keys name
(a seed's, as `benchmark.episode_keys` draws them; the oracle module draws none). At every step its base
flow is the steady balance's (`env.steady_base_flow`) for what enters stage 1
during that step: the influent's flow and acid strength, and the buffer flow the
step draws. Mixing is linear in the invariants and so is the charge balance at a
fixed pH, so tanks that start on the edge stay on it; `test_ph_ceiling.py` doses a
plant with these flows and reads the discharge within 0.005 pH of 6.00. It reads
the buffer flow and the acid strength, which the observation hides, and the
buffer's next draw.

**The start's inventory is counted in the ceiling**. An episode
starts on the reference's set point, 6.45, where the two tanks hold base the edge
does not need: about 1.6 L of the base stream on seeds 100 to 109 (0.5 to 2.9),
1.9 % of the hold's reagent over 2 h, measured from 6.5 (2026-11-24). The reagent a policy adds, plus what the
tanks hold at the start, less what they hold at the end, is what the outflow
carries; an outflow inside the permit carries at least its water's need on the
edge, and tanks inside the permit hold none below it. So no policy that never
leaves the permit costs less than the hold less that inventory, and that is the
ceiling (`perfect_hold(...)["cost"]`; `["hold"]` and `["inventory"]` give the
parts, `start_inventory` the closed form, tested against counting base in
`test_ph_ceiling.py`). The oracle reaches it nearly: it doses nothing for the first
10 min and lets the discharge slide to the edge. Since 2026-11-28 the evaluation
charges the capacity a window spends (section 7), so a policy no longer keeps the
start's inventory, and the hold less the inventory is a looser bound than it was;
it stays as context.

**The planner reports the probe's pH.** The planner's limit uses the plant's
bisection polished by Newton, for the slope the solver needs; the output it reports
for K8's replay is the plant's own bisection, which the planner's polished root
differs from by at most the bisection's half-width, 7e-6 pH, far under the limit's
1e-3 pH back-off.

---


### Scenario weights (charter J4)

`normal` 0.80, `bad_day` 0.15, `buffer_loss` 0.05: shares of operating time for
the headline. No source says how often each window occurs (`REALITY.md`), so each
is ours, the normal day in the family range 0.5 to 0.9. The bad day carries the
shares of the acid-only and flow-only windows it absorbed (owner, 2026-11-24: each
disturbance keeps its former share of time, 0.10 + 0.05), and the normal day the
rest.

### The stream (docs/proposals/long-strata.md, S1)

As a continuing plant (`target_gym.stream`) the normal day lasts 24 h on average
and each upset regime a shift, 8 h. `bad_day` brings one upset per visit on
average (`events_per_h` 1/8); `buffer_loss` is the
regime itself and brings none. An upset ramps over `acid_upset_ramp` to a level
drawn within its scenario's size, holds `event_hold`, then ramps back to nominal,
so it runs to its return through a switch of regime; an upset of one kind never
ends one of the other. Each schedule counts its steps from its own onset, so a
ramp keeps its shape however long the plant runs. The normal day is sourced: abnormal situations arise almost daily in large
process plants (`REALITY.md` [ST1]). That an upset regime lasts a shift is
ours; shifts run 8 to 12 h ([ST2], [ST3]). The events per visit and the holds
are ours, searched again on 2026-11-11 without a source (`REALITY.md`). In a window nothing changes: the window's upsets run as drawn,
the schedules count from step 0, and a scored window is bit-identical.

The permit monitor's excursion clock is a record, not part of the outside world:
a trip's restart keeps it as a record (`RECORDS`), as before, and `OUTSIDE_WORLD`
names only what a policy cannot move (long-strata S2).

<!-- BEGIN GENERATED FACTS -->

<!-- Written by scripts/generate_physics_facts.py. Do not edit by hand:
     `make ci-docs` fails if this block does not match the code. Prose
     about *why* these numbers are what they are belongs outside it. -->

### Facts, generated from the code

| environment | steps | step (s) | episode | action | obs | float state |
| --- | --- | --- | --- | --- | --- | --- |
| `ph_neutralization` | 1440 | 5 | 2.0 h | 2 in [-1, 1] | 8 | 29 |

`float state` counts the scalar and array float fields the state carries,
`time` excluded; the gap between it and `obs` is what the controller cannot
see. Episode lengths are the scored configuration's (`env.default_params`),
which is what the recorded baselines use.

<!-- END GENERATED FACTS -->

## Readings

The observation reports pH through its electrode, and the operator's own base
flow and the setpoint exactly (`docs/proposals/measurement-noise.md`).
`sensor_noise_scale = 0` gives the noise-free task, rounding included.

| reading | sigma | step | lag | dead time | instrument | status | source |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `pH`, `pH_s1` | 0.01 pH | 0.01 pH | 10 s | 10 s | Glass electrode with industrial pH transmitter, one per stage | Provisional | [McMillan](https://www.controlglobal.com/articles/2013/mcmillan-ph-response-accuracy-reliability) |

**This figure is weak, and it is the tracked quantity.** No noise source was
found. McMillan gives 0.02 pH only as an accuracy target that needs best
practice, with no coverage factor, so 0.01 as 2 sigma is ours. A transmitter's
±0.01 pH on simulated input, with no electrode, would be a lower bound. The
0.01 step is this project's `precision_floor`, which cites nothing.

**The lag is 10 s, for the owner to accept.** [McMillan's Tip 86](https://www.automation.com/article/tip-86-test-the-ph-response-time-to-determine-the-health-of-a-glass-electrode)
gives time constants for a clean electrode in a buffered solution: 0.75 and 1.5 s at
4 ft/s, 3 and 12 s at 0.5 ft/s, for a rising and a falling pH. 10 s sits inside the
0.5 ft/s pair, which is the speed here: this tank's 33 mL/s runs at 0.5 ft/s through
a 17 mm line (derived). The line is ours, and the tank is a fast place for it: a
probe in the mixed volume would see a different speed. It is not fouling, which is
D1. The same tip warns that electrodes approach their final value more slowly than a
first-order lag above 90 %, which this lag leaves out.

**The dead time is 10 s, for the owner to accept.** The tip calls the electrode's own
dead time usually negligible, so this is not the electrode's. It stands for mixing
and transport to the probe, which the tank here does not model. Faanes and Skogestad
([Comput. Chem. Eng. 28, 2004](https://skoge.folk.ntnu.no/publications/2004/faanes_cce_ph/ph.pdf))
take 10 s as "typical" and write that the mixing and measurement delay is "about 10
s or larger", with an example of 5 s of transport and 5 s of measurement. Their tanks
are industrial, and their figure lumps in measurement and valve dynamics, so the lag
and this delay together sit above it. At 33 mL/s, 10 s is also 330 mL of line, about
1 m of 20 mm pipe (derived). The step is 5 s, so this is exactly 2 steps. pH keeps
its Provisional status, which covers the noise.

The expert reads these readings, and so does every tuner. The oracle plans and
acts on the true state, so it stays a full-state bound. `reward`, trips and the
score read the true state. `info["measured_reward"]` is the same cost on the
readings, with any trip taken from the true state, and a learner can train on
it.

The score reads the true pH. A probe reading inside the band while the tank is
just outside is the operator's risk, as on the plant.

## Written exception to check 2

The credibility check on a sourced real figure has nothing to read here. The owner
accepted a class exception on 2026-11-06: no published figure could be found or opened
after two searches with a re-fetch check. The plan in docs/proposals/industrial-fixes.md
says what was tried.

## Code comment notes

Longer reasons behind values and steps in the code, moved out of comments.

- **scenarios.py: stream numbers.** The stream's numbers (docs/proposals/long-strata.md, S1; REALITY.md, "How often
  each window occurs"). A normal day lasts a day: a large process plant meets an
  abnormal situation almost daily [ST1]. The rest is ours, set once without tuning
  (no source gives how long an influent upset lasts): an upset regime lasts a
  shift, 8 h (shifts run 8 to 12 h [ST2, ST3]), and brings one upset per visit on
  average (the buffer loss is the regime itself and brings none). An influent
  upset holds 2 h, until the producing unit's batch ends, then ramps back.

- **env.py: score prices.** Keep the effluent inside the permit without overdosing reagent [P5, p. 2].
  In litres of reagent, the quantity the field plant tracks per shift
  [P3, p. 9]. No price was found, so each charge is in reagent litres, ours:
  - excursion_price: a minute outside the permit costs 100 minutes of the
    reagent a hold uses (about 1 L/min), so leaving the zone never pays;
  - diversion_price: a diverted litre is pumped back and treated again,
    priced above reagent (Amendment 3): 2 L per L, the reagent it takes
    again (about 1 L per L with this dilute base) and the pumping;
  - a violation is charged as another hour at 13 L a step, 9360 L, above
    the worst episode the plant survives (8879 L on its normal day under
    random actions, tests/test_failure_cost_bound.py), so tripping on
    purpose never pays.
- **env.py: episode and set point.** Established operation: both tanks on the steady state at the operator's
  set point. The set point is the operator's choice [P3, p. 4] and is not
  scored; reagent is saved by holding it nearer the permit's low limit while
  the discharge stays comfortably above it [P3, pp. 4-5]. Ours: 6.45, where
  the reference's rule places it, the lowest step of the permit's grid (6.0
  to the centre 7.5 in tenths of the way) at which the reference leaves the
  permit on none of its seeds (charter J1;
  reference/rows/ph_neutralization.py, PHYSICS.md section 10). An agent and
  the reference start the same episodes.
  2 h at 5 s: longer than the 60 min excursion the permit counts [P8], with
  room for the upsets. Ours. The scenario suite (scenarios.py) sets which
  upsets run.
- **env.py: sewer floor.** Protected: no discharge below pH 5.0 to a public sewer [P9]; the field
  plant diverts effluent when the tank is too low [P3, pp. 4-5], into a
  finite basin (Amendment 3) that is pumped back to stage 1 for treatment.
  Overrunning the basin is a violation. Ours, family range "hours of
  flow": 2 h of nominal discharge; pump-back at a quarter of the influent.
- **env.py: acid upsets.** Large unknown changes in the influent's strong acid concentration from
  production units [P3, p. 4]: two an episode, within +-acid_upset_size of
  nominal, ramped over 10 min. The bad day sets them to +-20 % (ours, the
  "calm to rocking and reeling during one lunch break" of [P3, p. 8]); the
  default is the normal day, the heaviest scenario, with none.
- **env.py: reagent valves.** One valve per stage [P3, pp. 4-5]. No source gives a floor on reagent
  flow: a dosing pump or valve can stop. The stage-1 top is ours (the rig's
  valve size was not found). The stage-2 trim valve is a tenth of it, as
  the two final elements of [P4, p. 2] (1 and 0.1 GPM).
- **env.py: stages.** Two stirred tanks in series, as strong acid neutralization is staged
  [P3; P5, p. 2; P7, p. 1], each holding more than 10 min of flow at the
  nominal steady state (about 32.8 mL/s), the retention [P4, p. 2] asks of
  a continuous tank. Ours, family member: 20 L each, about 10.2 min.
- **env.py: bisection.** Bisection steps for the pH root-find. The bracket is [0, 14], so 20 halvings
  resolve to ~1.3e-5 pH units, three orders of magnitude finer than a pH
  electrode, which reads to about 0.01. Bisection rather than Newton: the
  residual is near-vertical at the equivalence point, where Newton overshoots
  out of the bracket.
  
  The count is the whole cost of the environment: the scan is sequential, and
  throughput is exactly linear in it (44 halvings give 2.03 M steps/s, 20 give
  4.05, 8 give 8.09). More halvings resolve digits nothing downstream can see.
