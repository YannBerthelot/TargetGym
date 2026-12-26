# Cement rotary kiln — physics model, provenance and validation

Reference plant: a **3000 t/day dry-process rotary kiln** with preheater and
precalciner, 4 m × 60 m, the standard modern configuration.

Contract for `target_gym.cement_kiln`. Method: `docs/PHYSICS_METHODOLOGY.md`.

Status: ✅ validated · ⚠️ defensible but approximate · ❌ known deviation

## Status: scored, in euros, `TargetGym/cement_kiln-v1`

The score is the coal and its CO2 against clinker made over the day's free-lime
limit, in EUR a step (section Score, docs/proposals/v1-cement-kiln.md). It joins the scored
suite (`charter.FLAGSHIP`) because the observation-only MPC, which reads only
what a policy reads, beats the frozen expert with an interval above zero at
both ends of the off-spec price bracket, with no trip: +12.3 % [+6.2, +17.5]
at the whole value (the v1 record) and +3.4 % [+2.8, +3.9] at the low end, on
seeds 200 to 209, re-planning every step.
Two prices are unsourced: off-spec clinker at its whole value and the 24 h
restart. The v1 record (docs/cards/cement_kiln.md) holds the room, PPO at +10.1 %
[+4.8, +16.0] with no trip, and SAC far worse than the expert, with 59 trips.

---

## 1. Model

A 1-D axial model: the kiln is cut into 16 slices, each carrying four dynamic
states — solid temperature, refractory temperature, residual calcination extent
and free lime — with the gas solved **quasi-steady** by a single counter-current
sweep from the burner end.

```
solid  ->  m c dT/dt = Q_gas→solid + Q_wall→solid − Q_reaction + advection
wall   ->  C dT/dt   = Q_gas→wall − Q_wall→solid − shell loss
alpha  ->  dα/dt     = k_calc(T)(1−α)               + advection
lime   ->  dL/dt     = −k_sint(T)·L                 + advection
```

**The transport delay is emergent.** There is no delay parameter anywhere in
the model; it is measured at ~22 minutes to half response, against a 24.9 minute
residence time. Solid states are advected down the kiln by upwind differencing at
a velocity set by kiln speed, so a fuel change reaches the discharge only after
the material does — and changing kiln speed changes the delay itself. That is
what makes speed a genuinely different input from fuel rather than a second
knob on the same response.

**Quasi-steady gas** is justified by the timescales: gas crosses the kiln in
about 8 s against 25 minutes for the solid, a factor of ~180. Solving it
algebraically each step removes the stiffest dynamics at no cost in fidelity.

**Calcination is stepped exactly.** At the burning zone its rate constant is
1.3 /s, 40 times what one explicit 30 s step can follow: RK4's limit is
k h = 2.785, which calcination passes above 1429 K. So `calcination_step` holds
the temperatures over the step and solves the residual's linear decay in closed
form, by exponential Euler (Hochbruck and Ostermann 2010, eq. 1.6), marching
each zone's mean down the kiln, and the other states take RK4 with that mean
rate held. So the reaction's heat is the carbonate that reacted. Every weight
is positive and they sum to at most 1, so alpha needs no clip, and the ODE's
steady states are the step's own.

Against a 0.25 s explicit run of the same equations, discharge free lime stays
within a tenth of `e_floor` through fuel and speed moves. The explicit step it
replaced was 0.47 of `e_floor` off, took the heat of about 13 times the carbonate
in a hot zone, and multiplied a fraction's error up to 231 times a step, held
back only by a clip at 1. Free lime stays on RK4: it is stable up to 1898 K,
above the operating range, and an exact step lost the tracked output's accuracy
(0.58 of `e_floor`). A rate constant raised by a factor f lowers that limit, to
1878 K at f = 1.2 and 1855 K at f = 1.5, where `rk4_2` would be needed.

**The flame is distributed**, decaying exponentially over ~15 m from the
burner. This is not cosmetic: a point source at the burner end dumps the whole
firing rate into one 3.75 m slice, exhausts the gas immediately, and leaves the
rest of the kiln colder than its own feed.

Deliberately **not** modelled:

| Omitted | Rationale |
|---|---|
| Preheater and precalciner | Represented by their outputs: meal arrives at 800 °C and 92 % calcined. |
| Clinker cooler | Represented by secondary air at 1100 °C. |
| Clinker coating on the refractory | See D1 — this is the model's main deviation. |
| Individual clinker phases (C3S, C2S, C3A, C4AF) | One free-lime variable stands for burn-out; free lime is what plants actually control to. |
| Dust recirculation, alkali cycles, ring build-up | Real operational problems, all outside a temperature/quality model. |
| Radial gradients, bed mixing, kiln eccentricity | One lumped bed per slice. |
| Fuel transport lag and burner dynamics | Heat release follows the fuel command directly. |
| Gas-phase pressure/draught dynamics | The induced-draught fan is assumed to hold flow. |

**Regime of validity.** Near-normal operation: 1.2–2.4 kg/s fuel, 2–4.5 rpm,
feed within ±50 % of nominal. Outside that the lumped-bed and
quasi-steady-gas assumptions degrade.

---

## 2. Validation targets

| Quantity | Target | Model | |
|---|---|---|---|
| L/D ratio | 13–17 (preheater kiln) | **15.0** | ✅ |
| Residence time at 3 rpm | 25–40 min (Sullivan) | **24.9 min** | ✅ |
| Kiln burner duty — two independent routes | must agree | **43.9 vs 44.4 MW** | ✅ |
| Energy closure on the converged profile | in = out | **0.00 %** | ✅ |
| Shell loss | 8–12 % of fuel | 9 % | ✅ |
| Specific heat consumption | 3.0–3.5 MJ/kg clinker | **3.30** | ✅ |
| Burning-zone material temperature | ~1450 °C | **1481 °C** | ✅ |
| Back-end gas temperature | 1000–1200 °C | **1030 °C** | ✅ |
| Free lime at discharge | 0.5–2 % | **1.71 %** | ✅ |
| Calcination complete before discharge | required | α = 1.000 | ✅ |
| Gas / solid timescale ratio | gas quasi-steady | **183×** | ✅ |
| Circulation of heat: solid heats monotonically | required | yes | ✅ |
| Refractory hot face | 1300–1500 °C (coated) | 1816 °C | ⚠️ D1 |

The **energy closure** is the load-bearing check: fuel plus secondary air in
(72.80 MW) equals exhaust plus shell loss plus heat into the charge
(72.80 MW), tying the gas sweep, the reactions and the losses to one another.

The **duty cross-check** is the second: 40 % of a published 3.2 MJ/kg specific
consumption gives 44.4 MW, and building it bottom-up over the *calcined* feed —
sensible heat 24.7 + residual calcination 4.1 + clinker formation 15.1 — gives
43.9 MW. Nothing is fitted to make those agree. Getting the bottom-up wrong is
how two errors surfaced: feeding the kiln raw meal rather than hot meal, and
omitting the clinker-formation term entirely.

---

## 3. Parameter table

| Symbol | Value | Unit | Source | |
|---|---|---|---|---|
| `diameter`, `length`, `slope` | 4.0 m, 60 m, 3.5 % | – | Standard 3000 t/d geometry | ✅ |
| `w_bed_gas`, `w_wall_gas`, `w_wall_bed` | 2.91, 9.31, 3.25 | m | Circle geometry at 10 % fill; sums to the 12.57 m circumference | ✅ |
| `raw_meal_nominal` | 53.82 | kg/s | 3000 t/d at 1.55 kg meal per kg clinker | ✅ |
| `calcination_upstream` | 0.92 | – | Modern precalciners reach 90–95 % | ✅ |
| `h_calcination` | 1780 | kJ/kg CaCO₃ | Standard | ✅ |
| `A_calcination`, `E_calcination` | 1.52e5 /s, 170 kJ/mol | – | Anchored to ~2 min calcination at 950 °C | ⚠️ |
| `A_clinker`, `E_clinker` | 4.73e6 /s, 280 kJ/mol | – | Anchored to a 100× lime reduction over a 5 min burning zone | ⚠️ |
| `flame_length` | 15 | m | Real flames run 15–25 m | ⚠️ |
| `emissivity_gas` | 0.25 | – | CO₂/H₂O band emissivity | ✅ |
| `h_wall_bed` | 500 | W/(m² K) | TUNED — covered-arc contact | ⚠️ |
| `U_shell` | 4 | W/(m² K) | Gives ~9 % shell loss; real kilns lose 8–12 % | ✅ |
| `T_feed`, `T_secondary_air` | 800 °C, 1100 °C | – | Preheater exit; clinker-cooler air | ✅ |
| `fuel_nominal`, `rpm_nominal` | 1.78 kg/s, 3.0 | – | The operating point that hits every target above | ✅ |
| `delta_t` | 30 | s | the scored 700 steps = 5.83 h ≈ 14 transport delays | ✅ |

---

## 4. Task design

### Task: `cement_kiln`

Hold the free lime in the clinker leaving a 3000 t/day rotary kiln under the
day's limit with the least coal, using fuel and kiln speed. Free lime answers a fuel change only as material travels the
kiln, half of it after about one residence time; kiln speed moves that delay
itself; and eight readings stand in for 64 dynamic states. Overheating the kiln
or letting it go cold trips it.

| obs | meaning |
|---|---|
| 0 | free lime at discharge (%) |
| 1 | burning-zone temperature, the hottest charge the pyrometer sees (K) |
| 2 | gas temperature at the kiln inlet (K) |
| 3 | material temperature at the back end (K) |
| 4 | `raw_meal` feed rate (kg/s), the disturbance |
| 5 | fuel, percent of its range |
| 6 | kiln speed, percent of its range |
| 7 | the day's free-lime limit (%), drawn in 1.0 to 2.0 % a window |

**Why it is hard.** This is the suite's transport-delay problem.

1. **The product lags the input by a residence time.** Fuel heats the burning
   zone locally, so free lime starts moving within minutes — but half the
   eventual change takes ~22 minutes, about one full residence time, and 90 %
   takes ~80 minutes. A controller acting on the discharge assay is acting on
   substantially stale information.
2. **Kiln speed moves the delay itself.** Speed sets residence time and holdup
   together — 2.4 rpm gives 31 min and 0.8 % lime, 4.2 rpm gives 18 min and
   2.4 % lime, at nearly unchanged burning-zone temperature. The two inputs are
   qualitatively different.
3. **Free lime is ferociously temperature-sensitive.** With an activation
   energy of 280 kJ/mol, the reaction time constant runs from 20 min at
   1230 °C to under a minute at 1480 °C.
4. **The kiln is operated nearly blind.** 64 states are dynamic; the
   observation exposes eight numbers. Real kiln operators do run the process on
   a handful of readings.
5. **Both failure modes are irrecoverable.** Overheat and the charge sinters
   into rings that block the kiln; go cold and recovery takes hours, longer
   than an episode. Cold is a burning zone below `T_bz_min` (1620 K) or raw
   clinker, discharge free lime at or above `lime_max` (5 %, provisional).
   The second matters: at minimum fuel the burning zone holds just above
   1620 K while free lime passes 5 % within 19 steps and climbs past 30 %,
   and before version 3 that cold kiln never tripped.

**Observation.** The table above is what a burning-zone pyrometer, a back-end
gas thermocouple, a back-end material pyrometer, a weighfeeder and the
discharge assay report. The axial profile is hidden.

**Score** = coal + its CO2 + off-spec clinker, in EUR (section "Score").

### The stream (docs/proposals/long-strata.md, S1)

A window draws the free-lime target once. As a continuing plant
(`target_gym.stream`) the target changes as events (`start_event`), each a fresh
draw over `target_lime_range`, so the target keeps the range as its long-run law
rather than one value held. `scenarios.py` declares the one scenario, the normal
kiln as scored (weight 1), only to carry the rate: once a shift (8 h) on average.
No source gives how often a kiln's free-lime target is revised, so the rate is
ours, set once without tuning and open for the owner. The raw meal is already
mean-reverting. In a window nothing changes and a scored window is bit-identical.

---

## 5. Baselines

Historical: this table was taken under the retired tracking reward (version
1) on 240-step episodes, before the euro score. The current lines are on the
card (`docs/cards/cement_kiln.md`) and in `data/v1_records/cement_kiln.json`.

| controller | return (240 steps) | mean lime error | s/episode |
|---|---|---|---|
| CEM MPC (horizon 40 ≈ 20 min) | **193 – 203** | **0.044 – 0.054 pp** | 6 |
| Cascade PID | 163 – 180 | 0.076 – 0.108 pp | 0.2 |
| best constant action | 37 | — | — |

Expensive to step, honestly so: 64 coupled states with a sequential gas sweep.

**The oracle is the shared solver (`oracle.py`).** The planner runs the env's
own step, `advance`, in float64, with the raw moves' clips removed. The
fractions need no clip there: alpha's step keeps it a fraction, and lime stays
inside [0, 1] below the trip. (Through the explicit step that this replaced,
float32 reverse-mode derivatives overflowed after about eight steps, which is
why `GradientMPC` once sat at its initial action and a cross-entropy sampler
held this slot; it was planning 96 x 32 samples per step.)

The rest is the rule: the episode reward on the mean feed, a hard limit per
cell at `T_bz_max`, the burning zone's soft max above `T_bz_min`, and free lime
below `lime_max`. Cooper's recipe gives P = 20 steps (10 minutes) from the
speed-to-lime pair, well short of the 25-minute transport delay, because the
kiln's speed moves discharge lime at once.

Over the ten test seeds none of the 7000 solves fails or reaches the cap, at
about 10 iterations each, one warm solve is replaced by a cold retry, and
nothing trips. On the explicit step 234 of those solves failed. The first
steps' cost is the plant's reach, not the planner's: on a far target the plan
goes straight to full fuel and least speed, which moves discharge lime about
3.1e-3 in a step, so seed 0's target, 8.3e-3 away, costs about 150 before it is
met.

---

## 6. Known deviations

**⚠️ D1 — no clinker coating on the refractory.** In a real kiln the burning
zone is protected by a layer of solidified clinker, which holds the hot face
near 1300–1500 °C. Without it the modelled refractory reaches 1816 °C, well
above what real linings survive. The validated solid-side quantities —
burning-zone temperature, free lime, exhaust temperature and heat consumption —
are unaffected, but the refractory temperature itself should not be read as a
prediction, and the coating's insulating dynamics (which real kilns lose and
regain, changing the heat balance) are absent entirely.

**⚠️ D2 — reaction kinetics are anchored, not measured.** Both Arrhenius pairs
were set so the reactions take the time they are documented to take — ~2 min
for calcination at 950 °C, a 100× lime reduction over a 5 min burning zone.
The activation energies are literature-typical but the pre-exponentials are
fitted to those durations, so absolute rates outside the operating range are
not trustworthy.

**⚠️ D3 — one quality variable.** Free lime stands in for the whole clinker
mineralogy. Real burnability also depends on raw-mix chemistry (lime saturation
factor, silica and alumina ratios), which is fixed here.

**⚠️ D4 — no combustion or fuel-handling dynamics.** Heat release follows the
fuel command instantly. Real coal mills and feeders add lags of minutes, on top
of the transport delay this environment is about.

**⚠️ D5 — kiln speed acts on the holdup instantly.** Zone mass is computed
from the current speed, so a speed change redistributes the bed immediately. A
real bed takes time to find its new depth, which would add a lag of order a
residence time to the speed input.

**⚠️ D6 — 16 axial zones.** The burning zone spans only a few slices, so its
peak temperature is resolution-limited; a finer grid shifts it modestly.

---

<!-- BEGIN GENERATED FACTS -->

<!-- Written by scripts/generate_physics_facts.py. Do not edit by hand:
     `make ci-docs` fails if this block does not match the code. Prose
     about *why* these numbers are what they are belongs outside it. -->

### Facts, generated from the code

| environment | steps | step (s) | episode | action | obs | float state |
| --- | --- | --- | --- | --- | --- | --- |
| `cement_kiln` | 700 | 30 | 5.8 h | 2 in [-1, 1] | 8 | 88 |

`float state` counts the scalar and array float fields the state carries,
`time` excluded; the gap between it and `obs` is what the controller cannot
see. Episode lengths are the scored configuration's (`env.default_params`),
which is what the recorded baselines use.

<!-- END GENERATED FACTS -->

**⚠️ Hot meal temperature (v6 note).** The hot meal enters at
800 °C (`T_feed`); the lowest cyclone of a preheater runs at 850 to 900 °C, held
to ±10 °C (Hegde, Indian Cement Review, 13 Dec 2022). The design model keeps 800
°C; the hidden plants of the transfer track carry the sourced range
(`transfer.hidden.cement_kiln`, `hot_meal_rise`).

## Score (v6, the v1 build)

`compute_reward = -(fuel + carbon + off_spec + failure)`, in EUR a 30 s step;
`reward_version = 2` reads these terms (`compute_reward_terms`). Prices are
2024's, each read by one agent and re-read by a second
(docs/proposals/v1-cement-kiln.md, P1 to P8).

| term | charges | price | source |
| --- | --- | --- | --- |
| `fuel` | the kiln burner's coal | USD 113/t at 6,000 kcal/kg (25.1208 GJ/t), 1.0824 USD per EUR, on the model's 26 MJ/kg coal: about EUR 0.108/kg | IEA, Coal 2025 (ARA CIF); ECB reference rate |
| `carbon` | the coal's CO2 | 94.6 t CO2/TJ at EUR 64.8/t: about EUR 0.159/kg of coal | EU 2018/2066 Annex VI (IPCC 2006); EEA |
| `off_spec` | the clinker made while discharge free lime is over the day's limit (`target_lime`) | its whole value, EUR 58.8/t (`off_spec_value`); the bracket's low end, EUR 1.2/t per % over (`off_spec_per_percent`), is what the room must also hold at | Eurostat (clinker); owner's pick, unsourced cost of off-spec clinker |
| `failure` | a trip, once | 24 h of the nominal clinker at EUR 58.8/t, EUR 178,381 (`restart_steps` x `failure_cost`) | owner's pick, 24 h unsourced |

The parameters `e_tol`, `tracking_exponent`, `c_hold`, `running_weight`,
`rho_floor` and `rho_floor_tracking` belong to the retired tracking reward
(version 1): no score of version 2 reads those six, though the env page's
Arguments table lists the six. `e_floor` (5e-4) is still the band that
`benchmark.py`'s time-in-band reads.

- **The limit.** Each window draws `target_lime` in 1.0 to 2.0 %: Pretoria
  Portland Cement rejects clinker above about 2 % and calls 1.0 to 1.5 % ideal
  (US 6,790,034); Lafarge gives 0.6 to 2.0 %, preferably 1.0 to 1.5 % (US
  5,650,005). Free lime under the limit costs only the coal that made it, so
  the agent picks its own margin under it.
- **The window.** The score reads every step after an hour's burn-in (120
  steps): the reset lines the kiln out at its nominal fuel, 1.72 % free lime,
  whatever the day's limit. The heat the solids and the lining hold above
  ambient (`stored_value`, at the coal's fuel and carbon cost per joule) is
  charged once for what the window ends without against its start, and a
  fuller kiln credited at the same value. A fuel cut in the last minutes keeps only the coal whose heat the
  kiln would not have stored: EUR 0.3 to 6.4 a window, under 0.1 %. The solids
  are valued at the kiln's design holdup (3 rpm, the nominal raw meal), so the
  value reads the kiln's temperatures, and a speed or feed move on the last step
  earns nothing. Before cement_kiln env version 7 the holdup followed the speed
  command at once: a 3 to 2 rpm drop on the last step earned about EUR 314, 3.4 %
  of the expert's window, and 4.5 rpm at the window's start with 2 rpm at the window's end
  about EUR 523, 5.6 % (audit tasks-energy-1, 2026-12-25). The shipped MPC left
  the stored value out of the MPC's objective, so the recorded room is probably
  not inflated by the holdup.
- **Not charged.** Process CO2 (the feed fixes it), kiln speed, and actuator
  wear: no published rate limit for the coal feeder or the kiln drive in
  operation was found.
- **Tripping never pays** at the 24 h restart, nor at 30 h (the lump, EUR
  178,381 and 222,977, against the worst episode the kiln survives under random
  and extreme actions, EUR 50,340). At a 3 h restart (EUR 22,298) it could.
- `reward_version = 1` reconstructs the capped log-scaled reward of the first
  version; the old tracking fields (`e_floor`, `e_tol`, `tracking_exponent`,
  `c_hold`, `running_weight`, `rho_floor` and `rho_floor_tracking`) are read by
  no score.

## Readings

The observation reports free lime, both pyrometers, the exhaust and the raw meal
feed through their instruments (`docs/proposals/measurement-noise.md`). `fuel_pct`
and `speed_pct` are the controller's own commands, with no lag, and they stay
exact with the target. `sensor_noise_scale = 0` gives the noise-free task,
rounding included.

| reading | sigma | step | instrument | status | source |
| --- | --- | --- | --- | --- | --- |
| `lime[-1]`, via `discharge_lime(state)` | 1.8e-4 mass fraction | 1e-4 | XRD channel of a Thermo ARL X900 lab spectrometer | Confirmed; interval assumed | [AN41422](https://documents.thermofisher.com/TFS-Assets/CAD/Application-Notes/free-lime-determination-in-clinker-an41422-en.pdf) |
| `max(T_solid)`, via `burning_zone_temperature(state)` | 1.6 K | 0.1 K | IMPAC ISR 6 two-colour ratio pyrometer | Confirmed | [ISR 6](https://www.advancedenergy.com/globalassets/resources-root/data-sheets/en-op-isr6-data-sheet.pdf) |
| `T_solid[0]` | 1.2 K | 0.1 K | IMPAC ISR 6 ratio pyrometer | Confirmed | [ISR 6](https://www.advancedenergy.com/globalassets/resources-root/data-sheets/en-op-isr6-data-sheet.pdf) |
| `T_exhaust` | 0.33 K | | Type S thermocouple with TMT82 transmitter | Confirmed | [TMT82](https://bdih-download.endress.com/file/2c4c2c5496b6c81881df53d319b2e2f5/TI01010TDE_2725-00.pdf) |
| `raw_meal` | 0.13 kg/s | | Pfister FRW rotor weighfeeder | Not checked | [FRW](https://www.fuller-technologies.com/files/764b473acc9a2dfc00e9247773be104557c5d5b8.pdf/Fuller-PFISTER-FRW-5-Series-Rotor-Weighfeeder.pdf) |

The pyrometer figures read the sheet's repeatability, with no stated coverage, as
2 sigma. They exclude kiln dust and flame, so they are lower bounds in a real
kiln. `T_exhaust` is an upper bound for the electronics and excludes gas
turbulence. The free-lime figure is ten runs on one pellet, so it excludes
sampling and preparation, and wet titration is about ten times worse.

**Weak figures.**

- The hourly free-lime sample is an assumption. No standard or handbook was found.
  Vendor pages give
  ["hourly to two-hourly"](https://ifactoryapp.com/industries/cement-plant/automated-test-scheduling-lims-sampling-frequency)
  and ["typically every 2 hours"](https://oxmaint.com/industries/cement-plant/cement-plant-free-lime-quality-control-cmms-process-link),
  and [GCI Tech Notes 1(7), 1995](https://www.gcisolutions.com/library/gci_tech_notes/gcitn199507.html)
  calls hourly a conservative strategy for cement process streams, without
  mentioning free lime. This task takes the short end of that range.
- The refutation pass did not reach `raw_meal`. It reads a 0.5 % accuracy, with
  coverage and interval unstated, as 2 sigma on 53.82 kg/s.

Free lime holds its noise between samples while the value stays current, so a
filter gets one independent draw an hour and no stale value. True sample-and-hold
would change the control problem, and no accepted expert protocol covers it.

One draw shifts the whole `T_solid` profile, so the burning-zone noise sits after
the max. Separate draws would lift the max by about 1.77 sigma if all 16 zones sat
level. The settled profile peaks 6 K above its neighbour, where the lift is under
0.01 sigma, so the difference shows only when the peak passes between zones.
`T_solid[0]` has its own pyrometer and its own draw.

The expert reads these values, and so does every tuner. The oracle plans and acts
on the true state, so it stays a full-state bound. `reward`, trips and the score
read the true state. `info["measured_reward"]` is the same cost on the readings,
with any trip taken from the true state. Under the retired tracking reward
(version 1) that made resting on target cost a learner
`(1.8e-4 / 5e-4)^2 = 0.13` per step, plus about 0.003 for the 1e-4 rounding;
the euro score of version 2 has no tracking term, so the reading's noise
enters only through the off-spec charge on the read free lime.


## Code comment notes

Longer reasons behind values and steps in the code, moved out of comments.

- **env.py: get_obs is not jitted.** Decorating it with `jax.jit(static_argnames=["params"])` keys the compilation cache on the params object. A fresh `Params(...)`, which every sweep, tuner and MPC builds, then misses the cache and recompiles, at about 1600 times the cost of a cached call. Callers that want it fused already jit `step_env`, which traces it inline.
- **env.py: wall trip and fuel weight.** There is no `T_wall_max` trip. Clinker coating is not modelled, so the modelled wall runs several hundred degrees hotter than the contract says (deviation D1: the wall temperature "should not be read as a prediction"). A live trip cannot rest on a disclaimed quantity. `T_bz_max` already catches ring formation on the solid, which is validated.
  `fuel_weight` is 0 for the 0.6 line, which scores setpoint tracking alone. A running cost is a real part of every such plant, but its weight against tracking accuracy is a design decision, and an arbitrary weight turns a tracking benchmark into a multi-objective problem. The glass furnace showed the risk: a 0.1 fuel weight against a quadratic tracking term made a 6 K cold furnace with minimum fuel the optimum of the stated objective. The field and the term stay, so a weight can be set once there is a defensible way to do it (docs/roadmap.md).
- **env.py: lime_max.** Going cold is not only that: at minimum fuel the burning zone holds just above `T_bz_min` while free lime climbs past 30 %. Without a free-lime limit a cold kiln would be charged its tracking cost for as long as it ran, and `failure_cost` (sized on the 5 % limit) would be worth only about 400 such steps.
- **env.py: free-lime limit.** The day's free-lime limit (state `target_lime`) is drawn per window. The sourced span is 0.6 to 2.0 % (Lafarge US 5,650,005; Pretoria Portland Cement US 6,790,034 rejects clinker above about 2 %). The draw is 1.0 to 2.0 %.
- **env.py: reward floor.** The floor is the shipped MPC's long-run mean free-lime error under the shipped raw-meal disturbance: 4.9e-5 as a fraction (lowest of three seeds, 4.9, 6.5 and 8.4e-5; PID 7.0 to 10.1e-4) over 1560 hold steps after a 180-step burn-in (`scripts/measure_hold.py`). It is an upper bound on the achievable floor. `e_tol` is 0 provisionally, because the free-lime specification band comes from the plant's quality system and is still to be supplied. Fuel above the hold-phase rate (1.824 kg/s for the PID, 1.790 for the MPC) is charged at weight 1.

- **oracle.py: off-spec term.** The score's off-spec clinker (`compute_reward_terms`) is the clinker made on a step that ends over the day's limit, at `off_spec_value` a tonne, and `off_spec_per_percent` for each percent over. The planner charges it as the env does, so a plan from a window that starts over the limit replays (K8). The term has no gradient, so the limit below steers the plan.
