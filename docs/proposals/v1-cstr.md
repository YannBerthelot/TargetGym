# v1 task page: cstr

One page for `cstr` against the nine items of the [task protocol](../task-protocol.md),
in the form of `v1-task-pages.md`. Written on 2026-11-28 by the cstr v1 session, on
`int/amendment3` at 6b26ee4c. The item-5 probe comes first, since item 5 parked
`ph_neutralization` and `compressor_surge`.

## cstr

**Job.** A production operator runs a jacketed exothermic reactor for what it
makes: the reactor's temperature held inside its band by the cooling water, the
feed carried as far as the cooling allows, and cut when the cooling saturates
[S13]. Every 15 s the agent sets the cooling water and the feed.

**Plant.** Version 8 is the registered plant on int: PR 252 merged it (the brief's
"draft PR 252" is out of date). The prototype on draft PR 233 is the same plant
with the reference assembled in its own script; it is not a second candidate. So
the owner's choice between "v8 or the registered plant" does not arise.

**Score.** Lost nameplate production a step (the top feed fully converted), with
product made more than 1 K from the setpoint counted as lost, and an interlock
trip charged 960 steps of it, over a 960-step (4 h) episode. Five scenarios:
normal 0.70, setpoint_move 0.10, catalyst_loss 0.10, feed_buildup 0.05,
cooling_loss 0.05. No edge charge, no burn-in.

| Item | Status | Evidence |
|---|---|---|
| 1 | pass | `cstr/PHYSICS.md`, section 6; [S13, p. 436] |
| 2 | restart sourced; band bracketed, no tolerance found | One unit, so no price trades two goals, but two figures set the trade-off. The trip's 4 h restart is inside the published 3 to 4.5 h. The 1 K band has no published tolerance; the closest figures bracket it, 0.3 to 5 K, and the owner froze the task with it unsourced and noted (2026-11-29). The late feed push is accepted and noted on the card (owner, 2026-11-28). Below, "Item 2's sources". |
| 3 | pass | The ladder (`scripts/reference_ladder.py --freeze --tasks cstr`, 7 min) keeps the **pi** rung: a PI from the temperature to the water (Kc -0.119 raw/K, Ti 27.5 min), the feed held where the reset left it, placed 0.7 K above the setpoint; median J 0.3331, against 0.3374 for valve position and 0.3437 for the override. Frozen on a clean clone at 00b2b6d8 (smithers, 2026-11-28), `data/reference/cstr.json`, committed in f754ba69. The shipped `make_expert` is the valve position controller, which is not this reference. |
| 4 | pass | `scripts/record_v1.py cstr` at f754ba69 (smithers, 2026-11-28 to 29), all five lines on the scoring seeds, `data/v1_records/cstr.json`: doing nothing -51.7 % [-76.4 %, -29.5 %], the MPC +14.1 % [10.2 %, 17.7 %], PPO -142.5 % (15 trips), SAC -99.7 % (31 trips), 30 runs each. The record ran as two clean clones at the same commit, one for the CPU lines and one for the learned agents, merged by line once their parts, seeds and weights matched. |
| 5 | pass | Recorded: the observation-only MPC saves 14.1 % [10.2 %, 17.7 %] over the frozen reference, no trips. The probe below gave 13.9 % [10.1 %, 17.5 %] against the scratch freeze. |
| 6 | pass overall, a tie on one scenario | Figure: `tests/pc_gym/cstr/test_cstr_reality.py`, the design point and T2 [S1, Fig. 3]. Trips: a trip costs 960 steps of nameplate, and no step costs more than one (lost plus off-spec is at most the nameplate), so a window that trips costs at least what any surviving window can. Shown on the frozen tree (bob, 2026-11-29), on every scored scenario: the worst surviving episode under random, all-low and all-high moves, 8 seeds each, costs at most 958.9 against the trip's 960, and the largest surviving step costs 1.0; shutting the water with the feed full trips every episode, 2,828 to 8,487 a window, and through `tg.score` loses 2,116 % [-2,294 %, -1,956 %] to the expert, 10 trips a scenario. `test_an_episode_with_a_trip_costs_more_than_any_without[cstr]` passes. Expert over doing nothing (`record_v1`'s hold, `tg.score`, seeds 200 to 209): doing nothing costs 52 % more [29 %, 76 %]; per scenario it costs 77 % more on the normal day, 65 % on the setpoint move, 6.8 % on the catalyst loss and 6.2 % on the cooling loss, and 0.13 % **less** on the feed build-up (0.6426 against 0.6434), the scenario the owner exempted from J2 on 2026-11-27. Determinism, `jit`, `vmap`: `tests/test_env_conformance.py` on the frozen tree, 55 passed with the large tier, 4 skipped by design (no stochastic disturbance, no attitude rate, not claimed unreachable), among them the reset and step determinism tests, the expert's determinism across resets, `jit`, `vmap` over seeds and `lax.scan`. The published figures: `tests/pc_gym/cstr/test_cstr_reality.py` passes there too. |
| 7 | pass | `target_gym.benchmark_speed`, batch 256, one core on bob: 1.22 M steps/s on 2026-11-28, 0.58 M steps/s on 2026-11-29 with bob loaded. Timed whole: a vmapped batch of 256 episodes of 960 steps runs in 0.31 s after compiling, 1.2 ms an episode; one episode alone takes 21 ms. |
| 8 | pass | `docs/cards/cstr.md` from `docs/cards/cstr.json`. One of its two prices has a published source: the 1 K band has none, only the bracket below, and the card says the owner let it stay unsourced. |
| 9 | pass | `scripts/freeze_v1.py cstr`, `data/v1/cstr.json`, with the band unsourced (owner, 2026-11-29). |

## What the episode's end pays (item 2)

The frozen reference with its feed pushed to the top for the last k steps,
against the same push in the middle of the episode, seeds 200 to 209 (own keys),
as the change in the episode's mean cost:

| scenario | k = 20 (5 min), end | mid | k = 60 (15 min), end | mid |
|---|---|---|---|---|
| normal | -0.43 % (8 of 10 seeds) | +13 % | -1.14 % (8 of 10) | +27 % |
| setpoint_move | -0.47 % (8 of 10) | +1.4 % | -1.25 % (8 of 10) | +15 % |
| catalyst_loss | +0.18 % | +0.55 % | +0.18 % | +2.1 % |
| feed_buildup | 0 | +0.8 % | 0 | +0.7 % |
| cooling_loss | -0.90 % (7 of 10) | +1.5 % | -2.48 % (7 of 10) | +5.0 % |

Weighted by the scenarios' shares, the 15 min push is worth about 0.9 % of the
reference's J to a policy that knows the time.

A push pays at the end because the reactor heats out of the band only after it:
the product comes at once, the off-spec after the episode. The observation has
no clock, so a policy times it only by counting steps from the reset. The fix,
if the owner wants one, is an edge charge on the reactor's state at the end, or
a scored window that ends before the plant does and charges its exits.

## The item-5 probe

### The MPC

`observation_only_mpc(env, params, plan)` in `pc_gym/cstr/oracle.py`, as
`scripts/record_v1.py` builds it:

- **Planner** (`ProductionMPC`): the ceiling's problem without its foresight.
  Over 272 steps (twice 0.99 residence times, the ladder row's window), moves
  held 4 steps each, it minimises the lost production plus 100 times the
  ceiling's margin charge: the band's two edges and the interlock, each backed
  off the probe's 0.1 K resolution, as the ceiling's are. It runs L-BFGS-B in
  the moves' box on the env's own `step_env`, re-solved each step and warm
  started on the last plan. The plan's later moves keep the water valve's
  reserve (below). The plan's model has no scheduled event and holds the feed's
  temperature still.
- **Filter** (`estimation.Estimator`, JAX linearisation): it estimates the
  reactant, the two temperatures with their instruments' history, the activity
  lost, the feed's rise and the feed's temperature (through its day's phase).
  Its random walks are each disturbance's mean rate: S1's 40 % over 90 min,
  10 % over a residence time, and a turn of the phase a day. It reads the
  setpoint, both flows and a cooling failure (the flow meter at no flow)
  exactly.
- **Same constraints and draws.** Both lines are scored by `tg.score` on the
  same seeds, scenario configurations and band; neither is charged anything the
  other is not. The MPC knows no more of the scenario than the reference does.

### Is the filter honest?

`tests/pc_gym/cstr/test_cstr_observing_mpc.py` holds it to two stated spreads.

- **Held valves:** the reactant on the normal day, and the activity and reactant
  at the end of S1's loss, are within the spread. Without the feed's temperature
  in the filter, the loss read 48 % against 40 %, eight spreads off. That is why
  the feed's temperature is in it.
- **Under the MPC, normal day and setpoint move:** the reactant's error is 0.3
  to 0.4 of its stated spread (RMS), the temperature's 0.9 to 1.9.
- **Under the MPC, catalyst loss:** overconfident. With the feed held at its
  top, a 40 % activity loss and a 14 % leaner feed explain the temperatures
  almost alike, and the filter reads the leaner feed: the reactant 0.33 against
  0.51 mol/L at the end, 18 spreads off. Both readings give nearly the same
  production, so the plan stays sound and holds the band, but the stated error
  is not honest here. The reason is the walk: sized to the upset's mean rate, a
  Gaussian walk cannot reach a 40 % jump (19 of its spreads over 90 min). Sizing
  it to reach the jump (0.4 over the square root of the steps) makes the filter
  honest in the upset and noisy on the normal day, where the MPC then left the
  band on 5 steps of seed 100. A filter for rare jumps (an interacting multiple
  model) would serve both; it is not built.

### Scored, first build (water free to its top)

`tg.score` against the frozen pi reference, scoring seeds 200 to 209, one process
a seed, combined by `scoring.headline` (bob, 2026-11-28):

| scenario | weight | MPC | reference | saving | seeds won |
|---|---|---|---|---|---|
| normal | 0.70 | 0.3487 | 0.2771 | -25.8 % | 3 of 10 |
| setpoint_move | 0.10 | 0.2439 | 0.2688 | +9.3 % | 7 of 10 |
| catalyst_loss | 0.10 | 0.2935 | 0.5732 | +48.8 % | 10 of 10 |
| feed_buildup | 0.05 | 0.5526 | 0.6434 | +14.1 % | 10 of 10 |
| cooling_loss | 0.05 | 0.3762 | 0.4958 | +24.1 % | 10 of 10 |
| **saving** | | | | **-2.7 % [-22.2 %, +16.7 %]** | |

No trips, no capped solve. The filter without the feed's temperature scored
-17 % [-46 %, +13 %], with the same pattern.

**Why the normal day loses.** On the seeds it loses, the MPC makes less lost
production than the reference (0.236 against 0.249 on seed 201) but leaves the
band for 177 to 410 steps. The filter is not the cause: its temperature is
right to 0.01 to 0.04 K, and the MPC on the true state does worse (752 steps
out on seed 205). The plan runs the water to its top with the reactor at the
band's margin. The feed's day then warms it, which the plan holds still, and
with the water spent only the feed is left. A feed cut heats the reactor first:
from that state every cut the planner can make peaks 1.6 to 3.7 K higher within
15 min. So no plan returns to the band, and the solver, correctly, finds
nothing better (converged in 3 iterations). A stiffer margin charge (100 times)
keeps the band but loses production (0.317 against the reference's 0.263).

### Scored, second build (the plan's later moves keep the valve's reserve)

The fix is constraint tightening. The move applied now may open the water
fully, and the plan's later moves stop at the valve's 95 % set point
(`valve_rest`, [S13, p. 438]). So the plan settles where the water has room, and
spends the reserve only to correct. A cap on every move, tried first, only moved
the corner to 95 % and did worse. Nothing else changed. Same seeds and command
(smithers, 2026-11-28):

| scenario | weight | MPC | reference | saving | seeds won |
|---|---|---|---|---|---|
| normal | 0.70 | 0.2759 | 0.2771 | +0.5 % | 4 of 10 |
| setpoint_move | 0.10 | 0.2485 | 0.2688 | +7.6 % | 7 of 10 |
| catalyst_loss | 0.10 | 0.2937 | 0.5732 | +48.8 % | 10 of 10 |
| feed_buildup | 0.05 | 0.4617 | 0.6434 | +28.2 % | 10 of 10 |
| cooling_loss | 0.05 | 0.3615 | 0.4958 | +27.1 % | 10 of 10 |
| **saving** | | | | **+13.9 % [10.1 %, 17.5 %]** | `beats_reference` |

No trips on either line, and none of the 48,000 solves hit its cap (2 % end on a
flat line search).

**Where the saving comes from.** Of the weighted saving (0.0466 of the
reference's J of 0.3348), the catalyst loss gives 60 %, the feed build-up 20 %,
the cooling loss 14 %, the setpoint move 4 % and the normal day 2 %. It is
off-spec product avoided. On seed 100, per scenario:

- **catalyst_loss:** the reference's PI shuts the water to its floor too late,
  the reaction dies down, and the reactor runs 5 K cold, off-spec for its last
  two hours. The MPC lowers the water as the activity goes, keeps the reaction
  lit and stays in the band.
- **feed_buildup:** the reference runs away to +8 K with the water at its top.
  The MPC cuts the feed from 6.5 to about 4.6 L/min and is back in the band
  within about 80 min.
- **cooling_loss:** both leave the band during the 5 min failure. The reference
  overshoots again later; the MPC settles.
- **normal day:** a tie. The reference holds the feed where the reset put it
  and spends its valve's reserve on the warming days; the MPC keeps that
  reserve and wins the cooling days instead.

The reference holds none of the three upsets (owner, 2026-11-24: reported
unheld). It is a PI on the water with the feed held, the ladder's kept rung;
the ladder's feed loops did worse. The room is what a controller that moves the
feed on a model makes of them.

**Is the reference's failure the recipe's, or our bug?** The recipe's, by four
checks (2026-11-28):

- **Tuning.** The ladder's bump test at its most sensitive point fits k = -14.2 K
  per raw, tau = 27.5 min and theta = 7.9 min (plus a 0.23 min filter). SIMC with
  tau_c = theta gives Kc = (1/k) tau / (tau_c + theta) = -0.0704 x 1.70 = -0.1195
  and Ti = min(tau, 4 (tau_c + theta)) = 27.5 min: the frozen law.
- **Sign.** `experts/ladder.py` takes the error as setpoint less reading, with a
  negative Kc, so a hotter reactor opens the water, as the runs show.
- **Anti-windup and start.** The integral holds while the valve is clipped, and
  the loop takes over bumplessly from the reset's valves. No cascade or override
  is in the kept rung; the override rung exists and cost more.
- **Saturation.** On the catalyst loss the reactor leaves the band at about
  minute 125, while the water is still at 85 % of its span. It reaches its floor
  only near minute 190. The loop is slow, not saturated. A steady state in range
  exists, as the MPC holds the same feed at the same activity with the water at
  3,500 g/min, so the reference falls to the extinguished branch by its
  dynamics. On the feed build-up the water is at its top and the rung does not
  move the feed, by design.

The shipped valve position expert, tuned by `tune_cstr`, also leaves the band
in all three upsets (the v8 review, 2026-11-25), which is a second
implementation of a recipe-tuned controller failing the same way.

**Cost.** About 7 min per episode on one core, so the MPC line of
`record_v1.py`, 50 episodes in one process, takes about 6 h.

## Item 2's sources (2026-11-28)

A fifth search, from new angles: vendor notes, process patents, restart
records. Every value below was read twice, the second time by another reader
from the source itself.

**The trip's restart: 4 h, inside the published range.**

- Ansari, Moonis and Sheikh, "Applying Process Safety Experiences and Lessons
  Learnt to Achieve Improvements In Plant Up-Time and Stability of Production",
  IChemE Hazards 31, Symposium Series 168 (2021), Tables 3 and 4: "Total time
  taken for plant back to Normal operation", 3 hours after a trip without
  depressurisation (ESD-2) and 5 hours with it. These are the consultants'
  representative times for a hydrocarbon facility, not measurements.
  https://www.icheme.org/media/27724/hazards-31-paper-28-ansari.pdf
- Covestro, US 11,136,285 B2, Example 1 (comparative), a continuous nitrobenzene
  plant: "The startup took 4.5 hours" after a shutdown. Example 3 (comparative)
  lost "450 tonnes of nitrobenzene production" at a 50 t/h load: 9 h of
  production with the 2.5 h shutdown and 1.5 h repair.
  https://patents.google.com/patent/US11136285B2/en

The interlock here cuts the feed without depressurising, the second case, so the
sources give 3 to 4.5 h and the 4 h stays. No trip occurs on any line of the
probe, so the figure does not move the result. A trip never pays at 3 h either:
it then costs 720 steps, more than the 960-step window's lost production on any
line measured.

**The band: no tolerance found; the closest figures bracket 1 K.**

- Akzo Nobel, US 7,173,095 B2, suspension PVC: "conventional controller systems
  led to unacceptable temperature variations of up to 2° C.", and the invention
  keeps the reaction "within 0.3° C." of its temperature. In its Comparative
  Example B, held within 2 C, "the K-value of the product ... is higher than the
  desired K-value of 67.0". https://patents.google.com/patent/US7173095B2/en
- Emerson, a resin manufacturer's batch reactors (2014): "The objective was to
  keep the reactor temperature with 5°C of the setpoint", and the new controls
  "could keep the temperature within 0.5-1°C deviation from the setpoint".
  https://www.emersonautomationexperts.com/?p=46093

So a product held to 0.3 K and a plant's 5 K objective bracket the 1 K band.
Neither is this reactor's tolerance.

**What moving the band changes.** The plant's `T_band` at 0.5 K and 2 K, the
range `ours.json` already gives it, each with the reference frozen again by the
ladder on it and the same MPC scored by `tg.score` on seeds 200 to 209
(smithers, 2026-11-28; scratch copies only):

| band | kept rung | MPC saving | normal | setpoint | catalyst | feed | cooling |
|---|---|---|---|---|---|---|---|
| 0.5 K | valve position | +15.4 % [12.2 %, 18.5 %] | -2.8 % | +28.3 % | +49.6 % | +23.9 % | +41.0 % |
| 1 K (shipped) | pi | +13.9 % [10.1 %, 17.5 %] | +0.5 % | +7.6 % | +48.8 % | +28.2 % | +27.1 % |
| 2 K | valve position | +28.4 % [14.0 %, 38.9 %] | +24.4 % | +8.5 % | +49.2 % | +22.4 % | +43.8 % |

The room holds over the whole bracket, no trips anywhere. At 2 K the ladder's
valve position rung, placed at the band's top, costs more on the normal day than
the pi does at 1 K (0.315 against 0.277), which is where most of the larger
saving comes from.

## Owner decisions this needs

1. **Rejoin the scored set.** Answered 2026-11-28, "Score it again": cstr is
   back in `charter.FLAGSHIP` (PR 339).
2. **Item 2's two figures.** The restart is sourced. The band has no published
   tolerance; the bracket and the band sensitivity above are what there is.
   Answered 2026-11-29, "Freeze it with the band noted as unsourced".
3. **The end move.** Answered 2026-11-28, "Accept and note it": the score is
   unchanged and the card states the 0.9 %.
4. **Item 6 on feed_buildup.** Doing nothing ties the reference there (0.13 %
   cheaper). Reported on the card; the weighted check passes by a wide margin.

## What I ran

- Reference: `scripts/reference_ladder.py --freeze --tasks cstr` on bob, in
  `~/scratch/2026-11-28-v1-cstr/code` (no git there, so the file's commit is
  empty; it is not committed).
- Probes: `~/scratch/2026-11-28-v1-cstr/` on bob (probes 5 and 6, the grid, the
  diagnoses) and on smithers (the cap and tightening tests, probe 8). Scripts:
  `score_seed.py` (one seed through `tg.score`), `combine.py`
  (`scoring.headline` over the seeds), `obs_probe2.py` (one episode, the
  benchmark's keys, cost terms and filter error), `end_probe.py`, `diag3.py`
  (one stuck solve opened up).
