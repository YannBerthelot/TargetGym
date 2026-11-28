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
| 2 | open | One unit, so no price trades two goals, but two figures set the trade-off and are ours: the 1 K band (four searches, no tolerance found; an open owner item) and the trip's 4 h restart (no restart time found). The episode's end pays a late feed push (below). |
| 3 | provisional | The ladder (`scripts/reference_ladder.py --freeze --tasks cstr`, bob, 7 min) keeps the **pi** rung: a PI from the temperature to the water (Kc -0.119 raw/K, Ti 27.5 min), the feed held where the reset left it, placed 0.7 K above the setpoint; median J 0.3331, against 0.3374 for valve position and 0.3437 for the override. Frozen in a scratch copy only, since item 2's figures come first. The shipped `make_expert` is the valve position controller, which is not this reference. |
| 4 | fail | Nothing recorded on version 8. |
| 5 | probe below | |
| 6 | pass overall, a tie on one scenario | Figure: `tests/pc_gym/cstr/test_cstr_reality.py`, the design point and T2 [S1, Fig. 3]. Trips: a trip costs 960 steps of nameplate, and no step costs more than one, so a trip never pays. Expert over doing nothing (`record_v1`'s hold, `tg.score`, seeds 200 to 209): doing nothing costs 52 % more [29 %, 76 %]; per scenario it costs 77 % more on the normal day, 65 % on the setpoint move, 6.8 % on the catalyst loss and 6.2 % on the cooling loss, and 0.13 % **less** on the feed build-up (0.6426 against 0.6434), the scenario the owner exempted from J2 on 2026-11-27. Determinism, `jit`, `vmap`: the conformance tests. |
| 7 | n.m. | |
| 8 | fail | No card. `scripts/record_v1.py` takes only `charter.FLAGSHIP` tasks, and `tg.score` refuses an unscored one, so cstr needs the owner's word to rejoin the scored set before it can be recorded. |
| 9 | fail | |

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

TODO: filled in from the runs.
