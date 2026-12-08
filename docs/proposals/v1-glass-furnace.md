# glass_furnace to v1

One page against the nine items of the v1 task protocol (`docs/task-protocol.md`),
in the format of `docs/proposals/v1-task-pages.md`, written on 2026-12-07 by the
session that builds the task to v1. glass_furnace is one of the next five v1 tasks
(owner, picker 2026-12-05, "Reopen, room probe first"): a room probe through the
pre-flight gate first, then a build only if the interval is above zero.

**Job.** An operator keeps a 500 t/day float furnace's glass fined and at forming
temperature where it leaves for the tin bath, on the least gas, against unannounced
swings in the gas's heating value, planned pull changes and the batch's wander. Every
2 minutes the agent sets the gas valve.

**Score.** EUR a step over a fixed 7-day episode (5040 steps of 120 s), in five
scenarios (normal 0.7, pull_up and pull_down 0.05 each, gas_rich and gas_lean 0.1
each): the gas at 60.5 EUR/MWh [S21], and the glass lost at 600 EUR/t (ours, the
owner's pick) when the canal is under 1100 C or the fining share under its pass
mark, or rejected at the cold end for its defects. No trip: the crown is protected by
the plant's override, a limit, not a price (owner, 2026-12-06).

| Item | Status | Evidence |
|---|---|---|
| 1 | pass | `PHYSICS.md` section 2, "Task"; `REALITY.md`. |
| 2 | pass | The unit is real (EUR); the gas price is sourced [S21]. The lost-glass price, 600 EUR/t, is the owner's, accepted unsourced (owner, picker 2026-12-07, "Freeze with 600, noted"); any price from 300 to 700 EUR/t gives the same back-off. Nothing at the end to game: the furnace runs on past the cut and no reading tells a policy where it is. |
| 3 | pass | The ladder's cascade, frozen as `data/reference/glass_furnace.json` (stamp d5ce9f34): median 49.66 EUR a step against the PI's 73.06 and feedforward's 63.59 (`scripts/reference_ladder.py --freeze`, bob, 2026-12-07). Frozen first on smithers on 2026-12-05 (stamp ac79b942), then again on the guarded plant of issue 310, with `pick_fit` fixed (issue 376): the same gains to four digits. |
| 4 | pass | `data/v1_records/glass_furnace.json`, five lines at 6ff26e42 on bob through labd (2026-12-08): nothing, the expert, the MPC (seeds 200 to 209 of every scenario) and PPO and SAC (30 runs each), on the guarded plant. |
| 5 | fail | The observation-only MPC (`oracle.observation_only_mpc`) on the guarded plant (the record, bob, 2026-12-08): 0.38 % under the cascade, 95 % interval -1.66 to 2.42 %, probability of improvement 0.915, no trip. Ahead on normal (1.3 %), pull_down (2.0 %), gas_rich and gas_lean (0.5 % each); behind on pull_up by 13.7 %, all from one episode, seed 202, which loses its tracking: 78.4 EUR a step of tracking cost against 2.3 to 3.5 on the other nine seeds (126.7 in all against 50.0 to 51.7). On the plant before issue 310's guard the same line saved 1.18 %, 95 % interval 0.76 to 1.60 %, ahead on all 10 seeds (2026-12-07; probe notes, sections 3 and 3b). Why it failed (a trace of seed 202, 2026-12-08): the planner's keep rule, not the plant. Every re-plan from 120 h missed a limit row by about 1e-3, and the rule then kept the plan in force, so the plan made at 116 h ran for the last 52 h while its replay on the filter's estimate showed the fining under its mark from 128 h. The levers' build weighs a re-plan against the plan in force on the same state (owner, 2026-12-08). This design is not recorded again: the levers' redesign (`docs/proposals/glass-furnace-levers.md`) replaces it. |
| 6 | pending | Figure: `test_glass_physical.py::test_conductivity_is_liu_at_1400_c`. Tripping: nothing trips, so the check is empty, as on hvac and distillation. Expert over doing nothing: 49.36 against 52.74 on the normal day (canary, seeds 200 to 209). Determinism, `jit`, `vmap`: `tests/test_env_conformance.py`. |
| 7 | pass | `target_gym.benchmark_speed`, batch 256, one XLA thread on bob (2026-12-07, 3e66f56b): 0.0255 M steps/s, so a 5040-step episode's share of the batch is 0.20 s. |
| 8 | pass | `docs/cards/glass_furnace.md`, written from the record and `docs/cards/glass_furnace.json` (2026-12-08). |
| 9 | pending | `scripts/freeze_v1.py glass_furnace` once the record holds every line. |

## The MPC's filter (2026-12-08)

The observation-only MPC's particle filter collapsed: after a resample its copies were near duplicates, and with walks that move over hours they stayed on one history. On pull_up seed 202 its fining estimate sat up to 0.0043 off while its own spread was about 1e-4, and the fining reading and the floor couples read 0.001 to 0.0036 and 0.2 to 0.44 K under its belief for days. The fix, ruled a defect fix by the pilot: Gordon, Salmond and Smith's roughening (IEE Proc. F 140, 1993, section 4.2), K = 0.2 on the five walks and the gas onset after each resample (`oracle.ROUGHEN_K`).

Checked alongside the expert, 10 seeds a scenario on the levers' plant, the fining share's rms error over each episode (median and worst seed) and the share of steps within two of the filter's spreads (`scripts/glass_room/filter_check.py`, smithers, 2026-12-08):

| Scenario | rms, plain | rms, roughened | within 2 spreads, plain | roughened |
| --- | --- | --- | --- | --- |
| normal | 0.0009 (0.0020) | 0.0008 (0.0017) | 0.33 | 0.42 |
| gas_lean | 0.0030 (0.0150) | 0.0008 (0.0010) | 0.26 | 0.48 |
| gas_rich | 0.0030 (0.0049) | 0.0008 (0.0015) | 0.27 | 0.39 |
| pull_up | 0.0017 (0.0040) | 0.0012 (0.0018) | 0.29 | 0.33 |
| pull_down | 0.0009 (0.0020) | 0.0012 (0.0051) | 0.35 | 0.33 |

Roughening halves the error overall (median 0.0016 to 0.0009) and removes the gas swings' large misses, but on pull_down four seeds of ten came out worse (rms 0.0033 to 0.0051 against 0.0008 to 0.0017). A finding: the filter stays overconfident. Its fining is within two of its own spreads on 39 % of steps, not 95 %, because the rest of its error sits in the plant's own fields (the glass's temperature and fining through the tank), which a jitter on the walks does not reach.

## The pre-flight gate (2026-12-05)

- **Census:** 4096 episodes a scenario under the cascade, no trip, the top 1 % of
  episodes carrying 1.1 to 1.25 % of the value.
- **Canary:** doing nothing and the cascade on Python 3.14 / JAX 0.11.2 against
  3.13 / 0.6.2, seeds 200 to 209: worst gap 2.8e-4 (doing nothing), 2.1e-6 (the
  cascade).
- **MPC, seed 200 of every scenario:** no trip; 4 h knots kept the room, 8 h knots
  lost it on the normal day.

## Sim-to-real (owner's addition, 2026-12-06)

On generic instrument and actuator errors (a probe catalogue registered at run time on
`s2r/integration`), the cascade's gap is 0 to 0.53 % at levels 1 to 3 on four dev
plants, with no trip. The MPC on plant 1, one seed of the normal day, loses its room
at levels 2 and 3 (gaps +0.52 and +0.55 EUR a step against the cascade's +0.13 and
+0.24): a signal, not a measurement.

## Left for v2

- A published price for lost glass, and published defect rates.
- Crown wear, if a source ever prices it.
- The batch and the cullet as decisions; the air preheat, the stack, the level loop,
  the tweel and the waist coolers.
