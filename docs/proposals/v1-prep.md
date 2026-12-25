# v1 prep: step 0 of the design-model handover

The owner's handover of 2026-11-30, "prepare the v1 design models before the transfer
track", asks for a triage before any code: an inventory of the in-flight branches, a
plan per v1 task, and three decisions. This page is that triage, done on 2026-11-30.

- **Base.** It is read against `origin/int/amendment3` at 0c546de1 (PR 346,
  2026-11-29), not `main`. int leads `origin/main` by 1195 commits and trails it by
  10. Those 10 are CI supply-chain work (PR 300), a CI re-record (PR 234) and the
  long-strata proposal (PR 172). None of them touches a v1 task's plant.
- **Scope.** No code was changed, nothing was merged, rebased or deleted, and no test
  or bob job ran. The handover was written against `main` and the owner's untracked
  copy of the charter, so where it and int disagree, the difference is listed
  (section 4) instead of chosen.
- **Sources read.** int's charter, task status and task protocol
  (`docs/task-protocol.md`), each v1 task's `PHYSICS.md`, observation and readings,
  the v1 manifests, the open PRs and the side-session notes of the v1 builds.
  `CONTRIBUTING.md` and `docs/reward-shaping.md` were searched for the rules this page
  touches, not read in full.

## 1. The handover's rules against the v1 protocol

On 2026-11-27 the owner replaced the charter's gates with the nine-item protocol in
`docs/task-protocol.md`. int's `docs/proposals/task-charter.md` says so in its header.
The owner's untracked copy in the main checkout is an older text (318 lines against
int's 379): it lacks that header, Amendments 6 and 7, and the rewritten J3 to J5. The
handover cites the older copy.

| Handover cites | Closest v1 protocol item | Fit |
|---|---|---|
| B4: a new number cites a source or is `ours` with its family range in `PHYSICS.md` | No item. The reading "Source every price first" (items 2 and 3) is stricter for prices | Compatible. B4 stays as practice; prices must be sourced, not `ours` |
| B5: limits by kind, weighted scenarios | Item 2: a score in the job's units over a fixed episode, nothing at its end to game. Weights sit in the manifest's `scoring` part | Compatible |
| B6: a behaviour test per property change, tolerance written first | Item 6, check 1: the physics matches one published figure | Compatible; B6 is the broader practice |
| D1: nothing tuned on results | Item 3: one expert from a written recipe, frozen as data (`tg.make_reference`) | Compatible |
| J1: the reference ladder | Item 3 | Compatible; the ladder is the process recipe |
| J6: step time at most 3 times the median at batch 256 | Item 7: an episode under 1 s on CPU, as its share of a vmapped batch | Different measures. Report both |
| "Bump the env version" | Item 9: a frozen task never changes; a change becomes `<task>-v2` beside it | Conflict for hvac and cstr (section 4, C3) |
| "Re-record baselines with the existing scripts or CI job" | Item 4: `scripts/record_v1.py` records nothing, expert, observation-only MPC, PPO and SAC | Conflict on cost (section 4, C8) |
| "Room reported, not gated" | Item 5: the observation-only MPC beats the expert, interval above 0; `freeze_v1.py` refuses a record without room | Conflict (section 4, C8) |
| Condition 1: the model has the named property | Charter B1, item 6 check 1 | Compatible |
| Condition 2: the score is the plant's job | Items 1 and 2 | Compatible |

## 2. Branch inventory

All local and remote branches whose names match a v1 task, the handover's patterns or
`extra/` were listed: 138 refs. "vs int" is behind/ahead of `origin/int/amendment3`.
Only the rows below carry commits int lacks. Every other matching branch is fully
merged into int (ahead 0), so its content is on int or was superseded there; they are
listed by name under each task.

### glass_furnace

| Branch | Last commit | vs int | Change | Section-2 items | Conflicts |
|---|---|---|---|---|---|
| `study/glass-room` (local; worktree `glass-room`) | 2026-11-29 | -464 +1 | 2a993dd5: the family's room over five members, 1.170 (1.132 to 1.207), against 1.048 for the registered task; write-up in `docs/proposals/glass-furnace-room.md` | None; evidence for 2.1.1 | None. Unpushed: lost if the worktree goes |
| `claude/glass-furnace-room-49f6bd` (local) | 2026-11-07 | -1019 +1 | Room against charter draft 3's foresight ceiling, one doc | None | Superseded by `study/glass-room` |

Merged into int: `claude/glass-bath-rebuild-b72b7b` (11-08), `ladder-rows/glass`
(11-08), `oracles/glass-a3` (11-09), `fix/glass-oracle-findings` (11-10),
`feat/stream-glass-reactor` (11-11), `origin/plant/glass` (10-04), and
`origin/study/glass-room` (PR 256, piece 1: block defects and their reading).

### distillation

| Branch | Last commit | vs int | Change | Section-2 items | Conflicts |
|---|---|---|---|---|---|
| `distillation/v1` (local only; worktree `sleepy-brattain-472b05`) | 2026-11-29 | -52 +11 | The observation-only MPC (off spec paid on the belief, the filter on each minute's meter), PR 228 merged in with the bottoms' second pass split into `reprocess`, the reference frozen on that score (cascade, distillate 0.98857), card inputs, record shards (PR 343) | None of 2.2: the analyser is already on int | Contains PR 228, so `feat/distillation-priced-score` must not land on its own. Unpushed |
| `feat/distillation-priced-score` (draft PR 228) | 2026-11-23 | -609 +1 | Prices the distillate's give-away and sells off-spec distillate a grade down | None | Carried by `distillation/v1`, with a change |
| `origin/feat/distillation-oracle` | 2026-11-14 | -651 +1 | An older head of the oracle rebuild on the shared solver | None | Superseded: the rebuild reached int as ad3b6854 through PR 291 |

Merged into int: `claude/task-distillation-review-642894` (11-23),
`fix/distillation-reference-bottoms` (11-23), `feat/distillation-oracle` (local, 11-25),
`origin/feat/distillation-oracle-int` (PR 291, 11-25), `test/runners-distillation-mpc`
(11-25), `fix/distillation-recipe-tolerance` (11-26),
`fix/distillation-recipe-cpu-spread` (PR 345, 11-29).

### ph_neutralization

| Branch | Last commit | vs int | Change | Section-2 items | Conflicts |
|---|---|---|---|---|---|
| `feat/ph-observing-mpc` (pushed, no PR) | 2026-11-28 | -167 +6 | pH's observation-only MPC on the shared estimator | None | It fails item 5: leaves the permit on 7 of 30 episodes, saving -37.6 % [-121.6, +46.7] |
| `origin/wip/ph-oracle` | 2026-11-12 | -676 +2 | An older head of the pH oracle on the shared solver | None | Superseded: on int as 8d3d8c0f and 4dde3fed |

Merged into int: `claude/plant-ph-ucstr-37f79d` (11-06, "Give pH its probe": the probe
lag 2.3 asks for), `land/hvac-ph` (11-11), `fix/ph-oracle-solver` (11-13),
`claude/task-ph-review-a057ce` (11-23), `fix/ph-review-stale-notes` (11-23),
`feat/ph-to-eight` (11-24), `feat/ph-evaluation-cut` (11-25),
`docs/ph-room-from-placement` (11-25), `feat/ph-review-fixes` (11-25),
`feat/ph-capacity-charge` (PR 320, 11-28), `chore/refreeze-ph` (PR 328, 11-28).

### boiler_drum

Nothing carries unmerged work. Merged into int: `fix/boiler-oracle-backoff` (11-15),
`claude/task-boiler-review-be5ef3` (11-23), `review/boiler-drum-docs` (11-23),
`review/boiler-drum-pump-delay` (11-23), and `extra/boiler-drum-solved` (PR 258,
11-24), which moved the task to Extra as solved. Both branches the handover asks about
have already landed.

### cstr

| Branch | Last commit | vs int | Change | Section-2 items | Conflicts |
|---|---|---|---|---|---|
| `origin/proto/cstr-production` (draft PR 233) | 2026-11-23 | -609 +3 | Prototype script: every rung under valve-position control, ceiling repaired, unregistered | None | Superseded by cstr-v8 (PR 252) and cstr-v1 (PRs 339, 340) |
| `fix/cstr-repair` (local) | 2026-11-23 | -630 +2 | The first two commits of the same prototype | None | Superseded with PR 233 |

Merged into int: `claude/plant-cstr-tank-3e1e49` and `origin/plant/cstr-four-tank`
(11-06), `fix/cstr-catalyst-loss` (local, 11-09), `claude/task-cstr-review-b6572e`
(11-23), `proto/cstr-replace` (11-23), `feat/cstr-production-v8` (PR 252, the jacketed
rebuild, 11-25), `fix/cstr-v8-review` and `fix/cstr-ladder-rest-test` (11-25),
`feat/cstr-feed-cut` (11-27), `feat/cstr-v1` (11-28), `feat/cstr-scored-again` (PR 339,
11-29), `feat/cstr-v1-freeze` (PR 340, 11-29). The jacketed rebuild the handover asks
to finish is finished and frozen.

### hvac

| Branch | Last commit | vs int | Change | Section-2 items | Conflicts |
|---|---|---|---|---|---|
| `claude/task-hvac-review-6a52cf` (local) | 2026-11-23 | -637 +1 | wip: source capacity and reset | None | Superseded by `plant/hvac-source-capacity` (PR 229) |
| `tmp/hvac-bar` (local) | 2026-11-24 | -506 +1 | A merge of int into a scratch branch | None | Nothing of its own |

Merged into int: `land/hvac-ph` (11-11), `plant/hvac-source-capacity` (11-23),
`feat/hvac-exit-rule-row` (11-24), `feat/hvac-evaluation-cut` (11-25),
`fix/hvac-review-defects` and `fix/hvac-replay-charges` (11-26), `ph-hvac-v1-work` and
`fix/hvac-edge-and-defaults` (PR 306, 11-27), `feat/hvac-observing-mpc`,
`feat/hvac-comfort-curve` (PR 333) and `feat/hvac-v1-freeze` (PR 337), all 11-28.
Draft PR 226 (`feat/zone-backoff-binding-moment`) is marked superseded in its title.

### wind_turbine (optional)

| Branch | Last commit | vs int | Change | Section-2 items | Conflicts |
|---|---|---|---|---|---|
| `feat/wind-v7-on-int` (local) | 2026-11-28 | -82 +1 | A merge of int into the v7 stack as a probe base; both parents are in int | None | Nothing of its own |
| `fix/te-wind-a3`, `fix/thermal-energy-wind` (local) | 2026-11-08 | -1012 +1, -1020 +1 | The v5 rebuild's commits | None | Superseded by the v7 rebuild (PRs 235, 244, 247, 344, 346) |
| `claude/plant-wind-comp-53b69a` (local) | 2026-11-06 | -1153 +1 | Records the compressor oracle's result, one file | None | Superseded |

Merged into int: `origin/expert/wind-nrel-baseline` (10-28), `origin/plant/wind-compressor`
(11-06), `feat/wind-v7-wind`, `feat/wind-v7-power`, `feat/wind-v7-anemometer` and
`claude/task-wind-review-b471f2` (11-23), `feat/wind-v7-shaving` (11-24 locally),
`fix/wind-step-peak-time` (11-25), `feat/wind-turbine-v1` (11-28), and on 11-29
`feat/wind-v7-rainflow`, `feat/wind-v7-gains`, `land/wind-v7-shaving`,
`feat/wind-anemometer-behind-rotor` (PR 344), `fix/wind-int-ci` (PR 346).

On no branch: wind's observation-only MPC and its price work (bob,
`~/scratch/2026-11-28-v1-wind/`), and its task page `docs/proposals/v1-wind-turbine.md`,
untracked in worktree `gracious-panini-5de0f8`.

### Open PRs

| PR | Base | State | Subject |
|---|---|---|---|
| 348 | int | open, auto-merge off | reactor frozen as `TargetGym/reactor-v1` |
| 347 | int | draft | Batched MPC solves (`record_v1 --batch`) |
| 305, 304 | main | open | Dependabot |
| 253 | int | draft | Aircraft docs, stale numbers |
| 251, 239 | A320 chart, int | draft | 3D fuel law; 2D airliner on the A320-233 chart |
| 240, 230 | int | draft | wake_surf next version |
| 233 | int | draft | cstr production prototype (superseded) |
| 228 | int | draft | distillation priced score (carried by `distillation/v1`) |
| 226 | int | draft | hvac zone back-off (superseded) |
| 153 | main | draft | 0.8.0 integration branch, "do not merge" |

## 3. Per task: what int has, what remains, new numbers

Development stamps on int: `glass_furnace-v6`, `distillation-v9`,
`ph_neutralization-v6`, `boiler_drum-v6`, `cstr-v8` (frozen as `cstr-v1`), `hvac-v6`
(frozen as `hvac-v1`), `wind_turbine-v6`.

### glass_furnace: v6, not v1

int already has most of 2.1:

- **2.1.1, score the job.** The score is the job, not the crown setpoint. Per step in
  EUR it charges:
  - fuel at 60.5 EUR/MWh [S21];
  - the charged pull at 600 EUR/t (the owner's pick, no source found) when the canal is
    under 1100 C [S16] or the fining share leaving is under 0.5;
  - otherwise the plates the cold end rejects, `1 - exp(-d)` at `d` defects per plate.
- **2.1.1, delayed quality.** Quality is read late: the fining share and the defects per
  plate arrive at the cold end 1080 s late (family range 14 to 20 min [S40 to S42]).
- **2.1.2, scenarios.** The normal day (0.7), a planned 10 % pull rise or fall shown 8 h
  ahead (0.05 each), and an unannounced 6 % gas heating-value swing (0.1 each).
  Episodes are 7 days (5040 steps of 120 s), not 13.3 h, and stream regimes last a
  week on average. No recipe or colour change.
- **2.1.3, instruments.** The crown couple has 0.36 K of noise: a type B element on an
  E+H iTEMP TMT82, read from the datasheet. The floor and canal couples take the same
  figure (`ours`). There is no quantisation.
- **2.1.4, the reversal.** int's page already says "25 min, 40 s gap, averaged", and
  `physical.py` has `reversal_dead_time = 40.0` and `reversal_firing_floor = 0.05` as a
  time mean. The "instantaneous changeover" text is `main`'s. The only drift left is
  that the page doesn't mention the 0.05 firing floor.
- **The crown limit.** It is protected by an override 5 K under 1620 C [S13], the
  owner's pick and a listed known deviation.

**v1 state.** There is no observation-only MPC on any branch, no card and no record.
- Room is 1.048 (1.041 to 1.056) on the registered task and 1.170 over the family
  (`study/glass-room`, local).
- A readings-only planner saves 0.41 EUR a step, with an interval of -0.09 to 0.91, so
  item 5 is not met.
- The owner put piece 2 (the family in the plant, the table reference, a readings-only
  quality signal, records) after 0.8.0, "unless a pick parks". pH parked on item 5 on
  2026-11-28.

**Remains.**
- The quality proxy: the owner's choice (question 3).
- A recipe or colour change scenario. REALITY.md documents that such changes happen
  [TR13, TR14], but their size, ramp, notice and frequency are "not found". A scenario
  would need `ours` numbers with no family range, which B4 does not allow until a
  source is found.
- Quantisation of the couples: needs a transmitter resolution from a datasheet.
- The "Reserved for hidden plants" heading in `PHYSICS.md`: cullet variation, a shift
  in regenerator effectiveness, a multi-zone firing split. This is a doc change only.
- Note for a later MIMO version: electric boost (gas against electricity price) is the
  most defensible second actuator. It is not built.

**New numbers.**
- Quantisation step: needs a source.
- Recipe change size, rate and notice: need sources.
- A crown wear price: REALITY.md concludes "crown wear has no family price". There is a
  rebuild cost of 35 MEUR (2008) for an 18-year furnace [S37], but no law of wear
  against temperature (section 4, C5).

### distillation: v9, v1 build on hold

- **Already on int.** int has 2.2's main item:
  - the analysers are sample-and-hold with a 5 min cycle and a 5 min dead time
    (`_CHROMATOGRAPH` in `env_jax.py`), inside the cited 3 to 30 min [D5];
  - the observation is the two products, one tray temperature, both moves and the
    metered feed.
  - The handover's "D2 instantaneous" is `main`'s page.
- **Hydraulics.** int models linearised tray hydraulics, tested by
  `test_distillation_hydraulics.py`. Moving "hydraulic lag" to hidden plants would
  remove physics from the design model (section 4, C7).
- **Molar flows.** Constant molar overflow is a stated simplification on int, so
  listing non-constant flows as reserved is a doc change only.
- **Remains.** The reserved heading. Then the v1 build itself, on hold: push
  `distillation/v1`, finish the record (7 MPC episodes saved, each saving 6.4 to 6.8 %,
  weighted +6.6 %; 34 were queued when it stopped), then the card and the freeze.
- **New numbers.** None from the handover. `distillation/v1` carries PR 228's prices:
  - the light key at 100 kmol a kmol [D8];
  - off-spec distillate a grade down at 8.45 [D9];
  - the bottoms' second pass at 3.206 (`ours`, "no price was found").

### ph_neutralization: v6, parked on item 5

- **Already on int.** int has 2.3's probe:
  - both stage probes read with a 10 s lag, a 10 s dead time, 0.01 pH noise and a
    0.01 pH step (`env_jax.py`), marked provisional [McMillan, Control Global 2013];
  - the mixing and measurement delay, 5 to 20 s [P7], passes its test;
  - ideal valves and a single buffer species are listed deviations.
- **Remains.**
  - A sourced electrode noise. int's page says no noise source was found, and McMillan
    gives 0.02 pH only as an accuracy target.
  - The reserved heading.
  - Item 5 fails. The observation-only MPC needs a planner that hedges on its belief's
    spread, which is a new design, not a model change.
- **New numbers.** Electrode noise: needs a source. Until then it stays `ours` at 0.01,
  inside McMillan's 0.02 target.

### boiler_drum: v6, Extra as solved

- **On int.**
  - Runback and feed-pump-trip scenarios, with the cost in GBP at the imbalance price.
  - The ladder's cascade costs zero on 64 of 64 normal and low-load seeds.
  - A fuel loop (room 1.0004) and a turbine-valve lead were tried and dropped
    (PRs 218, 227).
  - The task has been Extra since PR 258.
- **Remains.** No model change, as the handover says. The status-page decision is
  already applied. As a v1 task it cannot meet item 5 while its expert pays nothing
  (section 4, C2).
- **Minor finding.** Test 5 (shrink smaller than swell, [S14]) is a strict xfail,
  which charter D5 forbids.

### cstr and hvac: both frozen

- **cstr.** `cstr-v1` (PRs 339, 340) is the jacketed v8. The jacket has its own energy
  balance and holdup, and its outlet reads 2 min late [S6].
  - The record: MPC +14.1 % [10.2, 17.7], no trips.
  - Its band is unsourced, noted at the freeze.
  - The owner removed fouling ("acts over weeks and has no measured rate"), where the
    handover would keep a known fouling mechanism (section 4, C6).
- **hvac.** `hvac-v1` (PR 337): MPC +20.5 % [16.5, 24.4]. The weather is an OU
  deviation; it has no multi-zone mass. The card still has to be regenerated with
  per-scenario savings.
- **For both.** Any model change is v2. A "Reserved for hidden plants" heading in
  `PHYSICS.md` does not move the freeze, because the plant fingerprint hashes only `.py`
  files (`provenance._env_sources`).

### wind_turbine (optional): v6, v1 build on hold

- **Already on int.** int has 2.5's tower:
  - one fore-aft mode at 0.324 Hz [S1 Table 9-1] with a damping ratio of 0.01
    [S1 Sec. 6];
  - the nacelle fore-aft acceleration is observation 5;
  - the tower's damage-equivalent load is counted by rainflow;
  - check 7 passes at 0.323 Hz.
- **Remains: the v1 build, on hold.**
  - Prices: the owner had not picked them when the rework stopped. Brackets: energy 13
    to 60 $/MWh, pitch travel 0.10 to 0.19 deg a step, callout `ours`.
  - Bug: `failure_cost` is fixed at 60 $/MWh whatever `energy_price` is.
  - The MPC goes onto a branch.
  - The record: about 19 h on 30 lanes.
  - Then the card and the freeze.
  - Room at the bracketed prices: 53 % to at least 72 % over S1.
- **Doc drift.** `PHYSICS.md` still says "Version 5" against the v6 stamp.

### reactor: not in the handover's set

`reactor-v1` is ready in PR 348: MPC +68.6 % [53.2, 71.7], parts recorded, auto-merge
off since "Stop all rework here".

### first_order

A test fixture. Unchanged.

## 4. Conflicts between the handover and the repository

- **C1. Base.** The handover describes `main`. On int, most of section 2 is already
  done:
  - distillation's analysers, pH's probe, wind's tower mode;
  - glass's job score, delayed quality and couple noise;
  - cstr's jacket, and the README's task count, which is 25, matches the registry and
    is checked by `tests/test_docs.py`.
- **C2. The v1 set.** The handover picks glass, distillation, pH, boiler, one of
  cstr/hvac, and maybe wind. Under the protocol:
  - hvac-v1 and cstr-v1 are frozen, and reactor-v1 is ready;
  - pH fails item 5, and boiler is Extra as solved, so neither can meet item 5;
  - glass hasn't met item 5;
  - only distillation and wind are near v1, and both are on hold.
- **C3. Frozen tasks.** "Bump the env version" cannot apply to hvac-v1 or cstr-v1: a
  change becomes v2. The plant fingerprint includes `base.py`, so the dead-code removal
  of 3.2 would move every plant part, and `tests/test_v1_freeze.py` would fail for both
  frozen tasks (and the reactor once PR 348 lands).
- **C4. The reactor.** The handover leaves it out, while its freeze is ready and
  waiting only on auto-merge.
- **C5. Glass crown.** The owner picked a protected override. The handover wants a
  timed or zone limit priced through refractory wear, and int's record finds no family
  wear price.
- **C6. cstr fouling.** The owner removed fouling. The handover wants an operator-known
  fouling mechanism in the design model, which would be a cstr-v2.
- **C7. Distillation hydraulics.** int models tray hydraulics. The handover would put
  hydraulic lag in the hidden plants, which removes physics from a task whose v1 record
  is half run.
- **C8. Gates and cost.**
  - The handover reports room "not gated". Item 5 gates the freeze, and `freeze_v1.py`
    refuses a record without room.
  - "Re-record per PR" is, under item 4, a bob record of hours to a day per task
    (cstr's MPC line took 6 h, reactor's 16.8 h, SAC about 5 to 6 h).
- **C9. Dead code.**
  - `reward_version` appears 79 times in 36 source files (`base.py`, `registry.py`,
    the reactor's `env_jax.py`, 14 files defining `compute_reward_v1`), in 17 test
    files and 2 scripts.
  - `CONTRIBUTING.md` says TargetFoundation looks up `compute_reward_v1` by name, so
    removing it can break a consumer outside this repository.
  - The retired headlines live in `scoring.headroom` and its callers (scorecard tests,
    `scripts/evaluate_baselines.py`, `scripts/generate_baseline_table.py`, the glass
    oracle and its reference row).
  - The tuning scripts are `scripts/tune_pid.py`, `tune_process_experts.py`,
    `tune_industrial_experts.py`, `tune_inner_loop.py`, `tune_aircraft_guidance.py`
    and `tune_formation_hold.py`. Tests reference them (`tests/test_tune_scripts.py`,
    `tests/experts/test_tuning.py`, `tests/experts/test_pid_tuning.py`,
    `tests/test_registry_rules.py`, `tests/test_trips_in_tests.py`), and so do the docs.
- **C10. Two charter texts.** The handover's step 0.2 reads the owner's untracked
  `task-charter.md` and `task-status.md`. int's tracked copies are newer. The untracked
  files were left untouched.
- **C11. Work at risk.** Four pieces exist only in one place:
  - `distillation/v1` (11 commits);
  - `study/glass-room` 2a993dd5;
  - wind's task page (untracked);
  - wind's MPC (bob scratch only).

## 5. Proposed plan, pending the owner's answers

1. Keep hvac-v1 and cstr-v1 as they are. Add the "Reserved for hidden plants" heading to
   every v1 task's `PHYSICS.md` in one docs PR; it moves no fingerprint.
2. Land PR 348 (reactor-v1) as recorded.
3. distillation: push `distillation/v1`, finish its record, card and freeze. Leave its
   hydraulics in. Close draft PR 228 once `distillation/v1` lands, since it carries it.
4. glass: keep int's cold-end quality reading and the crown override. Build piece 2
   with an observation-only MPC for item 5. Add quantisation and a recipe-change
   scenario only once sources are found.
5. pH and boiler stay out of v1 until a hedging MPC (pH) or a cost the expert pays
   (boiler) exists.
6. Defer the dead-code removal to the first v2 batch, keeping `compute_reward_v1`
   until TargetFoundation no longer needs it.
7. Close the superseded branches and drafts (PRs 226, 233, and the branches marked
   superseded above) only on the owner's approval.

## 6. The owner's decisions

Given by picker on 2026-11-30.

| Question | Answer |
|---|---|
| (a) cstr or hvac | "Keep both frozen": hvac-v1 and cstr-v1 stand. Only the reserved heading is added |
| (b) Which branches land | "distillation/v1": push it now, land it after its record. Nothing else lands |
| (c) glass's quality proxy | "Keep int's cold-end reading": the fining share and defects per plate, 1080 s late |
| The reactor's freeze | "Land reactor-v1 as is": auto-merge back on for PR 348 |
| Glass crown (C5) | "Price wear, search sources": search for a wear law first; the crown limit changes only if one is found, the override stays meanwhile |
| Distillation hydraulics (C7) | "Keep them in the design model" |
| pH and boiler_drum (C2) | "Out of v1 for now" |
| Dead code (C3, C9) | "Defer to the first v2 batch": nothing removed now |

So the v1 design-model set is distillation and glass_furnace, with hvac-v1 and cstr-v1
frozen as they are and reactor-v1 landing; wind_turbine stays optional and on hold.

## 7. Outcome, checked on 2026-12-26

Sections 2 to 5 describe int on 2026-11-30. Other sessions carried out the handover's
step 1 between 2026-12-01 and 0.9.0 (main 672ff46c, 2026-12-22), in a different form
from the one planned here.

- **Frozen v1 tasks on main:** cement_kiln, cstr, distillation, glass_furnace, hvac,
  overhead_crane, plane, plane3d_racetrack, reactor, unstable_cstr and wind_turbine.
  The reactor (PR 348), wind_turbine (PR 363) and distillation froze as section 6
  decided. glass_furnace froze on a gas-quality reading (v7).
- **Hidden plants.** `docs/transfer-track.md` and `src/target_gym/transfer/hidden/`
  hold a hidden-plant catalogue per task, with a page each in `docs/transfer/`. Those
  catalogues replace the planned "Reserved for hidden plants" heading in each
  `PHYSICS.md`, and the pages' known deviations now point to them. pH, boiler_drum and
  other unscored or Extra tasks have catalogues too.
- **Glass crown.** Crown wear is priced by the crown's day variance (2026-12-08), a
  square law whose doubling point is sourced [TR5]. That answers the "Price wear,
  search sources" decision.
- **Still open from the handover:**
  - The README's environment tables are still written by hand. The README's count is
    tested, but `scripts/check_doc_drift.py` does not read the README.
  - The dead code. `reward_version` now has 130 occurrences in `src`. The post-tag
    clean-up session (started 2026-12-25) owns refactors, with a proof that re-stamps
    a task in place when its computation is shown to be unchanged.
  - pH's electrode noise still has no source.

No item on this page needs a session of its own any more: the open items belong to
the post-tag clean-up and the tasks stream.
