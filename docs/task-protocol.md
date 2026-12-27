# Task protocol

*Adopted by the owner on 2026-11-27. It replaces the task charter's gates for
accepting a task: ceiling convergence, the family sweeps and J2. The charter,
`docs/proposals/task-charter.md` in the repository, stays as history.*

This page says what a task needs before it becomes v1, the version that never
changes (see the [vision](vision.md)). A task becomes v1 when it has all nine
items below. Each task becomes v1 on its own, as it passes.

1. **Job.** One sentence naming a job that a real operator is paid to do, and
   the decision the agent makes.
2. **Score.** A score in the job's own units, over a fixed episode, with
   nothing at the episode's end that a policy can game.
3. **Expert.** One expert: the controller that a written practitioner recipe
   gives, frozen as data (`tg.make_reference`).
4. **Baselines.** Published baselines: doing nothing, the expert, an MPC on the
   true model, and PPO and SAC at one cheap budget (30 seeds, shipped
   settings). The learned agents' numbers are reported whatever they score.
   They are not a pass mark.
5. **Room.** The MPC or a learned agent beats the expert, with an interval that
   excludes zero.
6. **Five checks.** The physics matches one published figure. Tripping never
   pays. The expert beats doing nothing. Runs are deterministic. `jit` and
   `vmap` work.
7. **Speed.** An episode runs in under a second on a CPU.
8. **Card and ID.** One task card and a Gymnasium ID.
9. **Freeze.** The task is frozen at v1 in a fresh namespace,
   `TargetGym/<task>-v1`, with a CI guard. Any later change is frozen as the
   next version, `TargetGym/<task>-v2`, and v2 retires v1 in the release that
   ships v2. The v1 manifest stays as the record of what v1 ran, and making
   `TargetGym/<task>-v1` raises an error that names v2 and the release that
   still runs v1, so each task keeps one plant in the code (owner, by picker,
   2026-12-25). Today's version stamps become development stamps in the
   CHANGELOG.

The foresight ceiling may still be reported beside a task's numbers, as
context.

## The owner's answers

Given by picker on 2026-11-27:

| Topic | Answer |
|---|---|
| The vision | "Adopt the vision" |
| This protocol | "Adopt the protocol" |
| PPO and SAC numbers | "Reported, not required" |
| When a task becomes v1 | "Per task, as each passes" |

## The owner's readings

Given by picker on 2026-11-28, on the v1 task pages. They say how four items
are read. A later reading, of 2026-12-25, follows the table.

| Item | Answer | Reading |
|---|---|---|
| 5, room | "Observation-only MPC" | The room comes from an MPC on the true model that estimates the hidden state from the observations. An MPC that reads the hidden state does not count; its numbers are context, like the ceiling. |
| 7, speed | "Per episode in a batch" | The time is one episode's share of a vmapped batch, not one episode run alone. |
| 2 and 3, score and expert | "Source every price first" | A task waits until every price that trades one goal against another has a published source. The unit a task is scored in is not such a price. Its expert is frozen only after that, since the cost picks the expert's rung. |

Given by picker on 2026-12-25, on the docs audit's recommended answer.

| Item | Answer | Reading |
|---|---|---|
| 2 and 3, score and expert | "Approve all" | The reading of 2026-11-28 was not applied as a gate to the frozen tasks: nine of the eleven froze with some trade-off prices unsourced. Eight of those cards note the owner's acceptance at freeze time, with who accepted the unsourced prices and when. The card of `unstable_cstr` notes no acceptance, and the unsourced band of `unstable_cstr` stands under this reading. All those unsourced prices stand. Each card lists every price with its source, or "ours, not sourced". |

## How a task becomes v1

Three commands, which the task's session runs in this order (added
2026-11-28).

1. `scripts/record_v1.py <task>`, on bob or flanders. It records item 4's
   baselines into `src/target_gym/data/v1_records/<task>.json`, each scored by
   `tg.score` on the scoring seeds: doing nothing, the expert, the
   observation-only MPC, and PPO and SAC at 30 runs of 204,800 steps. The MPC is
   the task's `observation_only_mpc(env, params, plan)` in
   `src/target_gym/observing/<task>.py`, or else in its package's `oracle.py`,
   which may serve several tasks: an MPC on the true model,
   planning from `target_gym.estimation.Estimator`'s belief. It gets each
   scenario's configuration and the planner's, noise zeroed. A new builder goes
   in `observing/`, since every module in a task's package is hashed and one
   added there would move its stamps. A helper several builders share goes there
   too, as `observing/_<name>.py`: the MPC line's stamp covers every module of
   `observing/` its builder imports.
2. `scripts/generate_cards.py`. It writes the task's card, `docs/cards/<task>.md`,
   from its inputs in `docs/cards/<task>.json` and from the record. The inputs
   hold the job, the decision, the score's unit, the prices with their sources,
   and what the task does not model. The record command runs this step too.
3. `scripts/freeze_v1.py <task>`, on a clean commit. It writes the task's
   manifest, `src/target_gym/data/v1/<task>.json`, once. That registers
   `TargetGym/<task>-v1` with Gymnasium and arms the guard,
   `tests/test_v1_freeze.py`. It refuses a task whose reference is stale, whose
   record lacks a baseline or was taken on another plant, scoring or reference,
   or whose record shows no room. For a frozen task whose tree moved,
   `scripts/freeze_v1.py <task> --next-version` writes
   `src/target_gym/data/v1/<task>-v<n>.json` on the same checks, against a
   record taken on the changed tree. The release that keeps running the
   retired version is the newest release tag that ships the retired version's
   manifest. A version that no release ships is refused, since whether such a
   version changes in place is the owner's call.

A task outside the scored set records its lines the same way once its reference
is frozen: `scripts/record_v1.py <task> --lines mpc` writes only the lines named
into `src/target_gym/data/unscored_lines/<task>.json`, with no card and no
freeze (added 2026-12-08).

## Re-stamping a refactor in place

This amends item 9 (owner, by picker, 2026-12-25: "Re-stamp if proven
identical"). Stamps hash source code, so a refactor moves them even when no
number changes. A task then keeps its version and its records if a proof shows
that its computation is unchanged. Any other change is still a new version
beside the old one, recorded again.

The proof is `scripts/prove_identity.py prove --base <commit> --label <name>`.
It runs on bob, since it compiles every planner. It compares the base commit
with the working tree, on one interpreter and so on one JAX:

- **Traced programs, which must be the same.** The jaxprs and their constants
  of the plant's `reset_env` and `step_env` on the scored configuration and on
  each scenario's, the expert's step at every gains level, the reference's
  step, and the scored runs' stream for a task scored on runs. Each is traced
  with the params as inputs and again with the params closed over as
  constants, because XLA folds constants and the two modes can round
  differently.
- **Episodes, which must be bit-identical.** These cover what runs outside a
  single traced program: the expert's host loop, the oracle and the
  observation-only MPC (a cold solve, then warm ones), and both runners of the
  scored runs.
- **Rollouts, which can prove a changed plant program** (owner, by picker,
  2026-12-26: "Accept bit-identical"). When the plant's or the scored
  stream's traced program changed, the proof also runs rollouts at both
  trees. A rollout is an episode and a half through gymnax's own `step`, so the
  auto-reset runs, with random actions. The rollouts start from each scoring
  seed and from four drawn keys, on every configuration above, with the
  params traced and constant. When every rollout is bit-identical, the
  changed programs count as proven, and the re-stamp note says so. Rollouts
  never prove a changed episode or a changed controller program. The
  rollouts run with XLA's default flags, as the records did, so a change that
  only fuses the step differently can still fail on fused multiply-adds. The
  proof lists how many steps of each rollout set tripped and how many reset.

A task is proven when two things hold. First, every stamp of it that moved
was moved only by changed files that a compared part runs. Second, those parts
are identical at both trees, except that a plant's or a stream's changed
traced programs pass when the plant's or the stream's rollouts are
bit-identical. A stamp moved by a file that no part runs (a
recorder script, a record) refuses the task, and so does a change to any
record. Such a task is bumped as before. A change to the hasher itself
(`src/target_gym/provenance.py`) moves every stamp with no code edit, so each
task is then compared on every part it has, and any other changed module must
be one that a compared part runs.

`scripts/prove_identity.py restamp <name>` then applies the proof
(`src/target_gym/data/identity_proofs/<name>.json`). It replaces each moved
stamp in the records. It prepends a note naming the proof to the version's
entry in `data/env_versions`. It lists the proof under `restamps` in the
manifest of the task's current version. A frozen task's manifest parts are updated in place, and
`tests/test_prove_identity.py` checks that every re-stamp names a proof that
proves it.
