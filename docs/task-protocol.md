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
   `TargetGym/<task>-v1`, with a CI guard. Any later change becomes v2 beside
   it. Today's version stamps become development stamps in the CHANGELOG.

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
are read.

| Item | Answer | Reading |
|---|---|---|
| 5, room | "Observation-only MPC" | The room comes from an MPC on the true model that estimates the hidden state from the observations. An MPC that reads the hidden state does not count; its numbers are context, like the ceiling. |
| 7, speed | "Per episode in a batch" | The time is one episode's share of a vmapped batch, not one episode run alone. |
| 2 and 3, score and expert | "Source every price first" | A task waits until every price that trades one goal against another has a published source. The unit a task is scored in is not such a price. Its expert is frozen only after that, since the cost picks the expert's rung. |

## How a task becomes v1

Three commands, which the task's session runs in this order (added
2026-11-28).

1. `scripts/record_v1.py <task>`, on bob or flanders. It records item 4's
   baselines into `src/target_gym/data/v1_records/<task>.json`, each scored by
   `tg.score` on the scoring seeds: doing nothing, the expert, the
   observation-only MPC, and PPO and SAC at 30 runs of 204,800 steps. The MPC is
   the task's `observation_only_mpc(env, params, plan)` in its `oracle.py`: an
   MPC on the true model, planning from `target_gym.estimation.Estimator`'s
   belief. It gets each scenario's configuration and the planner's, noise
   zeroed.
2. `scripts/generate_cards.py`. It writes the task's card, `docs/cards/<task>.md`,
   from its inputs in `docs/cards/<task>.json` and from the record. The inputs
   hold the job, the decision, the score's unit, the prices with their sources,
   and what the task does not model. The record command runs this step too.
3. `scripts/freeze_v1.py <task>`, on a clean commit. It writes the task's
   manifest, `src/target_gym/data/v1/<task>.json`, once. That registers
   `TargetGym/<task>-v1` with Gymnasium and arms the guard,
   `tests/test_v1_freeze.py`. It refuses a task whose reference is stale, whose
   record lacks a baseline or was taken on another plant, scoring or reference,
   or whose record shows no room.

## Recording on GPU

An MPC line may be recorded on a GPU, starting with the first record after
wind_turbine and distillation freeze. Doing nothing, the expert, PPO, SAC and
the tests stay on CPU, and the MPC lines frozen before then stay as they were
recorded, on CPU.

- **Which device, task by task** (owner, 2026-12-01). Before a new MPC
  record, time a few of its steps on CPU and on whatever GPU is free, and
  record on the faster. The record names its device. Time whole-horizon
  steps: cut the episode's loop short, never `max_steps`, since a shorter
  episode plans a shorter horizon. A GPU pays when a plan is short and its
  stages are heavy. It loses when a plan is long and its stages are light,
  because it runs the stages one after another, each as a string of small
  kernels.

  Seconds an episode-step, the GPU's with 8 episodes in lockstep:

  | Task | Plan | CPU | GPU | Records on |
  |---|---|---|---|---|
  | wind_turbine | 120 stages | 6.66 (bob, 4 cores) | 0.41 (L40S), 0.94 (GTX 1080 Ti) | GPU |
  | hvac | 930 stages | 0.38 (bob, its frozen line) | about 90 (GTX 1080 Ti) | CPU |
  | reactor | | | not eligible: scored on runs, which `--episodes` refuses | CPU |
  | cstr | | | not eligible: its MPC is SciPy on the host | CPU |

  The wind CPU and L40S figures are from the GPU study,
  [PR 353](https://github.com/YannBerthelot/TargetGym/pull/353). hvac's CPU
  figure is its frozen line's scoring time over its 34,560 steps, in one
  process. The GTX 1080 Ti figures were measured on 2026-12-01 with the
  deterministic flag on.
- **Where.** On a free GPU: check `nvidia-smi` first. A GPU that other jobs
  share runs a solve far slower, because each of its many small kernels waits
  its turn. On a shared card, also set `XLA_PYTHON_CLIENT_PREALLOCATE=false`.
  All of a line's episodes run on one GPU model.
- **The environment.** A CUDA venv from the lock on Python 3.14, which gives
  the JAX the records name (0.11.2), plus the CUDA plugin of that same JAX. The
  second command only adds packages. Run with `.venv/bin/python` after it, not
  `uv run`, whose sync would take them out again. Unset `LD_LIBRARY_PATH` if
  it names a system CUDA: the wheels bring their own libraries, and an older
  system one makes JAX fall back to the CPU.

  ```bash
  uv sync --frozen --python 3.14
  uv pip install --python .venv/bin/python "jax[cuda12]==0.11.2"
  ```

- **The run.** Eight episodes of a scenario at a time on one GPU, their solves
  batched (`--batch 8`), with XLA's deterministic GPU ops on, so that a rerun
  repeats bit for bit. Each scenario's seeds 200 to 207 fill one batch; its
  seeds 208 and 209 go in a second run, which then builds two lanes, not eight,
  and costs about three times as much an episode (2.7 s an episode-step on a
  GTX 1080 Ti, against 0.94 s for eight). `GPU` is the card's index.

  ```bash
  export CUDA_VISIBLE_DEVICES=$GPU XLA_FLAGS=--xla_gpu_deterministic_ops=true
  .venv/bin/python scripts/record_v1.py wind_turbine --lines mpc --batch 8 --episodes normal:200,normal:201,normal:202,normal:203,normal:204,normal:205,normal:206,normal:207
  ```

- **The line.** Copy each run's `.v1_episodes/` into the checkout that records
  and assemble the line as for CPU episodes, with `--lines mpc --assemble`. Each
  saved episode names its stack: Python, JAX and the GPU's model, CUDA and
  driver versions, and whether the deterministic flag was on. The assembler
  refuses episodes of different stacks, so a line never mixes CPU and GPU
  episodes, two GPU models or two drivers. The line keeps its episodes' stack,
  and the card says it was recorded on a GPU.
- **What to expect.** A GPU episode is not its CPU episode bit for bit. On
  wind_turbine, 12 GPU episodes (seeds 200 and 201 of each scenario, on a GTX
  1080 Ti) landed 16.4 % below to 10.9 % above the same CPU episodes. Their
  mean gap was −0.2 % and its standard deviation 6.9 %, against a
  seed-to-seed spread of 15 to 40 % of a scenario's mean cost. The tower
  fatigue term moves most, since its cycle count follows small changes in the
  trajectory. A rerun on a second card of the same model repeated bit for bit
  ([PR 361](https://github.com/YannBerthelot/TargetGym/pull/361); the GPU
  study, [PR 353](https://github.com/YannBerthelot/TargetGym/pull/353), saw
  −2.9 to +4.2 % on fewer episodes). A GPU line is a new set of numbers, so
  re-record it whole, never only some of its episodes.
