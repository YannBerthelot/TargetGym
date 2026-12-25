# Value oracles: cost and precision

[Certified values](certified-evaluation.md) come with a standard error. This
page answers two questions a user asks before relying on one: how long does a
value take, and can its error bar be trusted? The page measures every public entry
point of `target_gym.certified` (`value`, `gap`, `values_at`, `value_at`,
`StateEvaluator` and `Evaluator`) on every task with certified values, then
shows how to use the entry points in research code.

The numbers come from `scripts/value_oracle_bench.py` and are stored in
`src/target_gym/data/value_oracles.json`. The tables below are generated from
that file.

## Analysis plan

Written on 2026-12-25, before any of the measurements existed. Results that
answer these questions are confirmatory. Anything else found in the data is
labelled exploratory.

### Machine and setup

- bob, AMD EPYC 9454, Linux. Each task runs as one labd job on 2 CPU threads
  (one core and its SMT sibling), the setting of the earlier figures on
  [Certified values](certified-evaluation.md).
- CPython 3.13 and JAX 0.6.2 on the CPU, as the docs deploy pins them. No
  persistent compilation cache.
- Each measured part runs in a fresh process, so a first call's compile time is
  a cold start, as a user meets a first call.

### Tasks and policies

- The 23 tasks with certified values (`certified.AUTO`). first_order,
  formation and wake_surf have none.
- The main scenario of a task is the one with the largest share of operating
  time (`certified.weights`).
- Two policies per task:
  - the frozen reference, `tg.make_reference(task)`, which carries memory (an
    integral, a filter or a mode);
  - the null policy `table` from `null_policies.compiled(task)`, which reads
    the steady-state action for the target from a lookup table and carries no
    memory.

### Time

For each call: wall seconds, CPU seconds (process time over all threads), and
the seconds JAX spends compiling (tracing, lowering and the backend compile),
apart from the seconds spent running.

- `value(task, policy, scenario)` at 64, 256 and 1 024 episodes (the default),
  method `auto`, then a second call at 1 024 episodes. The suite,
  `value(task, reference)`, at the defaults of `value`.
- `Evaluator` over all scenarios at 64 and 256 episodes (the default): the
  build, then two calls.
- `gap(task, reference, plant, scenario)` at its defaults, on the first plant of
  the task's `dev` catalogue, and an `Evaluator` with that plant.
- `values_at` on 64 reset states at 16 episodes each, and a `StateEvaluator` on
  32 states in the middle of the scored window at 64 episodes each: the build,
  then a call, and the cost per state.

The plane3d tasks run at most 256 episodes per call: past a few hundred, one
call stalls XLA compiling the episodes' keys.

### Precision

On the main scenario, for both policies:

- **Estimators.** `mc`, `rqmc` and `rqmc+anti` on every task, and `rqmc+kl`
  on hvac. A task's `auto` is one of these estimators, except wind_turbine's `seed_set`,
  which is exact on its seeds and has no interval to check.
- **Is the error bar honest?** Sixteen independent replicates per estimator, of
  256 episodes each (seeds 1000 to 1015), through a compiled `Evaluator`. The
  statistic is the ratio of the observed standard deviation of the 16 means to
  the root mean square of the 16 reported standard errors. Under an honest
  error, the ratio squared follows Fisher's F law with 15 and 16 d degrees of
  freedom, where d is the degrees of freedom of one reported error (7 for
  RQMC's 8 replicates, 255 for MC's 256 episodes). The ratio then lies with
  95 % probability between 0.64 and 1.40 for the RQMC estimators, and between
  0.65 and 1.35 for MC.
- **The truth.** Plain Monte Carlo through `value(..., method="mc")`, the path
  `tg.score` runs a seed on: 8 calls of 1 024 episodes on other seeds (2000 to
  2007), pooled, 8 192 episodes (on the plane3d tasks, 32 calls of 256). The 8
  calls are also 8 replicates of `value`'s own Monte Carlo error, judged as
  above (band 0.49 to 1.51).
- **Bias.** The z-score of the pooled replicates' mean against the truth, both
  errors counted. A score beyond 3 in absolute value is flagged. Since the
  replicates run in the compiled `Evaluator` and the truth on `tg.score`'s
  path, this also checks the one against the other. The values `value` returns
  in the timing runs (`auto`, 64 to 1 024 episodes) are checked against the
  truth the same way.
- **Coverage.** The share of the 16 replicate intervals that hold the truth, at
  plus or minus 1.96 standard errors and at plus or minus t standard errors,
  with t from Student's law at the estimator's degrees of freedom: 7 for RQMC's
  8 replicates (t = 2.36), 255 for MC. Counted only where the truth's standard
  error is under a third of a replicate's; otherwise the truth is too coarse to
  judge an interval. Expected: 95 % with t. With 1.96, about 91 % for RQMC
  (Student's law with 7 degrees of freedom) and 95 % for MC.
- **Error against episodes.** For the reference, one call at 64 and one at
  1 024 episodes beside the replicates at 256, per estimator: the slope of the
  log error against the log episodes. Plain Monte Carlo's is -0.5.
- **Precision per CPU second.** The CPU seconds a call needs for a standard
  error of 1 % of the value, scaled from a measured call as its CPU seconds
  times (se / (0.01 |mean|)) squared. Not defined where the value is 0.

### The value of a state

On the main scenario, for both policies:

- **At the start.** The mean of `values_at` over 64 reset states at t = 0
  against the truth above: a z-score.
- **In the middle of the window.** 32 states at the window's middle step, from
  the policy's own rollouts, with the policy's memory and the store at the
  window's start carried along. From each state, 64 independent runs to the end
  by the script's own loop, apart from `certified`. The loop adds the window's
  costs and the edge charge from the task's definition. Per state, z = (V - G) / sqrt(se_V^2 +
  se_G^2), with V from `values_at` and G from the loop. Agreement means a
  standard deviation of the 32 z-scores between 0.7 and 1.4 and no score
  beyond 4 in absolute value. Where neither side has noise left (no step
  noise), the relative difference instead.
- **Memory.** At the same states, `values_at` with the policy's reset memory
  (the default when `memory` is not given) against the policy's true memory: the median
  relative difference. The memoryless null policy is the control, where the
  difference must be 0.

### Claims tested

- **H1.** The reported standard error is honest: the ratio above lies inside
  the 95 % band.
- **H2.** No estimator is biased: no z-score beyond 3 against the truth.
- **H3.** `values_at` in the middle of the window agrees with the runs on from
  the state.
- **H4.** At t = 0 the mean of `values_at` over reset states is `value`.

With 23 tasks, several estimators and two policies, a few results outside a
95 % band are expected by chance alone: about 1 in 20. Each one is reported
with the run that shows the result, and the pattern across tasks decides.

## Results

Work in progress: the measurements are running on bob.
