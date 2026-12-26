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
- `gap(task, reference, scenario, plant=plant)` at the defaults of `gap`, on the first plant of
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
  which is exact on the task's seeds and has no interval to check.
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
  path, the bias test also checks the one path against the other. The values `value` returns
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

Measured on 2026-12-25 on bob, an AMD EPYC 9454 48-Core Processor, each task
on 2 threads, with CPython 3.13.18 and JAX 0.6.2 on the CPU. Times are wall
seconds unless a column says otherwise. A cell reads n/a where the quantity
does not exist: a relative error needs a value other than 0, and the
reference costs exactly 0 on the main scenarios of boiler_drum and
unstable_cstr, so the reference's error is 0 there too. A cell reads "not run"
for cement_kiln's RQMC estimators: compiling the RQMC programs ran past 54 GB of memory,
the most labd grants a job, after 16 to 50 minutes, on three attempts each.
The task's `auto` is MC, and MC needs under 2 GB there. Whether a leaner build makes
RQMC usable on cement_kiln is an open question for `certified`.

### The four claims

<!-- table:claims -->
| Claim | Results tested | Outside | Which |
|---|---|---|---|
| H1 | 124 | 8 | four_tank null mc 1.42; hvac reference rqmc+anti 1.53; patrol null rqmc 1.45; patrol null rqmc+anti 1.48; ph_neutralization reference rqmc+anti 1.48; plane3d_circle reference rqmc 0.62; plane3d_heading null rqmc+anti 0.64; plane_sine reference rqmc 1.46 |
| H2 | 340 | 3 | four_tank reference value rqmc 64 z=3.5; plane_energy reference value rqmc+anti 64 z=3.4; wind_turbine null value seed_set 10 z=-3.3 |
| H3 | 46 | 0 | none |
| H4 | 46 | 0 | none |
<!-- /table -->

<!-- table:coverage -->
| Estimators | Intervals | Within 1.96 se | Within t se | Expected |
|---|---|---|---|---|
| mc | 656 | 94.5 % | 94.5 % | 95 %, 95 % |
| rqmc | 288 | 91.0 % | 94.8 % | 91 %, 95 % |
<!-- /table -->

- **H1, honest errors.** 8 of the 124 ratios lie outside the band, against
  about 6 expected from chance alone at a 95 % band: a count of 8 or more has
  a probability of 0.28. Six of the eight ratios lie
  above the band, where the reported error is too small. Exploratory, not
  planned: the six high ratios fall on `rqmc` and `rqmc+anti`, on hvac,
  ph_neutralization, patrol's null policy and plane_sine. A test fixed before its
  data then ran on fresh seeds (5000 to 5063, 64 calls per row, on the
  oracle-v2 code): hvac's and ph_neutralization's references under
  `rqmc+anti` and patrol's null policy under `rqmc` gave ratios of 1.02,
  1.09 and 1.03, inside the Bonferroni band 0.78 to 1.24. The pattern did
  not reproduce, so the lead is not confirmed.
- **Coverage.** The stated intervals hold the truth at the nominal rate once
  the multiplier is Student's t at the estimator's degrees of freedom. With
  1.96, an RQMC interval holds the truth about 91 % of the time, as Student's
  law with 7 degrees of freedom predicts. For a 95 % interval on an RQMC
  value, use `v.interval(0.95)`, which takes Student's t on the error's
  degrees of freedom `v.df`: about 2.36 standard errors for RQMC, as the
  usage examples below show.
- **H2, no bias.** 3 of the 340 checks against the truth lie beyond 3. Two are
  RQMC values at 64 episodes, 8 points per net: four_tank's reference at
  z = 3.5 and plane_energy's at 3.4. The same calls at 256 and 1 024 episodes
  lie within 1.4. Exploratory reading, after the data: the plan's
  threshold of 3 suits a normal law, but an RQMC error has 7 degrees of
  freedom, and under Student's law 2 % of honest z-scores then lie beyond 3,
  about 2.7 of the 136 RQMC values checked. The two RQMC flags match that
  count. The third flag is wind_turbine's null policy on the task's 10 fixed seeds,
  whose sample error has 9 degrees of freedom: a score beyond 3.3 then has a
  probability of about 1 %.
- **H3 and H4.** `values_at` agrees with the runs on from each state, in the
  middle of the window, and the mean of `values_at` over reset states agrees with `value`, on
  every task and both policies.

### Time

`value` at method `auto`, in a fresh process: a first call at 64 episodes, a
first call at 1 024 episodes (the default; 256 on the plane3d tasks, 10 seeds
on wind_turbine), the seconds of the 1 024-episode call spent compiling, the call's CPU seconds
over both threads, and a second identical call in the same process.

<!-- table:value-time -->
| Task | Method | 64 episodes | 1 024 episodes | Compiling | CPU | Again | Episodes |
|---|---|---|---|---|---|---|---|
| battery | rqmc | 5.9 | 10 | 3.5 | 17 | 11 | 1024 |
| boiler_drum | rqmc | 7.4 | 7.4 | 5.8 | 10 | 7.2 | 1024 |
| cement_kiln | mc | 6.5 | 8.5 | 5.8 | 13 | 8.3 | 1024 |
| compressor_surge | rqmc+anti | 143 | 155 | 133 | 199 | 155 | 1024 |
| cstr | rqmc | 3.8 | 3.4 | 2.4 | 5.4 | 3.3 | 1024 |
| distillation | rqmc+anti | 15 | 42 | 12 | 75 | 42 | 1024 |
| four_tank | rqmc | 4.4 | 5.1 | 2.8 | 8.5 | 5.0 | 1024 |
| glass_furnace | mc | 25 | 98 | 19 | 178 | 97 | 1024 |
| hvac | rqmc+kl | 17 | 14 | 4.8 | 16 | 14 | 1024 |
| overhead_crane | rqmc | 5.3 | 7.9 | 3.7 | 11 | 7.9 | 1024 |
| patrol | rqmc | 69 | 75 | 58 | 99 | 73 | 1024 |
| patrol_range_bearing | rqmc | 68 | 75 | 58 | 98 | 74 | 1024 |
| ph_neutralization | rqmc+anti | 12 | 18 | 10 | 27 | 18 | 1024 |
| plane | rqmc+anti | 87 | 157 | 77 | 236 | 155 | 1024 |
| plane3d_circle | rqmc | 35 | 35 | 29 | 47 | 35 | 256 |
| plane3d_figure8 | rqmc | 40 | 42 | 31 | 56 | 41 | 256 |
| plane3d_heading | rqmc | 35 | 35 | 29 | 46 | 33 | 256 |
| plane3d_racetrack | rqmc | 40 | 41 | 32 | 56 | 40 | 256 |
| plane_energy | rqmc+anti | 76 | 144 | 67 | 220 | 143 | 1024 |
| plane_sine | rqmc | 31 | 37 | 24 | 52 | 38 | 1024 |
| reactor | rqmc | 15 | 78 | 8.5 | 148 | 78 | 1024 |
| unstable_cstr | rqmc | 2.8 | 3.0 | 1.7 | 4.7 | 3.0 | 1024 |
| wind_turbine | seed_set | 14 | 13 | 12 | 19 | 13 | 10 |
<!-- /table -->

- **`value` compiles on every call.** A second identical call costs as much
  as the first, because `value` builds and compiles a call's programs each time.
  Compiling takes 11 % (reactor) to 95 % (wind_turbine) of a
  call at 1 024 episodes, and half or more on 15 of the 23 tasks. Episodes are cheap
  next to compiling: on most tasks, 1 024 episodes cost little more than 64.
- **An `Evaluator` compiles once.** The build compiles every program, and each
  later call compiles nothing. For more than a couple of values of one policy
  (seeds, parameters, plants), build an `Evaluator` once and call the
  evaluator repeatedly.

Below: the suite value, `value(task, reference)` at the defaults of `value` (every
scenario, weighted); an `Evaluator` over every scenario at 256 episodes per
scenario, the evaluator's build and each later call; one `gap` call at the defaults of `gap`; a
`StateEvaluator` on 32 states at 64 episodes per state, the build and the
wall milliseconds per state in a later call.

<!-- table:evaluator-time -->
| Task | Suite value | Evaluator build | Each call | gap | StateEvaluator build | Per state (ms) |
|---|---|---|---|---|---|---|
| battery | 70 | 28 | 13 | 21 | 2.7 | 88 |
| boiler_drum | 37 | 32 | 0.97 | 16 | 2.6 | 0.84 |
| cement_kiln | 9.6 | 5.6 | 0.60 | 20 | 3.9 | 55 |
| compressor_surge | 235 | 196 | 26 | 334 | 11 | 221 |
| cstr | 19 | 12 | 0.86 | 11 | 2.3 | 14 |
| distillation | 66 | 21 | 12 | 84 | 1.5 | 2.5 |
| four_tank | 6.4 | 2.7 | 0.48 | 12 | 1.4 | 1.4 |
| glass_furnace | 496 | 91 | 89 | 185 | 16 | 2 366 |
| hvac | 46 | 43 | 1.4 | 36 | 3.0 | 16 |
| overhead_crane | 25 | 12 | 1.8 | 26 | 4.6 | 123 |
| patrol | 73 | 64 | 2.2 | 150 | 20 | 167 |
| patrol_range_bearing | 73 | 65 | 2.2 | 150 | 19 | 159 |
| ph_neutralization | 54 | 30 | 6.5 | 47 | 3.3 | 88 |
| plane | 1 073 | 610 | 139 | 338 | 10 | 1 360 |
| plane3d_circle | 46 | 31 | 3.1 | 98 | 12 | 503 |
| plane3d_figure8 | 77 | 33 | 8.3 | 154 | 13 | 1 052 |
| plane3d_heading | 252 | 153 | 15 | 92 | 12 | 507 |
| plane3d_racetrack | 418 | 229 | 44 | 133 | 14 | 1 017 |
| plane_energy | 146 | 71 | 18 | 323 | 9.1 | 1 326 |
| plane_sine | 39 | 27 | 2.2 | 80 | 9.6 | 358 |
| reactor | 352 | 39 | 155 | 164 | 7.0 | 101 |
| unstable_cstr | 16 | 8.8 | 1.4 | 254 | 1.8 | 14 |
| wind_turbine | 74 | 79 | 21 | 28 | 13 | 351 |
<!-- /table -->

A suite value takes 6.4 s (four_tank) to 18 minutes (plane), and an
`Evaluator` build 2.7 s (four_tank) to 10 minutes (plane). A
`StateEvaluator` costs 0.84 ms (boiler_drum) to 2.4 s (glass_furnace) per
state at 64 episodes.

### Is the error bar honest?

The ratio of the observed spread of 16 replicate means to the root mean
square of the 16 reported errors, for the reference and then the null policy, per
estimator (95 % band: 0.64 to 1.40 for the RQMC estimators, 0.65 to 1.35 for
MC). The last column is the largest bias z-score of the task's estimators
against the truth. An empty cell is an estimator not measured on the task; n/a
is an error of 0.

<!-- table:honesty -->
| Task | auto | mc | rqmc | rqmc+anti | rqmc+kl | Largest bias z |
|---|---|---|---|---|---|---|
| battery | rqmc | 1.2, 1.1 | 0.97, 0.87 | 1.3, 1.3 |  | 0.91 |
| boiler_drum | rqmc | n/a, 0.95 | n/a, 1.2 | n/a, 1.2 |  | 1.9 |
| cement_kiln | mc | 0.86, 0.91 | not run, not run | not run, not run |  | 0.87 |
| compressor_surge | rqmc+anti | 1.1, 1.1 | 0.79, 0.95 | 1.1, 0.86 |  | 0.74 |
| cstr | rqmc | 0.93, 0.81 | 1.1, 0.88 | 1.1, 0.88 |  | 1.1 |
| distillation | rqmc+anti | 0.77, n/a | 0.74, n/a | 1.2, n/a |  | 1.3 |
| four_tank | rqmc | 1.2, 1.4 | 0.99, 1.1 | 0.99, 1.1 |  | 1.4 |
| glass_furnace | mc | 0.84, 1.0 | 1.0, 0.94 | 1.1, 0.99 |  | 1.7 |
| hvac | rqmc+kl | 1.2, 1.0 | 1.0, 0.97 | 1.5, 1.0 | 1.1, 0.92 | 1.8 |
| overhead_crane | rqmc | 0.87, n/a | 1.1, n/a | 1.1, n/a |  | 1.1 |
| patrol | rqmc | 1.1, 0.84 | 1.0, 1.5 | 1.2, 1.5 |  | 1.3 |
| patrol_range_bearing | rqmc | 1.1, 0.85 | 1.1, 1.2 | 1.0, 0.88 |  | 1.3 |
| ph_neutralization | rqmc+anti | 0.79, 0.91 | 0.76, 0.83 | 1.5, 1.4 |  | 2.2 |
| plane | rqmc+anti | 0.73, 0.98 | 0.94, 0.81 | 0.73, 1.2 |  | 1.4 |
| plane3d_circle | rqmc | 0.79, 0.67 | 0.62, 0.82 | 0.75, 0.83 |  | 1.3 |
| plane3d_figure8 | rqmc | 0.77, 1.1 | 1.0, 1.1 | 1.0, 1.0 |  | 1.1 |
| plane3d_heading | rqmc | 0.74, 1.1 | 0.66, 0.65 | 0.73, 0.64 |  | 1.2 |
| plane3d_racetrack | rqmc | 0.79, 0.72 | 0.93, 0.91 | 0.86, 0.90 |  | 1.1 |
| plane_energy | rqmc+anti | 0.85, 1.1 | 0.77, 1.2 | 1.0, 1.3 |  | 1.8 |
| plane_sine | rqmc | 0.72, 0.76 | 1.5, 0.82 | 1.2, 0.78 |  | 1.5 |
| reactor | rqmc | 1.0, 1.1 | 1.1, 1.3 | 0.90, 1.2 |  | 1.1 |
| unstable_cstr | rqmc | n/a, 0.98 | n/a, 1.2 | n/a, 1.2 |  | 0.86 |
| wind_turbine | seed_set | 0.97, 1.2 | 1.0, 0.73 | 0.97, 1.0 |  | 0.86 |
<!-- /table -->

Exploratory, not planned: the ratio judges the errors on average, but a single
call's error scatters too. On most tasks the 16 reported errors of an
estimator scatter as much as a sample standard deviation with the estimator's
degrees of freedom (median ratio 0.99 over 124 estimators, field `se_spread`
in the data file). Where costs are heavy-tailed, the errors scatter 2 to 12
times more: MC on cement_kiln's null policy (11.7) and patrol's reference
(9.2), RQMC on plane_sine's null policy (3.1) and on cstr's reference (2.3). On cstr, the 16 RQMC errors at 256 episodes run from
4e-5 to 3e-4 around an honest average. On such a task one call's error can be
several times too small or too large, so pool a few calls before trusting a
small error, as the early-stopping example below does.

### Precision per CPU second

For the reference on the main scenario: the truth, then the CPU seconds each
estimator needs for a standard error of 1 % of the value, from the 16
replicates of 256 episodes. The slope is the log-log slope of the error
against the episodes for the task's `auto` estimator, from 64 to 1 024
episodes; plain Monte Carlo's is -0.5, and a steeper slope means the error
falls faster with episodes.

<!-- table:efficiency -->
| Task | Value | mc | rqmc | rqmc+anti | rqmc+kl | Slope |
|---|---|---|---|---|---|---|
| battery | 0.0003640 | 12 | 5.0 | 4.1 |  | -0.37 |
| boiler_drum | 0 | n/a | n/a | n/a |  | n/a |
| cement_kiln | 15.54 | 0.17 | not run | not run |  | -0.52 |
| compressor_surge | 0.8500 | 98 | 6.6 | 0.41 |  | -1.0 |
| cstr | 0.2787 | 0.23 | 0.00087 | 0.0017 |  | -1.9 |
| distillation | 3.800 | 0.00011 | 0.00012 | 0.00000056 |  | -0.22 |
| four_tank | 94.91 | 2.5 | 1.2 | 2.4 |  | -0.37 |
| glass_furnace | 62.64 | 0.83 | 0.74 | 0.98 |  | -0.59 |
| hvac | 0.008503 | 0.41 | 0.53 | 0.038 | 0.034 | -0.62 |
| overhead_crane | 0.0001582 | 0.52 | 0.0012 | 0.0015 |  | -0.73 |
| patrol | 2.266 | 76 | 20 | 43 |  | -0.61 |
| patrol_range_bearing | 1 675 | 0.00024 | 0.00011 | 0.00022 |  | -0.77 |
| ph_neutralization | 0.06971 | 0.052 | 0.067 | 0.0026 |  | -0.38 |
| plane | 1.005 | 0.11 | 0.00053 | 0.00028 |  | -1.8 |
| plane3d_circle | 4.543 | 3.7 | 0.17 | 0.35 |  | -0.65 |
| plane3d_figure8 | 0.6120 | 14 | 3.4 | 8.1 |  | -0.59 |
| plane3d_heading | 1.025 | 0.021 | 0.0066 | 0.015 |  | -0.11 |
| plane3d_racetrack | 0.6559 | 0.11 | 0.0043 | 0.00098 |  | -0.92 |
| plane_energy | 0.002966 | 11 | 11 | 3.5 |  | -0.50 |
| plane_sine | 58.72 | 3.2 | 0.010 | 0.021 |  | -1.1 |
| reactor | 0.02914 | 1 138 | 20 | 55 |  | -1.0 |
| unstable_cstr | 0 | n/a | n/a | n/a |  | n/a |
| wind_turbine | 0.00005377 | 34 | 26 | 32 |  | -0.32 |
<!-- /table -->

Exploratory: RQMC buys the most on smooth tasks, where a value moves
smoothly with the noise. On cstr, overhead_crane and plane_sine, RQMC reaches a
1 % error for under 1 % of MC's CPU seconds (on reactor, under 2 %), and on
distillation the antithetic pairs cut RQMC's cost about 200 times more. Where
rare events or switching drive the value (battery, four_tank, wind_turbine,
plane_energy), RQMC gains a factor of 2 or less. `auto` picks the cheapest
estimator measured on 17 of the 21 tasks whose value is not 0 (on cement_kiln,
MC alone was measured). On battery and glass_furnace another estimator saves
under 20 %. On plane3d_racetrack, `rqmc+anti` costs about a quarter of
`auto`'s `rqmc`, and on wind_turbine, whose `auto` is a fixed seed set, RQMC
costs about three quarters of MC.

### The value of a state

For the reference, then the null policy. Start: the z-score of the mean of
`values_at` over 64 reset states against the truth. Middle: the standard
deviation of the 32 per-state z-scores and the largest one, or "exact" with
the largest relative difference where neither side has noise left. Reset
memory: the median relative change of the value at the middle states when the
policy's reset memory replaces the policy's own memory.

<!-- table:state -->
| Task | Start z | Middle: z sd, largest z | Reset memory: median rel. |
|---|---|---|---|
| battery | 0.42 / 1.4 | 0.93, 2.2 / 0.94, 2.4 | 0.0076 / 0 |
| boiler_drum | exact, 0 rel. / -0.58 | exact, 0 rel. / exact, 0.000000054 rel. | 0 / 0 |
| cement_kiln | -0.71 / 0.56 | 0.93, 2.9 / 0.97, 2.1 | 0.042 / 0 |
| compressor_surge | 0.60 / -0.17 | 1.0, 2.1 / 0.85, 1.8 | 0.0000080 / 0 |
| cstr | -1.0 / -0.48 | exact, 0.00000089 rel. / exact, 0.000000098 rel. | 0.0013 / 0 |
| distillation | -0.98 / exact, 0.0000043 rel. | exact, 0.000000053 rel. / exact, 0.0000000040 rel. | 0.014 / 0 |
| four_tank | 0.60 / 0.38 | exact, 0.000000059 rel. / exact, 0.000000052 rel. | 0.098 / 0 |
| glass_furnace | 0.69 / 0.27 | 1.1, 2.5 / 0.84, 2.2 | 0.015 / 0 |
| hvac | -0.80 / -0.77 | 1.1, 2.7 / 0.96, 2.9 | 0.0025 / 0 |
| overhead_crane | 0.18 / exact, 0.000011 rel. | exact, 0 rel. / exact, 0.0000000077 rel. | 0 / 0 |
| patrol | -1.5 / 1.3 | 0.94, 2.0 / 1.2, 2.6 | 0.42 / 0 |
| patrol_range_bearing | -1.0 / -0.035 | 0.84, 2.0 / 1.1, 2.2 | 0.37 / 0 |
| ph_neutralization | -1.0 / -0.46 | 1.0, 2.1 / 1.1, 2.8 | 0.0012 / 0 |
| plane | -1.3 / -0.24 | 0.97, 2.8 / 1.0, 2.8 | 0.000026 / 0 |
| plane3d_circle | 1.1 / 1.6 | 0.80, 1.7 / 1.2, 2.9 | 6.8 / 0 |
| plane3d_figure8 | 2.2 / -0.43 | 1.1, 2.6 / 0.98, 2.7 | 10 / 0 |
| plane3d_heading | 1.4 / 0.59 | 0.81, 2.1 / 0.84, 1.9 | 0.000014 / 0 |
| plane3d_racetrack | 1.4 / 0.96 | 0.83, 2.2 / 1.0, 2.6 | 0.000022 / 0 |
| plane_energy | 0.21 / -1.5 | 0.86, 1.6 / 1.2, 2.6 | 0.28 / 0 |
| plane_sine | 1.4 / 1.5 | 1.3, 2.1 / 1.3, 2.4 | 106 / 0 |
| reactor | 0.91 / -0.85 | exact, 0.000000076 rel. / exact, 0.000000082 rel. | 0.0094 / 0 |
| unstable_cstr | exact, 0 rel. / 0.82 | exact, 0 rel. / 1.2, 2.1 | 0 / 0 |
| wind_turbine | 0.80 / 1.1 | 1.1, 2.0 / 1.1, 2.7 | 0.011 / 0 |
<!-- /table -->

A value at a state belongs to a policy and the policy's memory, not to the
plant alone. Passing the reset memory, the default of `values_at` when
`memory` is left out, asks for the value of a policy restarted at the state.
For a policy whose memory steers the plant, that value differs: the median
state's value moves by 7 times on plane3d_circle, 10 times on plane3d_figure8
and 106 times on plane_sine, where the reference's integrators hold the
aircraft on the track. For an integral that only trims a steady offset, the
move is under 1 % (cstr, hvac, ph_neutralization). The memoryless null policy
shows no change, as a policy without memory must. Pass the memory your policy carries at each state,
as the critic example below does.

### Hidden plants

`Evaluator` replicates of the gap between the reference's value on the first
`dev` plant at level 1 and the design model, on the main scenario: 16
replicates of 256 episodes. The pairing gain is the variance of an unpaired
difference of two separate values over the variance of the paired gap, about
how many more episodes two separate values would need for the same error.

<!-- table:gap -->
| Task | Plant | Gap | Ratio | Pairing gain |
|---|---|---|---|---|
| battery | dev 0 level 1 | 0.00000887 +- 0.00000073 | 1.1 | 10 |
| boiler_drum | dev 0 level 1 | 0.00000518 +- 0.000000037 | 0.69 | 1.0 |
| cement_kiln | dev 0 level 1 | 3.72 +- 0.045 | 1.2 | 1.6 |
| compressor_surge | dev 0 level 1 | 0.00694 +- 0.0000048 | 1.1 | 8 736 |
| cstr | dev 0 level 1 | 0.00887 +- 0.000011 | 0.99 | 23 |
| distillation | dev 0 level 1 | 0.0366 +- 0.00000031 | 1.5 | 86 |
| four_tank | dev 0 level 1 | -1.33 +- 0.023 | 1.0 | 202 |
| glass_furnace | dev 0 level 1 | 0.0168 +- 0.0011 | 0.86 | 1 221 |
| hvac | dev 0 level 1 | 0.000339 +- 0.00000090 | 0.92 | 86 |
| overhead_crane | dev 0 level 1 | 0 +- 0 | n/a | n/a |
| patrol | dev 0 level 1 | 0.0598 +- 0.0015 | 0.96 | 128 |
| patrol_range_bearing | dev 0 level 1 | 0.767 +- 0.026 | 0.99 | 3.6 |
| ph_neutralization | dev 0 level 1 | -0.000293 +- 0.00000060 | 0.72 | 208 |
| plane | dev 0 level 1 | -0.00108 +- 0.00000017 | 0.76 | 3 178 |
| plane3d_circle | dev 0 level 1 | 0.0269 +- 0.00041 | 0.93 | 51 |
| plane3d_figure8 | dev 0 level 1 | 0.00813 +- 0.00012 | 1.1 | 116 |
| plane3d_heading | dev 0 level 1 | 0.0000957 +- 0.00000069 | 0.89 | 47 021 |
| plane3d_racetrack | dev 0 level 1 | 0.000469 +- 0.0000047 | 0.86 | 107 |
| plane_energy | dev 0 level 1 | 0.0000412 +- 0.0000024 | 1.3 | 1.8 |
| plane_sine | dev 0 level 1 | 14.9 +- 0.0067 | 1.5 | 3.7 |
| reactor | dev 0 level 1 | 0.000713 +- 0.0000026 | 1.3 | 680 |
| unstable_cstr | dev 0 level 1 | 0.133 +- 0.00028 | 1.5 | 1.0 |
| wind_turbine | dev 0 level 1 | -0.000000902 +- 0.000000013 | 0.99 | 1 334 |
<!-- /table -->

Pairing pays on nearly every task, up to tens of thousands of times on
plane3d_heading. On overhead_crane the first `dev` plant at level 1 changes no
episode of the reference (the task's transfer record shows a gap of 0 for that
plant as well), so the gap is exactly 0 and the pairing gain is undefined.

## Usage examples

Each example runs alone, on cstr, in under a minute on two cores. Swap in
your task, your policy and more episodes. A policy goes in as `tg.score` takes
a policy: `policy(obs) -> action`, or an object with `reset()` and
`step(memory, obs) -> (action, memory)` like `tg.make_reference(task)`.

### Check a learned critic against the oracle

A critic predicts the cost still to come from a state. `values_at` gives the
true value at a batch of states, with the value's standard error, so the critic's
error can be read against the oracle's own noise. Draw the states from your
policy's rollouts, and pass the policy's memory at each state: the value of a
state depends on what the policy carries (an integral, a filter), not only on
the plant.

```python
# doc: records -- builds a frozen reference
import jax
import numpy as np

import target_gym as tg
from target_gym import certified

task, scenario, t = "cstr", "normal", 300
policy = tg.make_reference(task)
env, _ = tg.make(task, scenario=scenario)
params = policy.params(scenario)


def visit(key):
    """The observation, state and policy memory before step t of one run."""
    obs, state = env.reset_env(key, params)

    def step(carry, k):
        obs, state, memory = carry
        action, memory = policy.step(memory, obs)
        obs, state, *_ = env.step_env(k, state, action, params)
        return (obs, state, memory), None

    keys = jax.random.split(jax.random.fold_in(key, 1), t)
    return jax.lax.scan(step, (obs, state, policy.reset()), keys)[0]


obs, states, memory = jax.vmap(visit)(jax.random.split(jax.random.PRNGKey(0), 32))
truth = certified.values_at(
    task, policy, states, obs, t, scenario, memory=memory, episodes=8
)
v = np.array([r.mean for r in truth])
noise = np.sqrt(np.mean([r.se**2 for r in truth]))

# The critic under test: here a stand-in, a linear fit on the observation,
# fitted on 16 states and checked on the other 16.
X = np.c_[np.asarray(obs), np.ones(len(v))]
w = np.linalg.lstsq(X[:16], v[:16], rcond=None)[0]
error = X[16:] @ w - v[16:]
print(f"critic error {np.sqrt(np.mean(error**2)):.5f}, oracle noise {noise:.5f}")
```

A critic that reads only the observation estimates the average value over the
states that observation allows, not the value of one simulator state. Compare
averages over many states, or give the critic the state.

### Compute ground-truth advantages

The advantage of an action is what taking the action, then following the
policy, saves over following the policy throughout: A(s, a) = Q(s, a) - V(s).
Q(s, a) is the step's cost plus the value where the step lands, averaged over
the step's noise. A `StateEvaluator` built once for the landing states
evaluates every candidate action without compiling again.

```python
# doc: records -- builds a frozen reference
import jax
import jax.numpy as jnp
import numpy as np

import target_gym as tg
from target_gym import certified
from target_gym.evaluation import scored_window
from target_gym.registry import get

task, scenario, n = "cstr", "normal", 32
policy = tg.make_reference(task)
env, _ = tg.make(task, scenario=scenario)
params = policy.params(scenario)
window = scored_window(get(task), int(params.max_steps_in_episode))
length = window.stop - window.start  # value's units: cost per step of the window

obs, state = env.reset_env(jax.random.PRNGKey(0), params)
action, after = policy.step(policy.reset(), obs)  # the move, and the policy's memory after the move
keys = jax.random.split(jax.random.PRNGKey(1), n)  # n draws of the step's noise
step = jax.vmap(env.step_env, in_axes=(0, None, None, None))
memory = jax.tree.map(lambda m: jnp.stack([m] * n), after)
landing = step(keys, state, action, params)
later = certified.StateEvaluator(
    task, policy, None, scenario, landing[1], landing[0], t_min=1, memory=memory,
    episodes=4,
)


def q(a):
    """Take ``a`` at step 0, then follow the policy."""
    obs1, state1, reward, *_ = step(keys, state, a, params)
    v1, _, _ = later(None, state1, obs1, 1, memory=memory)
    return float(np.mean(-np.asarray(reward) / length + v1))


v = certified.value_at(task, policy, state, obs, 0, scenario, episodes=16).mean
print(f"A(s, policy's move) = {q(action) - v:+.6f}")  # zero, up to noise
print(f"A(s, 10 % smaller move) = {q(0.9 * action) - v:+.6f}")
```

Step 0 lies inside cstr's scored window. Where a step falls outside the window,
the step's cost counts for nothing. On a task with an uncredited edge charge,
pass the store at the window's start as `start_value`.

### Compare two policies, paired

Two values estimated apart carry separate noise. Run both policies on the
same points and seeds instead, and the difference is measured episode by
episode: `paired` gives the difference with the difference's standard error.

```python
# doc: records -- builds a frozen reference
import target_gym as tg
from target_gym import certified

task, scenario = "cstr", "normal"
kw = dict(method="rqmc", episodes=64, seed=0)  # the same points and seeds for both
expert = certified.sample(task, tg.make_expert(task), scenario, **kw)
reference = certified.sample(task, tg.make_reference(task), scenario, **kw)
d = certified.paired(expert, reference)  # expert minus reference
lo, hi = d.interval(0.95)  # Student's t on d.df, the error's degrees of freedom
a, b = certified.estimate(expert), certified.estimate(reference)
print(f"expert {a.mean:.4f} +- {a.se:.4f}, reference {b.mean:.4f} +- {b.se:.4f}")
print(f"expert - reference = {d.mean:+.5f}, 95 % interval [{lo:+.5f}, {hi:+.5f}]")
```

`interval` uses Student's t on `d.df`: 7 degrees of freedom for an RQMC error,
since an RQMC error comes from 8 replicates, so about 2.36 standard errors. With 1.96 instead, a 95 % interval holds the truth
about 91 % of the time. With `method="mc"`, the error has one degree of freedom
fewer than the episodes, and 1.96 is right.

### Stop once the error is small enough

An `Evaluator` call with a new seed runs fresh, independent episodes, so calls
can be pooled until the error reaches a target. Each call costs the same and
compiles nothing.

```python
# doc: records -- builds a frozen reference
import numpy as np
from scipy import stats

import target_gym as tg
from target_gym import certified

policy = tg.make_reference("cstr")
ev = certified.Evaluator("cstr", policy, None, scenarios=["normal"], episodes=64)
means, ses, df = [], [], 0
for seed in range(50):
    v = ev(None, seed=seed)["design"]
    means.append(v.mean)
    ses.append(v.se)
    df += v.df  # independent calls: the calls' degrees of freedom add up
    mean, se = np.mean(means), np.sqrt(np.sum(np.square(ses))) / len(ses)
    if len(means) >= 2 and se <= 0.001 * abs(mean):  # 0.1 % of the value
        break
half = stats.t.ppf(0.975, df) * se
print(f"{mean:.5f} +- {half:.5f} (95 %) after {len(means)} calls of 64 episodes")
```

Stopping on an estimated error favours calls whose error came out small by
chance. Asking for at least two calls of 8 replicates each keeps
the selection effect small.

### Evaluate on hidden plants

A [hidden plant](transfer-track.md) is the task's plant with physics perturbed
within a catalogue. `gap` measures what moving from the design model to the
plant costs a policy, both runs on the same seeds, so the gap's error is far
smaller than either value's. An `Evaluator` with several plants gives every
plant's value and gap in one call.

```python
# doc: records -- builds a frozen reference
import target_gym as tg
from target_gym import certified, transfer

policy = tg.make_reference("cstr")
ids = transfer.list_plants("cstr", "dev", 1)[:3]
plants = [transfer.plant(i) for i in ids]
ev = certified.Evaluator(
    "cstr", policy, None, scenarios=["normal"], plants=plants, episodes=64
)
out = ev(None, seed=0)
print(f"design model {out['design'].mean:.4f}")
for i, p in zip(ids, out["plants"]):
    g = p["gap"]
    print(f"plant {i.index}: {p['value'].mean:.4f}, gap {g.mean:+.5f} +- {g.se:.5f}")
```

For a single plant and scenario, `certified.gap(task, policy, scenario, plant=plant)`
gives the same gap without building an evaluator.
