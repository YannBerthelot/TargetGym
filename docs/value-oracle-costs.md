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

- A Linux server with an AMD EPYC 9454 48-core processor. Each task runs as
  one batch job on 2 CPU threads (one core and its SMT sibling), the setting of the earlier figures on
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

Measured on 2026-12-26, and on 2026-12-31 and 2027-01-02 for the tasks measured again, on an AMD EPYC 9454 48-core processor, each task
on 2 threads, with CPython 3.13.18 and JAX 0.6.2 on the CPU, on the `certified`
of commit 4d5e36e9; the data file's `code` field names the commit behind each row. The plan above ran unchanged
on the first version of `certified` on 2026-12-25. The second version changes
what the plan measures in three places: `auto` picks an estimator per scenario,
and wind_turbine's is now MC rather than a fixed seed set; `values_at` without
`memory` starts the policy afresh with `start()`; and on tasks that credit the
edge charge (plane, plane3d_racetrack, cement_kiln, ph_neutralization, the
reactor), a value in the window reads the stock of the state itself, as the
definition on [Certified values](certified-evaluation.md) does. The figures
below are the second version's. The later fixes to `certified` on
`int/amendment3` up to a3d620b0 (`episode_key`, `resample_noise`, the
Welch-Satterthwaite degrees of freedom) leave `value`, `Evaluator`,
`values_at` and `StateEvaluator` unchanged: a quick re-run of the bench on
cstr, hvac and ph_neutralization at both commits gave bit-identical estimates.
Sixteen tasks were measured again in full on 3fa78ba1 of `int/amendment3`, after the second version of the process, energy and aircraft tasks (PRs 436, 447 and 480) and of the transfer plants (commit d9680cec, PR 435). The other seven tasks (patrol, patrol_range_bearing, plane_energy, plane_sine, plane3d_circle, plane3d_figure8 and plane3d_heading) were measured in full on 0ccd5acd: int's 0c4a1dac, with the seven tasks' frozen references recorded again on the tasks' new plants and experts (PR 497). Times are wall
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
| H1 | 124 | 4 | four_tank null mc 1.42; plane_energy null rqmc 0.58; wind_turbine reference rqmc+anti 0.61; wind_turbine null rqmc 1.57 |
| H2 | 344 | 1 | four_tank null value rqmc 64 z=4.5 |
| H3 | 46 | 1 | plane_sine null sd=1.5400409970764937 max=2.791273012344837 |
| H4 | 46 | 0 | none |
<!-- /table -->

<!-- table:coverage -->
| Estimators | Intervals | Within 1.96 se | Within t se | Expected |
|---|---|---|---|---|
| mc | 656 | 94.2 % | 94.2 % | 95 %, 95 % |
| rqmc | 304 | 89.5 % | 94.1 % | 91 %, 95 % |
<!-- /table -->

- **H1, honest errors.** 4 of the 124 ratios lie outside the band, against
  about 6 expected from chance alone at a 95 % band: a count of 4 or more has
  a probability of 0.87. Two ratios lie above the band (four_tank's null
  policy under MC, wind_turbine's under RQMC), where the reported error is too
  small, and two below. On the first version, 8 of 124 lay outside, six of
  the eight above, all under `rqmc` or `rqmc+anti`. That exploratory lead was then
  tested on fresh seeds (5000 to 5063, 64 calls per row) by a test fixed
  before the test's data: hvac's and ph_neutralization's references under
  `rqmc+anti` and patrol's null policy under `rqmc` gave ratios of 1.02,
  1.09 and 1.03, inside the Bonferroni band 0.78 to 1.24. The pattern did
  not reproduce, and none of the three lies outside the band here.
- **Coverage.** The stated intervals hold the truth at the nominal rate once
  the multiplier is Student's t at the estimator's degrees of freedom. With
  1.96, an RQMC interval holds the truth about 91 % of the time, as Student's
  law with 7 degrees of freedom predicts. For a 95 % interval on an RQMC
  value, use `v.interval(0.95)`: the interval takes Student's t on the
  error's degrees of freedom `v.df`, about 2.36 standard errors for RQMC, as the
  usage examples below show.
- **H2, no bias.** 1 of the 344 checks against the truth lies beyond 3: the
  RQMC value of four_tank's null policy at 64 episodes, 8 points per net, at
  z = 4.5 (5.5 % above the truth). The same calls at 256 and 1 024 episodes
  lie within 1.3. On the tasks' earlier versions, plane3d_heading's null policy
  was flagged the same way, at 4.7. Exploratory
  reading, after the data: an RQMC error has 7 degrees of freedom, so 2 % of
  honest z-scores lie beyond 3, but only 0.3 % beyond 4.5, about 0.3 of the
  120 single RQMC values checked. On the first version, the two RQMC flags also fell at
  64 episodes (four_tank's reference at 3.5, plane_energy's at 3.4). A test
  fixed before the test's data then ran 64 fresh seeds (5000 to 5063) per task at 64
  episodes, with the same seeds at 256 episodes as a control, and counted the
  calls beyond Student's t at 7 degrees of freedom. At 64 episodes, 4 of 64
  calls on four_tank and 5 of 64 on plane3d_heading lay beyond, against about
  3.2 expected (probabilities 0.40 and 0.22), and no call passed the
  Bonferroni threshold of 6.3. The lead did not reproduce: RQMC's error at 8
  points per net held on both tasks.
- **H3 and H4.** `values_at` agrees with the runs on from each state, in the
  middle of the window, and the mean of `values_at` over reset states agrees with `value`, on
  every task and both policies.

### Time

`value` at method `auto`, in a fresh process: a first call at 64 episodes, a
first call at 1 024 episodes (the default; 256 on the plane3d tasks), the
seconds of the 1 024-episode call spent compiling, the call's CPU seconds over
both threads, and a second call of the same size on another seed in the same
process.

<!-- table:value-time -->
| Task | Method | 64 episodes | 1 024 episodes | Compiling | CPU | Again | Episodes |
|---|---|---|---|---|---|---|---|
| battery | mc | 6.6 | 13 | 5.8 | 23 | 13 | 1024 |
| boiler_drum | mc | 9.1 | 10 | 8.7 | 15 | 9.2 | 1024 |
| cement_kiln | mc | 6.2 | 8.2 | 5.5 | 13 | 8.1 | 1024 |
| compressor_surge | rqmc+anti | 127 | 144 | 120 | 188 | 144 | 1024 |
| cstr | rqmc | 4.7 | 4.4 | 3.1 | 6.7 | 4.2 | 1024 |
| distillation | rqmc+anti | 17 | 41 | 13 | 73 | 42 | 1024 |
| four_tank | rqmc | 5.0 | 5.8 | 3.0 | 9.6 | 5.7 | 1024 |
| glass_furnace | mc | 30 | 118 | 24 | 213 | 120 | 1024 |
| hvac | rqmc+kl | 21 | 17 | 5.8 | 20 | 17 | 1024 |
| overhead_crane | rqmc | 7.5 | 10 | 5.2 | 15 | 10 | 1024 |
| patrol | rqmc | 77 | 82 | 56 | 106 | 81 | 1024 |
| patrol_range_bearing | rqmc | 75 | 79 | 53 | 102 | 77 | 1024 |
| ph_neutralization | rqmc+anti | 14 | 19 | 11 | 28 | 19 | 1024 |
| plane | rqmc | 37 | 70 | 25 | 105 | 70 | 1024 |
| plane3d_circle | rqmc | 38 | 37 | 27 | 48 | 36 | 256 |
| plane3d_figure8 | rqmc | 40 | 43 | 28 | 56 | 42 | 256 |
| plane3d_heading | rqmc | 37 | 38 | 27 | 49 | 36 | 256 |
| plane3d_racetrack | rqmc | 45 | 46 | 32 | 61 | 46 | 256 |
| plane_energy | rqmc+anti | 87 | 158 | 73 | 237 | 161 | 1024 |
| plane_sine | rqmc | 33 | 40 | 23 | 56 | 41 | 1024 |
| reactor | rqmc | 20 | 93 | 11 | 175 | 94 | 1024 |
| unstable_cstr | mc | 2.1 | 3.0 | 1.8 | 4.6 | 2.8 | 1024 |
| wind_turbine | mc | 17 | 29 | 15 | 46 | 28 | 1024 |
<!-- /table -->

- **`value` compiles on every call.** A second call on another seed costs as
  much as the first, because `value` builds and compiles a call's programs each time.
  Compiling takes 12 % (reactor) to 87 % (boiler_drum) of a
  call at 1 024 episodes, and half or more on 17 of the 23 tasks. Episodes are cheap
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
| battery | 88 | 39 | 15 | 21 | 3.7 | 103 |
| boiler_drum | 50 | 46 | 1.1 | 15 | 3.3 | 0.99 |
| cement_kiln | 9.0 | 5.4 | 0.60 | 19 | 3.8 | 57 |
| compressor_surge | 291 | 200 | 26 | 334 | 12 | 220 |
| cstr | 22 | 16 | 1.00 | 13 | 3.0 | 13 |
| distillation | 71 | 22 | 11 | 84 | 1.5 | 2.4 |
| four_tank | 7.7 | 3.2 | 0.55 | 12 | 1.5 | 1.6 |
| glass_furnace | 531 | 121 | 108 | 204 | 19 | 2 881 |
| hvac | 55 | 48 | 1.4 | 44 | 3.5 | 16 |
| overhead_crane | 32 | 17 | 2.1 | 25 | 6.1 | 146 |
| patrol | 82 | 74 | 2.1 | 202 | 20 | 171 |
| patrol_range_bearing | 80 | 70 | 2.1 | 196 | 19 | 160 |
| ph_neutralization | 47 | 26 | 5.2 | 51 | 3.6 | 91 |
| plane | 1 064 | 600 | 124 | 166 | 11 | 1 383 |
| plane3d_circle | 50 | 35 | 3.1 | 114 | 12 | 487 |
| plane3d_figure8 | 72 | 34 | 7.9 | 165 | 13 | 1 064 |
| plane3d_heading | 239 | 176 | 16 | 117 | 13 | 513 |
| plane3d_racetrack | 839 | 564 | 75 | 170 | 17 | 1 047 |
| plane_energy | 157 | 79 | 19 | 368 | 9.0 | 1 330 |
| plane_sine | 42 | 31 | 2.2 | 100 | 9.7 | 363 |
| reactor | 350 | 49 | 182 | 162 | 9.5 | 99 |
| unstable_cstr | 15 | 7.7 | 1.2 | 72 | 0.85 | 0.38 |
| wind_turbine | 177 | 98 | 24 | 49 | 15 | 406 |
<!-- /table -->

A suite value takes 7.7 s (four_tank) to 20 minutes (plane), and an
`Evaluator` build 3.2 s (four_tank) to 11 minutes (plane). A
`StateEvaluator` costs 0.99 ms (boiler_drum) to 2.9 s (glass_furnace) per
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
| battery | mc | 1.2, 1.1 | 0.93, 0.97 | 0.76, 0.89 |  | 0.59 |
| boiler_drum | mc | n/a, 0.95 | n/a, 1.2 | n/a, 1.2 |  | 1.6 |
| cement_kiln | mc | 0.86, 0.91 | not run, not run | not run, not run |  | 0.87 |
| compressor_surge | rqmc+anti | 1.1, 1.1 | 1.2, 1.1 | 0.79, 0.78 |  | 0.73 |
| cstr | rqmc | 0.93, 0.81 | 0.88, 0.72 | 0.88, 0.72 |  | 1.1 |
| distillation | rqmc+anti | 0.77, n/a | 1.2, n/a | 0.99, n/a |  | 1.3 |
| four_tank | rqmc | 1.2, 1.4 | 1.1, 1.0 | 1.1, 1.0 |  | 1.3 |
| glass_furnace | mc | 0.84, 1.0 | 1.1, 0.89 | 1.1, 1.1 |  | 2.8 |
| hvac | rqmc+kl | 0.85, 1.2 | 1.1, 0.92 | 0.76, 0.98 | 1.1, 0.94 | 1.8 |
| overhead_crane | rqmc | 0.87, n/a | 1.2, n/a | 0.86, n/a |  | 1.2 |
| patrol | rqmc | 1.1, 0.84 | 1.1, 0.84 | 0.89, 0.85 |  | 0.45 |
| patrol_range_bearing | rqmc | 1.1, 0.85 | 1.0, 1.1 | 1.0, 1.1 |  | 1.5 |
| ph_neutralization | rqmc+anti | 0.79, 0.91 | 1.2, 1.1 | 0.78, 1.2 |  | 2.2 |
| plane | rqmc | 0.73, 0.98 | 0.78, 0.84 | 0.85, 1.1 |  | 1.5 |
| plane3d_circle | rqmc | 0.76, 0.67 | 0.87, 0.82 | 0.90, 0.76 |  | 1.3 |
| plane3d_figure8 | rqmc | 0.90, 1.1 | 0.75, 1.0 | 0.76, 1.1 |  | 0.86 |
| plane3d_heading | rqmc | 0.74, 1.1 | 1.3, 1.1 | 1.4, 1.1 |  | 1.2 |
| plane3d_racetrack | rqmc | 0.78, 0.72 | 0.97, 1.1 | 0.91, 1.1 |  | 1.1 |
| plane_energy | rqmc+anti | 0.91, 1.1 | 0.78, 0.58 | 0.97, 0.67 |  | 1.4 |
| plane_sine | rqmc | 1.1, 0.76 | 1.2, 0.83 | 0.76, 0.82 |  | 1.4 |
| reactor | rqmc | 1.0, 1.1 | 0.67, 0.96 | 0.84, 1.1 |  | 1.1 |
| unstable_cstr | mc | n/a, 0.98 | n/a, 1.0 | n/a, 1.0 |  | 0.76 |
| wind_turbine | mc | 0.97, 1.2 | 0.69, 1.6 | 0.61, 0.73 |  | 0.86 |
<!-- /table -->

Exploratory, not planned: the ratio judges the errors on average, but a single
call's error scatters too. On most tasks the 16 reported errors of an
estimator scatter as much as a sample standard deviation with the estimator's
degrees of freedom (median ratio 1.04 over 124 estimators, field `se_spread`
in the data file). Where costs are heavy-tailed, the errors scatter 2 to 12
times more: MC on cement_kiln's null policy (11.7), patrol's reference (9.2)
and glass_furnace's reference (4.5), RQMC on cstr's reference (2.1) and
plane_sine's null policy (1.8). On cstr, the 16 RQMC errors at 256 episodes
run from 3e-5 to 3e-4 around an honest average. On such a task one call's error can be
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
| battery | 0.0003640 | 13 | 9.5 | 7.9 |  | -0.56 |
| boiler_drum | 0 | n/a | n/a | n/a |  | n/a |
| cement_kiln | 15.54 | 0.17 | not run | not run |  | -0.52 |
| compressor_surge | 0.8500 | 98 | 5.1 | 0.44 |  | -0.96 |
| cstr | 0.2787 | 0.27 | 0.0013 | 0.0026 |  | -2.1 |
| distillation | 3.800 | 0.00011 | 0.00010 | 0.000000049 |  | -0.45 |
| four_tank | 94.91 | 2.8 | 0.84 | 1.7 |  | -0.38 |
| glass_furnace | 62.64 | 0.96 | 0.82 | 1.0 |  | -0.59 |
| hvac | 0.009004 | 0.24 | 0.24 | 0.036 | 0.036 | -0.75 |
| overhead_crane | 0.0001582 | 0.61 | 0.00098 | 0.0015 |  | -0.96 |
| patrol | 2.266 | 77 | 22 | 44 |  | -0.52 |
| patrol_range_bearing | 1 675 | 0.00023 | 0.0046 | 0.0031 |  | -0.51 |
| ph_neutralization | 0.06971 | 0.052 | 0.043 | 0.0038 |  | -0.37 |
| plane | 1.005 | 0.12 | 0.00060 | 0.00048 |  | -0.82 |
| plane3d_circle | 0.8111 | 31 | 3.6 | 8.6 |  | -0.51 |
| plane3d_figure8 | 0.2494 | 25 | 13 | 30 |  | -0.60 |
| plane3d_heading | 1.025 | 0.021 | 0.0061 | 0.013 |  | -0.55 |
| plane3d_racetrack | 0.6562 | 0.10 | 0.0048 | 0.0012 |  | -0.62 |
| plane_energy | 0.002417 | 13 | 13 | 3.6 |  | -0.73 |
| plane_sine | 2.271 | 2.3 | 1.3 | 0.38 |  | -0.30 |
| reactor | 0.02914 | 1 318 | 26 | 69 |  | -0.91 |
| unstable_cstr | 0 | n/a | n/a | n/a |  | n/a |
| wind_turbine | 0.00005377 | 39 | 34 | 40 |  | -0.32 |
<!-- /table -->

Exploratory: RQMC buys the most on smooth tasks, where a value moves
smoothly with the noise. On cstr and overhead_crane, RQMC reaches a
1 % error for under 1 % of MC's CPU seconds (on reactor, about 2 %), and on
distillation the antithetic pairs cut RQMC's cost about 2 000 times more.
Where rare events or switching drive the value (battery, four_tank,
wind_turbine, plane_energy, plane_sine), RQMC gains a factor of 4 or less. `auto` picks
the cheapest estimator measured on 14 of the 21 tasks whose value is not 0 (on
cement_kiln, MC alone was measured). On glass_furnace, plane and
wind_turbine another estimator saves 20 % or less. On battery, `rqmc+anti`
saves 40 % over `auto`'s MC, and on plane3d_racetrack, `rqmc+anti` costs
about a quarter of `auto`'s `rqmc`, on plane_sine about 30 %, and on
patrol_range_bearing plain MC costs about a twentieth.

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
| cement_kiln | -0.70 / 0.56 | 0.93, 2.9 / 0.97, 2.1 | 0.042 / 0 |
| compressor_surge | 0.60 / -0.17 | 1.0, 2.1 / 0.85, 1.8 | 0.0000080 / 0 |
| cstr | -1.0 / -0.48 | exact, 0.00000017 rel. / exact, 0.000000098 rel. | 0.0013 / 0 |
| distillation | -0.98 / exact, 0.0000043 rel. | exact, 0.000000050 rel. / exact, 0.0000000040 rel. | 0.014 / 0 |
| four_tank | 0.60 / 0.38 | exact, 0.000000059 rel. / exact, 0.000000052 rel. | 0.098 / 0 |
| glass_furnace | 0.69 / 0.27 | 1.1, 2.5 / 0.84, 2.2 | 0.015 / 0 |
| hvac | -0.70 / -1.1 | 0.97, 2.4 / 0.96, 2.9 | 0.00096 / 0 |
| overhead_crane | 0.18 / exact, 0.000011 rel. | exact, 0 rel. / exact, 0.0000000077 rel. | 0 / 0 |
| patrol | -1.5 / 1.3 | 0.94, 2.0 / 1.2, 2.6 | 0.42 / 0 |
| patrol_range_bearing | -1.0 / -0.035 | 0.84, 2.0 / 1.1, 2.2 | 0.37 / 0 |
| ph_neutralization | -1.0 / -0.46 | 1.0, 2.1 / 1.1, 2.8 | 0.0012 / 0 |
| plane | -1.3 / -0.24 | 0.98, 2.9 / 1.0, 2.8 | 0.0000042 / 0 |
| plane3d_circle | 1.1 / 1.6 | 0.79, 1.8 / 1.2, 2.9 | 0.13 / 0 |
| plane3d_figure8 | 1.9 / -0.43 | 1.2, 3.5 / 0.98, 2.8 | 8.3 / 0 |
| plane3d_heading | 1.4 / 0.61 | 0.82, 2.1 / 0.82, 2.0 | 0.000011 / 0 |
| plane3d_racetrack | 1.3 / 0.96 | 0.84, 2.1 / 1.0, 2.6 | 0.000024 / 0 |
| plane_energy | 0.36 / -1.5 | 0.86, 1.7 / 1.1, 2.5 | 0.0015 / 0 |
| plane_sine | -0.73 / 1.5 | 0.76, 1.3 / 1.5, 2.8 | 0.16 / 0 |
| reactor | 0.91 / -0.85 | exact, 0.00000015 rel. / exact, 0.000000070 rel. | 0.012 / 0 |
| unstable_cstr | exact, 0 rel. / 0.82 | exact, 0 rel. / exact, 0.000000062 rel. | 0 / 0 |
| wind_turbine | 0.80 / 1.1 | 1.1, 2.0 / 1.1, 2.7 | 0.011 / 0 |
<!-- /table -->

A value at a state belongs to a policy and the policy's memory, not to the
plant alone. Leaving `memory` out of `values_at` starts the policy afresh with
`start()` and asks for the value of a policy restarted at the state.
For a policy whose memory steers the plant, that value differs: the median
state's value moves by 8 times on plane3d_figure8, where the reference's
integrators hold the aircraft on the track, and by 13 % on plane3d_circle and
16 % on plane_sine. For an integral that only trims a steady offset, the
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
| battery | dev 0 level 1 | 0.00000824 +- 0.00000072 | 0.80 | 14 |
| boiler_drum | dev 0 level 1 | 0.00000509 +- 0.00000013 | 1.0 | 1.0 |
| cement_kiln | dev 0 level 1 | 3.72 +- 0.045 | 1.2 | 1.6 |
| compressor_surge | dev 0 level 1 | 0.00693 +- 0.0000058 | 1.0 | 6 093 |
| cstr | dev 0 level 1 | 0.00886 +- 0.000012 | 0.88 | 13 |
| distillation | dev 0 level 1 | 0.0366 +- 0.00000012 | 0.96 | 77 |
| four_tank | dev 0 level 1 | -1.37 +- 0.025 | 0.94 | 180 |
| glass_furnace | dev 0 level 1 | 0.0168 +- 0.0011 | 0.83 | 1 232 |
| hvac | dev 0 level 1 | 0.000359 +- 0.00000072 | 1.3 | 104 |
| overhead_crane | dev 0 level 1 | 0.000000584 +- 0.0000000080 | 1.1 | 7.5 |
| patrol | dev 0 level 1 | 0.0601 +- 0.0012 | 0.98 | 235 |
| patrol_range_bearing | dev 0 level 1 | 0.690 +- 0.018 | 1.1 | 6.4 |
| ph_neutralization | dev 0 level 1 | -0.000293 +- 0.00000048 | 1.2 | 281 |
| plane | dev 0 level 1 | -0.00107 +- 0.00000021 | 0.92 | 11 249 |
| plane3d_circle | dev 0 level 1 | 0.0233 +- 0.00017 | 1.2 | 255 |
| plane3d_figure8 | dev 0 level 1 | 0.194 +- 0.00055 | 1.2 | 4.7 |
| plane3d_heading | dev 0 level 1 | 0.00259 +- 0.00000063 | 0.96 | 44 149 |
| plane3d_racetrack | dev 0 level 1 | 0.00180 +- 0.0000046 | 0.97 | 111 |
| plane_energy | dev 0 level 1 | 0.0000904 +- 0.0000028 | 1.0 | 1.6 |
| plane_sine | dev 0 level 1 | 1.14 +- 0.0034 | 1.0 | 1.1 |
| reactor | dev 0 level 1 | 0.000712 +- 0.0000025 | 1.3 | 602 |
| unstable_cstr | dev 0 level 1 | 0.116 +- 0.00030 | 0.90 | 1.0 |
| wind_turbine | dev 0 level 1 | -0.000000902 +- 0.000000013 | 0.99 | 1 334 |
<!-- /table -->

Pairing pays on nearly every task, over forty thousand times on
plane3d_heading. Against the first version of the plants, the gap moved by far
more than the gap's error on overhead_crane (from exactly 0, where the old plant
changed no episode of the reference), unstable_cstr, plane_energy, plane_sine
and the four plane3d tasks; plane_sine's gap even changed sign, on the
tasks' earlier versions. The plants'
second version alone moves those gaps: on plane_sine and plane3d_heading, in the tasks' earlier versions, the
code of the first table with only the `transfer` package taken from d9680cec
gives the new gaps to every printed digit, and with that package taken from the
commit before d9680cec gives the old ones. The tasks' second version moves the
gaps of distillation (0.03657 to 0.03661), hvac (0.000341 to 0.000361) and plane
(-0.001079 to -0.001068), each by more than nine times the gap's error. The
new versions of the seven patrol and aircraft tasks move the gaps of
plane_sine (-4.10 to 1.15), plane_energy (0.00017 to 0.00010), plane3d_circle
(0.153 to 0.024) and plane3d_figure8 (0.199 to 0.194); the gaps of the two
patrol tasks move by less than one standard error.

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
since an RQMC error comes from 8 replicates, so about 2.36 standard errors. The example's setting, RQMC at 64 episodes (8
points per net), was tested on fresh seeds on four_tank and plane3d_heading:
4 and 5 of 64 calls lay outside the t interval, close to the 3.2 expected.
With 1.96 instead, a 95 % interval holds the truth about 91 % of the time (the
coverage table, from calls of 256 episodes). With `method="mc"`, the error has one degree of freedom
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
for seed in range(60):
    v = ev(None, seed=seed)["design"]
    means.append(v.mean)
    ses.append(v.se)
    df += v.df  # independent calls: the calls' degrees of freedom add up
    mean, se = np.mean(means), np.sqrt(np.sum(np.square(ses))) / len(ses)
    if len(means) >= 30 and se <= 0.001 * abs(mean):  # 0.1 % of the value
        break
half = stats.t.ppf(0.975, df) * se
print(f"{mean:.5f} +- {half:.5f} (95 %) after {len(means)} calls of 64 episodes")
# At least 30 calls: an exploratory guard measured on cstr only (see below).
```

Stopping on an estimated error favours calls whose error came out small by
chance. How large that selection effect is has not been measured here and is
an open question.

The example waits for at least 30 calls before stopping. The pooled degrees of
freedom, 7 per call, assume that each call's error scatters as 7 degrees of
freedom imply. On cstr the RQMC errors scatter about 2.1 times more (the
`se_spread` above), a scatter worth about 1.6 degrees of freedom per call.
After two calls, the multiplier on the nominal 14 degrees of freedom is 2.14,
where about 3.05 is right, so an interval stopped after two calls would be
about 30 % too narrow. The gap shrinks as calls add up: about 7 % at 8 calls,
3 % at 20 and 2 % at 30. A minimum of 30 calls keeps the interval within 2 %
of the right width. That guard is exploratory and measured on cstr only, from
calls of 256 episodes. On another task, check the errors' scatter (`se_spread`
in the data file) before lowering the minimum.

At 64 episodes, the size the example uses, the cstr errors scatter less. In 240
calls on seeds 1000 to 1239, the errors scatter 1.15 times what 7 degrees of
freedom imply (about 5.4 degrees of freedom per call), the means scatter 0.99
times the reported errors, and the t interval on 7 degrees of freedom covers
the mean of the 240 calls 95.4 % of the time. An interval stopped after two
such calls would be about 3 % too narrow, and under 1 % from 8 calls on, so at
64 episodes the 30-call guard is conservative. This 64-episode figure is
exploratory: the run was made after the guard was chosen, on one task, and no
fresh seeds have confirmed the figure yet.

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
