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
- `gap(task, reference, plant, scenario)` at the defaults of `gap`, on the first plant of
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
unstable_cstr, so the reference's error is 0 there too.

### The four claims

<!-- table:claims -->
<!-- /table -->

<!-- table:coverage -->
<!-- /table -->

- **H1, honest errors.** FILL_H1 The count of ratios outside the band is
  close to what chance alone gives at a 95 % band. Six of the eight ratios lie
  above the band, where the reported error is too small. Exploratory, not
  planned: the six high ratios fall on `rqmc` and `rqmc+anti`, on hvac,
  ph_neutralization, patrol's null policy and plane_sine. Fresh seeds on those
  tasks would tell whether the pattern is real.
- **Coverage.** The stated intervals hold the truth at the nominal rate once
  the multiplier is Student's t at the estimator's degrees of freedom. With
  1.96, an RQMC interval holds the truth about 91 % of the time, as Student's
  law with 7 degrees of freedom predicts. For a 95 % interval on an RQMC
  value, use `scipy.stats.t.ppf(0.975, 7) * se`, about 2.36 standard errors,
  as the usage examples below do.
- **H2, no bias.** FILL_H2 Exploratory reading, after the data: the plan's
  threshold of 3 suits a normal law, but an RQMC error has 7 degrees of
  freedom, and under Student's law 2 % of honest z-scores then lie beyond 3,
  about 2.4 of the 120 RQMC values checked. The two RQMC flags match that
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
<!-- /table -->

- **`value` compiles on every call.** A second identical call costs as much
  as the first, because `value` builds and compiles a call's programs each time.
  Compiling takes FILL_COMPILE of a call at 1 024 episodes. Episodes are cheap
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
<!-- /table -->

### Is the error bar honest?

The ratio of the observed spread of 16 replicate means to the root mean
square of the 16 reported errors, for the reference and then the null policy, per
estimator (95 % band: 0.64 to 1.40 for the RQMC estimators, 0.65 to 1.35 for
MC). The last column is the largest bias z-score of the task's estimators
against the truth. An empty cell is an estimator not measured on the task; n/a
is an error of 0.

<!-- table:honesty -->
<!-- /table -->

Exploratory, not planned: the ratio judges the errors on average, but a single
call's error scatters too. On most tasks the 16 reported errors of an
estimator scatter as much as a sample standard deviation with the estimator's
degrees of freedom (median ratio FILL_SPREAD, field `se_spread` in the data
file). Where costs are heavy-tailed, the errors scatter 2 to 9 times more: MC
on patrol's reference (9.2), RQMC on plane_sine's null policy (3.1) and on
cstr's reference (2.3). On cstr, the 16 RQMC errors at 256 episodes run from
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
<!-- /table -->

Exploratory: RQMC buys the most on smooth tasks, where a value moves
smoothly with the noise. On cstr, overhead_crane and plane_sine, RQMC reaches a
1 % error for under 1 % of MC's CPU seconds, and on
distillation the antithetic pairs cut RQMC's cost about 200 times more. Where
rare events or switching drive the value (battery, four_tank, wind_turbine,
plane_energy), RQMC gains a factor of 2 or less. `auto` picks the cheapest
estimator measured on most tasks; on plane3d_racetrack, `rqmc+anti` costs
about a quarter of `auto`'s `rqmc`.

### The value of a state

For the reference, then the null policy. Start: the z-score of the mean of
`values_at` over 64 reset states against the truth. Middle: the standard
deviation of the 32 per-state z-scores and the largest one, or "exact" with
the largest relative difference where neither side has noise left. Reset
memory: the median relative change of the value at the middle states when the
policy's reset memory replaces the policy's own memory.

<!-- table:state -->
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
from scipy import stats

import target_gym as tg
from target_gym import certified

task, scenario = "cstr", "normal"
kw = dict(method="rqmc", episodes=64, seed=0)  # the same points and seeds for both
expert = certified.sample(task, tg.make_expert(task), scenario, **kw)
reference = certified.sample(task, tg.make_reference(task), scenario, **kw)
d = certified.paired(expert, reference)  # expert minus reference
half = stats.t.ppf(0.975, 7) * d.se  # RQMC's 8 replicates: 7 degrees of freedom
a, b = certified.estimate(expert), certified.estimate(reference)
print(f"expert {a.mean:.4f} +- {a.se:.4f}, reference {b.mean:.4f} +- {b.se:.4f}")
print(f"expert - reference = {d.mean:+.5f} +- {half:.5f} (95 %)")
```

The interval uses Student's t with 7 degrees of freedom, because an RQMC error
comes from 8 replicates. With 1.96 instead, a 95 % interval holds the truth
about 91 % of the time. With `method="mc"`, the error has one degree of freedom
fewer than the episodes, and 1.96 is right.

### Stop once the error is small enough

An `Evaluator` call with a new seed runs fresh, independent episodes, so calls
can be pooled until the error reaches a target. Each call costs the same and
compiles nothing.

```python
# doc: records -- builds a frozen reference
import numpy as np

import target_gym as tg
from target_gym import certified

policy = tg.make_reference("cstr")
ev = certified.Evaluator("cstr", policy, None, scenarios=["normal"], episodes=64)
means, ses = [], []
for seed in range(50):
    v = ev(None, seed=seed)["design"]
    means.append(v.mean)
    ses.append(v.se)
    mean, se = np.mean(means), np.sqrt(np.sum(np.square(ses))) / len(ses)
    if len(means) >= 2 and se <= 0.001 * abs(mean):  # 0.1 % of the value
        break
print(f"{mean:.5f} +- {se:.5f} after {len(means)} calls of 64 episodes")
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

For a single plant and scenario, `certified.gap(task, policy, plant, scenario)`
gives the same gap without building an evaluator.
