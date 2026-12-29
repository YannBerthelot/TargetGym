# Certified values

`tg.score` compares your policy with the reference on ten fixed seeds per
scenario. That result is cheap, but it is an estimate:
ten seeds say little about what the policy costs on average.
`target_gym.certified` gives that average, the policy's **value**, with a
standard error, to whatever precision you pay for. Use it to:

- check a learned critic, a value estimate or an off-policy evaluation against
  ground truth;
- compare two policies whose gap is smaller than ten seeds can resolve;
- measure the sim-to-real gap on [hidden plants](transfer-track.md).

[Value oracles: cost and precision](value-oracle-costs.md) measures how long
each entry point takes on every task, checks that its error bar holds, and
shows recipes: checking a critic, ground-truth advantages, a paired comparison
of two policies, stopping once the error is small enough, and hidden plants.

## The value of a policy

```python
# doc: records -- builds a frozen reference
import target_gym as tg
from target_gym import certified

ref = tg.make_reference("cstr")
v = certified.value("cstr", ref, "normal", episodes=16, method="mc")
print(f"{v.mean:.4f} +- {v.se:.4f} over {v.episodes} episodes ({v.method})")
```

`value(task, policy, scenario)` is the expected cost per step that `tg.score`
reads on one seed: the scenario at the reference's parameters, read over the
task's scored window with its edge charge, and the reactor on its 7-day runs.
Leave out `scenario` for the whole suite, the scenarios weighted by their share
of operating time. `v.scenarios` then holds each scenario's own value. Lower is
better, as for `J` everywhere in TargetGym.

The policy takes the forms `tg.score` takes, `policy(obs) -> action` or the
experts' `reset` and `step`, and it runs compiled, every episode at once.

**Stochastic policies.** A policy's `reset` takes no key, so a policy that
draws action noise (as a SAC actor samples a Gaussian) from a key fixed
at the reset repeats one noise path in every episode, and the error then
leaves the action noise out. Take the key in the policy's `start` instead,
from `certified.episode_key(state)`: the key follows the episode's reset state
(the state's `sensor_key` behind a tag kept for policies on every task but
the reactor's stream, so the action noise is apart from every reading's noise; a
hash of the reset state on the reactor's stream), so the episodes draw
independent noise and the same `seed` reruns the same noise. From one state,
as in `value_at`, every run shares that state's key: pass
`resample_noise=True` to give each run a sensor key of the run's own; a
policy started afresh then runs the policy's `start` on that run's state, so
the action noise differs between the runs too.

```python
# doc: skip -- a sketch of the pattern
import jax
from target_gym import certified

def reset(theta):
    return jax.random.PRNGKey(0), 0                  # replaced at the start

def start(theta, memory, state):
    return certified.episode_key(state), 0           # the episode's own key

def step(theta, memory, obs):
    key, k = memory
    mean, log_std = actor(theta, obs)                # your actor
    noise = jax.random.normal(jax.random.fold_in(key, k), mean.shape)
    return mean + jax.numpy.exp(log_std) * noise, (key, k + 1)

policy = certified.Policy(step, reset, start)
```

A policy that runs on the host also works, such as an MPC solved in SciPy or one
that keeps Python state or reads the simulator's state (`tg.FullState`). A
policy counts as a host policy when it has a `reset()` of its own, is a
`tg.FullState`, or when you pass `jit=False`, as `tg.score` takes it: a plain
`policy(obs)` written in NumPy or SciPy cannot be traced, so give it
`jit=False`. A host policy runs one episode at a time, as `tg.score` runs it,
so it is much slower. It takes `method="mc"` or `"seed_set"` only, because the
other methods script the draws inside a compiled rollout. Under `"auto"` it
gets `"mc"`, since no task's `auto` method is a seed set (wind_turbine's moved
to `"mc"` on 2026-12-25). `gap` runs it
on the plant and on the design model with the same seeds, so its gap is
paired as for any policy.

`seeds=` runs `"mc"` on exactly those seeds, under `"auto"` too; any other
method refuses them rather than dropping them. A plant is a `certified.Plant`
or a `PlantId` from `transfer.list_plants`.

`value` compiles new programs on each call, so a repeat call pays the
compile again. For repeated queries, build an `Evaluator` once (below): an
`Evaluator` compiles when built, and each call of an `Evaluator` takes new
weights and seeds as data.

## Probing during training

`value` builds its programs on each call. For a metric logged during training,
or a target queried often, build a `certified.Evaluator` once:

```python
# doc: skip -- compiles a full-length program, about 10 s on cstr
import jax.numpy as jnp
from target_gym import certified

def step(theta, memory, obs):          # your policy, its weights as data
    return jnp.tanh(theta["w"] @ obs + theta["b"]), memory

policy = certified.Policy(step, reset=lambda theta: jnp.zeros(()))
theta = {"w": jnp.zeros((2, 5)), "b": jnp.zeros(2)}
ev = certified.Evaluator("cstr", policy, theta, episodes=64)   # compiles here
for update in range(1000):
    ...                                                       # train
    if update % 50 == 0:
        out = ev(theta, seed=0)                               # compiles nothing
        print(out["design"].mean, out["design"].se)
```

Everything is compiled when the evaluator is built. A call takes new weights,
a new seed or, with `plants=`, as many other plants of the same split as it
was built with, all as data, so it compiles nothing, and it leaves your own
compiled functions in their caches. Plants of another split are refused: build
an evaluator per split. Costs add up inside the loop, so no
step is stored. Three ways to keep a probe small:

- **The same seed every time.** Each call then reuses the same points and
  keys, so two checkpoints are compared on common random numbers. Their
  difference is far more precise than either value, even with few episodes.
  The pairing holds between calls of evaluators, not with `value`: under MC
  `value` and an evaluator draw the episodes on different keys, so the
  same `seed` gives other episodes on the two paths, and a difference across
  the two paths carries the unpaired error.
- **One call for many members.** `population=P` runs P sets of weights (a
  population, several seeds, several checkpoints) in one call.
- **Fewer scenarios or episodes.** `scenarios=["baseload"]` holds 89 % of the
  reactor's weight; the design value is then reweighted over the scenarios you
  choose.

`plants=` adds hidden plants ([Transfer track](transfer-track.md)): each call
then also gives each plant's value and its gap to the design model. A fixed
controller such as `tg.make_reference(task)` goes in as is, with `theta=None`,
and a mapping gives each scenario its own policy. The evaluator draws fresh
episodes, so the evaluator refuses `"seed_set"`; `value(..., method="seed_set")`
runs the seed set.

[Value oracle costs](value-oracle-costs.md) gives, on every task, the time to
build an evaluator, the time of each call, and the episodes each method needs
for a given precision.

## The value of a state

`value` is the value of a task's starting conditions. A learned critic is
usually checked on states met along the way, so `value_at` gives V at any state
you hand it:

```python
# doc: records -- builds a frozen reference
import jax
import target_gym as tg
from target_gym import certified

ref = tg.make_reference("cstr")
env, params = tg.make("cstr", scenario="normal")
obs, state = env.reset_env(jax.random.PRNGKey(0), ref.params("normal"))
v = certified.value_at("cstr", ref, state, obs, 0, "normal", episodes=4)
print(f"V(s) = {v.mean:.4f} +- {v.se:.4f}")
```

`value_at(task, policy, state, obs, t, scenario)` is the expected remaining
cost from `state`, seen as `obs`, before step `t`, to the end of the scored
window, plus what is left of the edge charge, in `value`'s units. With the
window `[a, b)` and `N = b - a` (`certified.window(task, scenario)` gives
`(a, b, T)`), `c_k` the cost of step `k` and `s_k` the state before it:

```text
V_t(s) = E[ sum of c_k for k from max(t, a) to b - 1  +  C_t ] / N,   given s_t = s
C_t    = stock(s_a) - stock(s_b)       for t <= a (credited), else its positive part
       = stock(s_t) - stock(s_b)       for a < t < b, where the charge is credited
       = max(S - stock(s_b), 0)        for a < t < b, where it is not (S: start_value)
       = 0                             for t >= b
```

The store is read after step `b - 1`, so hvac's two tail days after its
window change neither the cost nor the charge. Averaged over reset states at
`t = 0`, `V` is `value`. `values_at` takes a batch of states with a leading
axis, each with its own `t` if you like, and runs them in one compiled
program, which is how to check a critic on thousands of states. Both run the
policy compiled; a host policy is refused here. Each call compiles its
program: for repeated queries build a `certified.StateEvaluator` once (same
arguments, plus the weights' shape and a smallest `t_min`), whose calls take
new weights, states and seeds as data. One call draws at most 100 000 runs
(states times episodes); split a larger batch over `seed=0, 1, ...`.

**Which memory.** Pass the policy's own carry at `t` as `memory=` to get the
value of the policy run up to `t`. Without `memory=`, the policy starts afresh
at the state (the policy's `reset`, then the policy's `start` on the state, as
at an episode's start): the value of handing the plant over to a restarted
controller. The two agree only where the policy's memory at `t` does not
change what the policy does next, so pass `memory=` whenever the policy keeps
state (an integrator, a filter, a plan).

**What a critic estimates.** `V_t(s)` is undiscounted, over a finite window,
and indexed by time, and no observation shows `t`. No standard critic
estimates `V_t(s)` as such:

- An average-cost critic (APO and kin) estimates a differential value
  `h_t(s) = (b - a) V_t(s) - (b - clip(t, a, b)) rho`, with `rho` the policy's
  `value`, up to a constant: `certified.differential(task, scenario, v, t,
  rho)` computes `h`. Compare `h` with the critic on states of one `t`, after
  removing each side's mean. The constant is the same for every state only
  where what remains of the window, `b - t` steps, is much longer than the
  time the plant under the policy takes to forget the state (its mixing
  time). Nearer the window's end, `h` still depends on `t`, so compare states
  of one `t` only. Compare from the window's start on (`t >= a`): before the window, a
  critic trained on the reward also counts the unscored steps up to `a`, and
  `V_t` leaves those steps out, so `differential` warns there.
- A discounted critic on per-step costs, with `gamma` near 1, holds
  `rho / (1 - gamma) + h(s)` to first order, so only differences between
  states compare: `V_gamma(s1) - V_gamma(s2)` against `h_t(s1) - h_t(s2)`,
  states of one `t`, while `1 / (1 - gamma)` steps (100 at 0.99) lie well
  inside what remains of the window. A critic trained on rewards (minus the
  cost), normalised, or on the measured reward, differs by sign and scale:
  compare by rank or by an affine fit across states.

**The edge charge.** `V_t` includes the edge charge `C_t`, which the reward
does not carry, so a critic trained on the reward cannot learn the charge,
and two states' charges differ by `stock(s1) - stock(s2)`. Six tasks carry a
charge: hvac, the reactor, plane, plane3d_racetrack, cement_kiln and
ph_neutralization (each task's `evaluation`, and for the reactor the reactor's scoring
protocol). On those six, pass `charge=False` to `value_at`, `values_at` or
`StateEvaluator` before comparing with a critic: the value is then the
remaining scored cost alone. On the other tasks, cstr included, both
settings give the same value.

`value_at` takes no `gamma`: what a discounted critic learns also depends on
the training wrapper's reward scale, normalisation and truncation, none of
which `certified` can know, so the comparison goes through `h`. The example draws
states from the policy's own runs at one step `t`, keeps the policy's memory
there, and fits a critic's predictions to `h`:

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


obs, states, memory = jax.vmap(visit)(jax.random.split(jax.random.PRNGKey(0), 16))
v = certified.values_at(task, policy, states, obs, t, scenario, memory=memory,
                        episodes=8)  # fmt: skip
rho = certified.value(task, policy, scenario, episodes=64).mean
h = np.array([certified.differential(task, scenario, x.mean, t, rho) for x in v])

# Your critic's predictions on obs: here a stand-in. An average-cost critic
# compares with h after removing each side's mean; a discounted, normalised
# or reward-trained one through an affine fit, critic = c0 + c1 h.
critic = np.random.default_rng(0).normal(size=h.size)
c1, c0 = np.polyfit(h, critic, 1)
r2 = np.corrcoef(h, critic)[0, 1] ** 2
a, b, _ = certified.window(task, scenario)
noise = (b - a) * np.sqrt(np.mean([x.se**2 for x in v]))
print(f"slope {c1:+.3g}, R^2 {r2:.2f}; h spread {h.std():.3g}, oracle noise {noise:.3g}")
```

The oracle's own noise on `h` is `(b - a)` times `value_at`'s `se`: a critic
whose error is below that noise cannot be told apart from the truth with these
episodes. On cstr under the cstr reference a state fixes the whole episode, so
the oracle's noise is 0 here (see what V(s) conditions on, below).

**What V(s) conditions on.** V(s) is the value given the whole simulator state,
hidden parts included: filter and disturbance states, a hidden plant's
perturbations, and on the reactor the run's whole future, drawn by the
reactor's stream at the reset. The state also fixes the instruments' future noise: every
reading's noise (and any actuator scatter) is keyed by the state's
`sensor_key`, drawn once at the reset, and a hidden plant's own noise
operators (such as the racetrack plants' GPS noise) draw from a plant key the
state keeps beside the `sensor_key`, so the runs from one state meet the same measurement
noise. On the reactor, and on cstr and distillation under
the tasks' references, V(s) is a single deterministic run with `se` 0: that
error leaves out the noise the state fixes. `resample_noise=True` draws a fresh
`sensor_key` for each run instead, and on a hidden plant a fresh plant key
folded from that run's `sensor_key`, so V averages over the instruments' future
noise; the default is unchanged. The first action still reads the `obs`
passed in, with the state's own noise, and every reading after `t` is fresh,
so a reading the instruments hold over several steps can change inside the reading's
hold period when `t` falls in that period.
The difference can matter: on distillation under the distillation reference,
the instruments' future noise moves one run by about 0.11 % of V, nearly as
much as V differs between reset states (0.13 %), and the default value sits a
median 0.075 % from the noise-averaged one, 5 of the averaged value's standard
errors (16 reset states, 64 runs each, 2026-12-26). A critic that sees only
observations estimates the average of V over the states the critic's
observations allow, not V(s) itself. To compare fairly:

- draw the states from your own policy's rollouts at the same scenario
  parameters;
- compare means over a batch (`values_at`), or condition the critic on
  everything the state holds.

**Cost.** Each state runs plain Monte Carlo over the step keys, since the state's reset
is already drawn. After one compile per batch, a state at 64 episodes costs
about 1 ms (boiler_drum) to 3 s (glass_furnace): cstr 16 ms, distillation
2.8 ms, wind_turbine 0.4 s. Every task's figure, and the build's, is in the
`StateEvaluator` columns of the [cost page](value-oracle-costs.md)'s timing
table.

## How many episodes

Under MC the standard error falls as one over the square root of the
episodes; under RQMC the error can fall faster where the reset carries the variance,
so a gain measured at one episode count need not hold at another. Two
estimators are offered, both unbiased:

- `"mc"` runs independent episodes, each on a fresh seed, exactly as `tg.score`
  runs a seed. Given `seeds=`, MC runs the seeds given, so on a task card's
  seeds MC reproduces the card's numbers.
- `"rqmc"` places each episode's reset (the episode's initial state, and on the reactor
  the whole run's world) on a scrambled Sobol point, and leaves each step's
  noise to the episode's key. Where the reset carries most of the variance,
  RQMC reaches the same error with far fewer episodes. An RQMC value's error
  comes from 8 independent replicates. A reset draw that cannot change the
  episode, such as the noise on the observation `reset_env` returns (the
  scripted reset reads the observation again from the state), is held at 0.5
  and given no Sobol dimension.

Two refinements cut the remaining step noise:

- `"rqmc+anti"` runs each episode twice, the second time with every normal
  step draw mirrored, and averages the pair. A pair cancels noise whose effect
  is close to linear. The twin's first reading is mirrored too, so a reading
  held between samples keeps one draw through the reading's period in both
  rollouts.
- `"rqmc+kl"` (hvac) rebuilds the weather's whole path from the path's
  Karhunen-Loeve coordinates, the slowest first, so RQMC's points meet the
  slowest coordinates first.

`method="auto"`, the default, picks per task and scenario what was measured
best, by a fixed rule. The pick starts at MC. RQMC replaces MC only where the
95 % interval of RQMC's gain over MC lies wholly above 1. A refinement
(`+anti`, `+kl`) then replaces the pick only where the interval of the
refinement's gain over the pick does too, the larger gain if several qualify.
Where an interval straddles 1, the simpler method stays, since the simpler
method is no worse within what was measured. Each gain is a ratio of two
variances at equal rollouts, so the gain's interval comes from the F law on
the two errors' degrees of freedom, and a gain holds at the episode count
measured. The F law takes the costs as normal. A cost with heavy tails, such as
a rare trip, makes the true interval wider than the F interval, so a gain whose
F interval only just clears 1 may have a true interval that does not clear 1. Runs from 2026-12-26 on keep
each run's blocks, and the script then takes the interval from a bootstrap over the
blocks instead. The table's gains were measured on nets of 32 points (1 024
rollouts in 32 replicates), while `value` defaults to 8 replicates of 128
points. An RQMC error often falls faster than one over the square root of the
points on a smooth cost, so a gain at 128 points is then at least the gain at
32 points, but a cost with jumps (a trip) need not follow that. (The rule first looked at refinements only once RQMC had beaten MC.
On the first measurement of 2026-12-25 the first rule would have dropped
hvac's KL weather and distillation's pairs, gains of 20 and 4 000 times over
MC, so the rule was amended before any pick was taken from those numbers.)

The table gives each gain as the number of MC rollouts that one rollout of the
method is worth, with the gain's 95 % interval, measured on each task's reference by
`scripts/certified_compare.py` on 2026-12-25 at 1 024 rollouts per method and
32 replicates. The 3D aircraft ran at 256 rollouts (marked): past a few
hundred, one call stalls XLA compiling the episodes' keys. A pair counts as
two rollouts. The last column gives the MC episodes that a 1 % error takes.
Where `auto` departs from the rule, the rule's pick is in brackets. The
outputs are in `evidence/certified_compare`, and a test holds both `AUTO` and
this table to those outputs.

<!-- gains table: start -->

| Task | Scenario | Weight | `auto` | RQMC over MC | Refinements over MC | MC episodes for 1 % |
|---|---|---|---|---|---|---|
| wind_turbine | normal | 0.49 | mc (rule: rqmc) | 2.1 [1.2, 3.2] | pairs 1.2 [0.66, 1.8] | 1 700 |
|  | gusty_class_a | 0.11 | mc | 1.6 [0.93, 2.6] | pairs 1.2 [0.66, 1.8] | 1 800 |
|  | extreme_gust | 4.7e-05 | mc (rule: rqmc+anti) | 0.77 [0.43, 1.2] | pairs 1.9 [1.1, 3.1] | 2 100 |
|  | near_rated | 0.29 | mc (rule: rqmc+anti) | 1.7 [0.96, 2.7] | pairs 2.1 [1.2, 3.3] | 3 100 |
|  | near_cut_out | 0.036 | mc | 1.5 [0.83, 2.3] | pairs 1.5 [0.84, 2.3] | 380 |
|  | curtailment | 0.071 | mc (rule: rqmc) | 2.1 [1.2, 3.2] | pairs 1.2 [0.66, 1.8] | 1 800 |
| cstr | normal | 0.7 | rqmc | 180 [99, 280] | pairs 52 [29, 81] | 180 |
|  | setpoint_move | 0.1 | rqmc | 180 [99, 280] | pairs 50 [28, 78] | 220 |
|  | catalyst_loss | 0.1 | rqmc | 450 [250, 700] | pairs 94 [53, 150] | 210 |
|  | feed_buildup | 0.05 | rqmc | 990 [560, 1 600] | pairs 120 [67, 190] | 210 |
|  | cooling_loss | 0.05 | rqmc | 27 [15, 43] | pairs 6.7 [3.8, 11] | 68 |
| reactor | edf_daily | 0.043 | rqmc | 24 [13, 37] | pairs 11 [6.1, 17] | 9 900 |
|  | krsko_slow | 0.043 | rqmc | 26 [15, 41] | pairs 7.5 [4.2, 12] | 4 600 |
|  | fast_return | 0.022 | rqmc | 12 [6.9, 19] | pairs 6.9 [3.9, 11] | 5 400 |
|  | baseload | 0.89 | rqmc | 60 [34, 95] | pairs 22 [13, 35] | 4 500 |
| hvac | normal | 0.5 | rqmc+kl | 1.2 [0.68, 1.9] | pairs 6.6 [3.7, 10]; KL 25 [14, 39]; KL + pairs 4.9 [2.8, 7.7] | 180 |
|  | cold_snap | 0.077 | rqmc+kl | 1.2 [0.65, 1.8] | pairs 8.2 [4.6, 13]; KL 31 [18, 49]; KL + pairs 12 [6.7, 19] | 79 |
|  | shoulder_season | 0.42 | rqmc+kl | 1.3 [0.74, 2.1] | pairs 2.9 [1.6, 4.6]; KL 5.8 [3.2, 9]; KL + pairs 3.1 [1.7, 4.8] | 2 400 |
| distillation | normal | 0.7 | rqmc+anti | 0.95 [0.53, 1.5] | pairs 3 900 [2 200, 6 200] | 1 |
|  | feed_rate_step | 0.1 | rqmc | 3 700 [2 100, 5 800] | pairs 270 [150, 430] | 180 |
|  | feed_composition_step | 0.1 | rqmc | 2.6 [1.4, 4] | pairs 2.7 [1.5, 4.3] | 1 |
|  | both_steps | 0.1 | rqmc | 260 [150, 410] | pairs 39 [22, 62] | 210 |
| glass_furnace | normal | 0.7 | mc | 1.2 [0.67, 1.9] | pairs 0.96 [0.54, 1.5] | 9 |
|  | pull_up | 0.05 | mc | 0.78 [0.44, 1.2] | pairs 0.92 [0.52, 1.4] | 13 |
|  | pull_down | 0.05 | rqmc | 3 [1.7, 4.7] | pairs 1.8 [1, 2.8] | 12 |
|  | gas_rich | 0.1 | mc | 1.2 [0.68, 1.9] | pairs 0.95 [0.53, 1.5] | 10 |
|  | gas_lean | 0.1 | mc | 1.2 [0.67, 1.9] | pairs 0.99 [0.55, 1.5] | 9 |
| overhead_crane | long_move | 0.45 | rqmc | 330 [190, 520] | pairs 190 [100, 290] | 160 |
|  | short_move | 0.45 | rqmc | 24 [14, 38] | pairs 28 [16, 43] | 53 |
|  | off_centre | 0.1 | rqmc | 200 [110, 320] | pairs 53 [30, 84] | 520 |
| plane3d_racetrack (256) | normal | 0.33 | rqmc | 11 [6, 18] | pairs 6.7 [3.7, 11] | 3 |
|  | calm | 0.28 | rqmc | 55 [31, 89] | pairs 6.3 [3.5, 10] | 3 |
|  | worst_zone | 0.047 | rqmc+anti | 2.8 [1.6, 4.6] | pairs 7.6 [4.2, 12] | 4 |
|  | moderate_wind | 0.19 | rqmc | 15 [8.1, 24] | pairs 5.8 [3.2, 9.4] | 3 |
|  | low_hold_wind | 0.065 | rqmc+anti | 1.2 [0.66, 1.9] | pairs 9 [5, 15] | 1 |
|  | design_wind_low | 0.019 | rqmc+anti | 1.3 [0.71, 2.1] | pairs 4.2 [2.3, 6.8] | 1 |
|  | high_hold_wind | 0.075 | rqmc | 11 [6.3, 18] | pairs 6 [3.3, 9.7] | 2 |
| plane3d_heading (256) | normal | 0.49 | rqmc | 3 [1.7, 4.8] | pairs 1.7 [0.96, 2.8] | 2 |
|  | calm | 0.42 | rqmc | 4.2 [2.3, 6.8] | pairs 1.7 [0.94, 2.8] | 2 |
|  | worst_zone | 0.048 | rqmc | 2.1 [1.2, 3.4] | pairs 1.8 [1, 3] | 2 |
|  | severe_zone | 9.5e-05 | rqmc | 2.1 [1.2, 3.4] | pairs 1.4 [0.77, 2.2] | 11 000 |
|  | long_zone | 0.048 | rqmc | 2.5 [1.4, 4] | pairs 2.2 [1.2, 3.6] | 2 |
| plane3d_circle (256) | normal | 1 | rqmc | 12 [6.7, 20] | pairs 2.8 [1.5, 4.5] | 180 |
| plane3d_figure8 (256) | normal | 1 | rqmc | 5.4 [3, 8.7] | pairs 1.6 [0.91, 2.7] | 320 |
| plane | normal | 0.38 | rqmc | 230 [130, 360] | pairs 140 [79, 220] | 3 |
|  | calm | 0.35 | rqmc | 1 300 [700, 2 000] | pairs 140 [79, 220] | 3 |
|  | worst_zone | 0.05 | rqmc+anti | 32 [18, 50] | pairs 130 [74, 210] | 3 |
|  | long_zone | 0.05 | rqmc+anti | 49 [28, 78] | pairs 130 [76, 210] | 3 |
|  | heavy_high | 0.075 | rqmc+anti | 7.1 [4, 11] | pairs 170 [96, 270] | 1 |
|  | severe_zone | 0.0001 | rqmc | 2.1 [1.2, 3.3] | pairs 1.1 [0.6, 1.7] | 520 |
|  | light_low | 0.075 | rqmc+anti | 1.1 [0.62, 1.7] | pairs 20 [11, 31] | 1 |
|  | wave_downdraft | 0.01 | rqmc | 160 [91, 260] | pairs 140 [79, 220] | 2 |
|  | wave_headwind_loss | 0.01 | rqmc | 46 [26, 72] | pairs 19 [11, 30] | 2 |
| plane_energy | normal | 1 | rqmc+anti | 0.62 [0.35, 0.98] | pairs 4.1 [2.3, 6.5] | 200 |
| plane_sine | normal | 1 | rqmc | 340 [190, 530] | pairs 180 [100, 290] | 220 |
| patrol | normal | 1 | rqmc | 2.8 [1.6, 4.3] | pairs 1.8 [1, 2.8] | 3 800 |
| patrol_range_bearing | normal | 1 | rqmc | 1.9 [1.1, 2.9] | pairs 0.53 [0.3, 0.84] | 2 900 |
| unstable_cstr | normal | 0.79 | mc | costs the same every episode |  | - |
|  | grade_change | 0.0055 | rqmc | 2.6 [1.5, 4.1] | pairs 1.7 [0.96, 2.7] | 40 |
|  | feed_temperature | 0.1 | rqmc | 2.2 [1.2, 3.5] | pairs 1.4 [0.79, 2.2] | 230 |
|  | initiator_efficiency | 0.05 | rqmc | 2.6 [1.4, 4] | pairs 1.8 [0.99, 2.8] | 26 |
|  | throughput_step | 0.05 | rqmc | 2.9 [1.6, 4.6] | pairs 1.5 [0.85, 2.4] | 100 |
| ph_neutralization | normal | 0.8 | rqmc+anti | 1.3 [0.75, 2.1] | pairs 20 [11, 32] | 11 |
|  | bad_day | 0.15 | rqmc | 2.5 [1.4, 4] | pairs 1.3 [0.71, 2] | 2 300 |
|  | buffer_loss | 0.05 | rqmc+anti | 1.3 [0.73, 2] | pairs 3.1 [1.7, 4.8] | 3 |
| compressor_surge | normal | 0.79 | rqmc+anti | 23 [13, 37] | pairs 100 [57, 160] | 3 100 |
|  | slow_approach | 0.16 | rqmc | 72 [41, 110] | pairs 140 [77, 210] | 130 |
|  | fast_approach | 0.05 | rqmc | 12 [6.8, 19] | pairs 4.5 [2.5, 7.1] | 190 |
| four_tank | normal | 1 | rqmc | 3 [1.7, 4.7] | pairs 0.95 [0.53, 1.5] | 690 |
| boiler_drum | normal | 0.7 | mc | costs the same every episode |  | - |
|  | industrial_swing | 0.1 | rqmc | 17 [9.8, 27] | pairs 7.9 [4.4, 12] | 27 000 |
|  | low_load | 0.2 | mc | costs the same every episode |  | - |
|  | id_fan_runback | 0.00017 | rqmc | 8.2 [4.6, 13] | pairs 1.8 [0.99, 2.8] | 1 600 |
|  | feed_pump_trip | 0.00035 | rqmc | 7.8 [4.4, 12] | pairs 3.1 [1.8, 4.9] | 1 700 |
| battery | normal | 0.87 | mc | 1.5 [0.84, 2.3] | pairs 1.7 [0.98, 2.7] | 1 100 |
|  | price spike | 0.028 | rqmc+anti | 30 [17, 46] | pairs 100 [58, 160] | 1 800 |
|  | negative price | 0.046 | rqmc+anti | 4.5 [2.6, 7.1] | pairs 57 [32, 89] | 180 |
|  | long deviation | 0.0092 | rqmc | 4.2 [2.4, 6.6] | pairs 2 [1.1, 3.1] | 3 000 |
|  | wrong estimate | 0.046 | mc | 1.2 [0.66, 1.9] | pairs 0.76 [0.43, 1.2] | 1 700 |
|  | long deviation, wrong estimate | 0.00046 | rqmc | 3.6 [2, 5.7] | pairs 1.4 [0.78, 2.2] | 3 000 |

<!-- gains table: end -->

**wind_turbine** runs MC, as the owner decided before the data: MC reaches 1 %
of a scenario's value within a minute on two cores, and the re-frozen plant
(2026-12-06, at most one trip per window) never tripped in 1 024 episodes per
scenario. RQMC gained 1.5 to 2 on most scenarios, with intervals close to 1;
the rule would mix MC, RQMC and pairs across the six scenarios on that
evidence. Before the re-freeze, rare trip cascades carried most of the value,
so `auto` reported the task's value on the record's seeds.

**glass_furnace** holds two readings between samples: the batch line, sampled
every 30 min, and the gas chromatograph's heating value, every 4 min. RQMC
once scripted the reset's reading noise and broke both readings. Since the
scripted reset reads the reset's own state (2026-12-07), RQMC agrees with MC on every scenario
(|z| 1.3 at most) but gains only on `pull_down`, so the others stay on MC,
where 9 to 13 episodes give 1 %.

**Intervals.** Each value carries `df`, the degrees of freedom of the value's error:
`n - 1` for `n` MC episodes, `replicates - 1` under RQMC (7 at the default
8), and one less than the aligned blocks for a suite. `v.interval(0.95)` gives
`mean +- t se` with Student's `t` on `df`: at 8 replicates `t` is 2.36, not
1.96. RQMC refuses fewer than 4 replicates. All scenarios of one call run on
the same seeds and scrambles, so the scenarios' errors are correlated: a
suite's error comes from the per-replicate (RQMC) or per-episode (MC) suite
sums, whose spread holds whatever that correlation (`v.blocks` keeps the
sums). Under
`"+anti"`, `episodes` counts pairs, each two rollouts, and `trip_rate` is the
share of rollouts that tripped.

**Episodes per scenario.** `episodes` may be a mapping from each scenario to
a count of episodes in `value`, `gap` and `Evaluator`, so a scenario of small
weight costs less than the scenario that carries the suite: plane's `severe_zone` weighs
1e-4 of the suite, wind_turbine's `extreme_gust` 5e-5. The suite's error stays
honest: replicate `r` of every scenario draws from the same block of seeds,
whatever the counts, and under MC each block gathers the episodes that met the
same seeds.

**Combining values.** Values run on the same `seed` share seeds, so a sum or a
ratio of such values needs the aligned blocks, not the errors alone:

- `certified.combine(values, weights)` is a weighted sum (the mean by
  default), such as a total over plants or a difference of two policies, with
  the error of that sum;
- `certified.ratio(num, den)` is `num / den` with the ratio's delta-method error: a
  saving over the reference is `1 - ratio(policy, reference)`;
- `certified.across(values)` is the mean over plants drawn from a family, as an
  estimate of the family's mean: the error counts the spread between the
  plants and the noise the plants share, where `combine`'s error holds for
  these plants only. The `df` joins the two parts by Welch-Satterthwaite: the
  number of plants less one where the spread dominates, falling toward the
  shared noise's own df (the aligned blocks') where the shared noise
  dominates. The family interval can come out narrower than `combine`'s
  interval on the same plants. For plants that share all their noise, the
  family interval is never narrower once the blocks give at least as many df
  as the plants less one; with fewer blocks (as with `episodes=4` over 8
  plants) the family interval can be up to about 7 % narrower. Plants that
  share only part of their noise can give a narrower family interval on any
  number of blocks, as two plants on two blocks do in `tests/transfer`. On one family of 8 plants and 64 blocks over 400
  seeds, the 95 % interval covered 95.3 % with this `df` and 97.5 % with the
  number of plants less one (exploratory, `test_combinations`'s family).

A suite whose scenarios mix MC and RQMC (glass_furnace, battery) has no
aligned blocks for the whole suite. Two such suites still pair scenario by scenario: the
MC scenarios of the two suites line up block by block, and so do the RQMC scenarios,
and the error adds the two families' paired errors, a bound across the two
families that holds whatever the families' correlation. A pure shift between two
policies then has error 0, where the unpaired bound `se_A + se_B` would not.
Each of the three falls back to a bound valid whatever the correlation when
the blocks do not line up at all (values on different seeds).

A sum or a ratio that mixes a seed-set value with an MC or RQMC value adds the
seed set's spread across the seed set's seeds as if that spread were an estimate's error,
so the result's `se` reads the seed set as a sample of the scenario's
episodes. For an estimate of the expectation, run every part with `mc` or
`rqmc`; for the published number, run every part on the seed set.

**Building blocks.** `certified.sample(task, policy, scenario, ...)` runs one
scenario's episodes and keeps each one's cost (`Episodes`). The episodes are
raw, so `sample` runs no refinement of the estimator: under `auto` `sample` runs the
points of the task's pick (`rqmc` where the pick is `rqmc+anti` or `rqmc+kl`),
and a refinement asked by name is refused. Every call needs at least one
episode, and one MC episode gives a value with `se` nan and `df` 0.
`certified.estimate` turns the episodes into a `Value`, `certified.paired(hidden,
design)` into a paired gap when both ran on the same points, and
`certified.suite(task, values)` combines one value per scenario. One design
run serves every plant when every run lays its points on the same reset draws:
under RQMC, pass `draws=certified.joint_draws(task, policy, scenario, plants)`
to the design's `sample` and to each plant's. Without that log, a plant that
keeps the reset's reading in memory uses a draw the design holds fixed, and `paired`
refuses the pair. The transfer records are built that way.

`gap` takes the same arguments as `value`: `gap(task, policy, scenario,
plant=plant)`. The form before 0.10.0, with the plant third, still runs and
warns.

The calls differ in the policy forms and methods each call takes:

| Call | Policy forms | Methods | Returns |
|---|---|---|---|
| `value`, `gap` | compiled or host, a per-scenario mapping | all; host: `mc`, `seed_set` | `Value` |
| `sample` | compiled | `mc`, `rqmc`, `seed_set`; under `auto`, the pick's points | `Episodes` |
| `value_at`, `values_at` | compiled, `certified.Policy`, a mapping | MC over step keys; `replay_seed=` | `Value`, a list of `Value` |
| `Evaluator` | compiled, `certified.Policy`, a mapping | all but `seed_set` | a dict of `Value` |
| `StateEvaluator` | compiled, `certified.Policy`, a mapping | MC over step keys | `StateValues` |

**A published seed set.** `method="seed_set"` gives the value on the task's
scoring seeds (the task record's, 200 to 209 in every scenario), the number
`tg.score` and the card report. The seed-set value is exact for those
episodes, so `se` is 0; `sample_se` is what the value would carry as an
estimate of the expectation. Two policies compared on the seed set are paired
on the same seeds. As an estimate of the expected value, ten seeds carry
`sample_se`, not `se`: read the seed-set value as an estimate only within that
error. Every task offers the mode, and no
task's `auto` takes the mode: every task reaches 1 % of the task's expectation
in seconds to minutes.

**compressor_surge's machine.** The task's protocol places seed `s`'s machine
in tenth `s mod 10` of the surge line's shift range, so ten seeds cover the
range evenly. A drawn count off a multiple of ten would weigh the
first tenths more than the rest, a bias no `se` shows. Where the oracles draw
the seeds themselves (`mc` and `rqmc` without `seeds=`), every episode therefore
draws the machine over the whole range, as the evaluator always has, and the
value is unbiased at any count. Named seeds (`seeds=`, `seed_set`) keep the
protocol's tenths, so those values match `tg.score` and the records seed by
seed.

**cement_kiln** runs plain MC. The task's reset lines the kiln out with a
4,000-step march that a scripted reset would unroll, and RQMC could gain 1.3x
at most: the spread between reset states, from `values_at` at 128 reset
states, is a quarter to a third of the whole. MC reaches 1 % of the value in
about 50 episodes, a few seconds once compiled; the first compile takes about
8 s on two cores, and the whole suite value (1 024 episodes) about 12 s (value
oracle bench, `target_gym/data/value_oracles.json`).

**The Extra tasks** boiler_drum, four_tank and battery are not scored, but
the Extra tasks' values are certified the same way, on references frozen from each
task's charter's kept rung (the boiler's cascade, a PI on the other two). On the
boiler and on four_tank an episode is fixed by the episode's reset, so RQMC
does the work; a boiler value compiles in about 9 s on two cores, and the
boiler's whole suite value takes about 50 s (`target_gym/data/value_oracles.json`).
`value_at(..., replay_seed=i)` (formerly `seed_set=i`) replays exactly the rest of seed `i`'s own episode;
the replay gives that path's remaining cost, not an expectation, so check
critics with the default MC instead.

As a guide, 1 024 episodes of the reactor's reference take about 93 s of wall
time per scenario on two CPU cores (175 CPU-seconds), and of cstr a few
seconds (`target_gym/data/value_oracles.json`). The heading, circle
and figure-8 tasks run on the tasks' shipped experts, frozen as the tasks'
references for the comparison.

## What a certified value cannot tell you

- **Rare events.** A standard error is honest only if the episodes saw the
  events that carry the cost. A trip that happens once in ten thousand episodes
  but costs a thousand times an ordinary one is missed by a thousand episodes,
  and the error bar does not show the trip. Watch `v.trip_rate`, the share of
  rollouts that tripped. wind_turbine before the plant's re-freeze was such a
  case: about one window in a thousand held a cascade of overspeed trips that
  carried most of the task's value. The re-frozen plant allows at most one
  trip per window, and the task's reference tripped in none of 1 024 episodes
  per scenario (2026-12-25).
- **A noisy error.** At 8 replicates an RQMC error has 7 degrees of freedom,
  so one call's `se` may be half or twice the truth; the `t` interval allows
  for the error's own noise on average. Where a few episodes cost far more than the rest, one
  call's `se` scatters further: on cstr's reference, RQMC errors at 256
  episodes spread tenfold across seeds, from 3.0e-5 to 3.0e-4 (value-oracle
  bench, 2026-12-26). Where a decision rests on one interval, raise `replicates` or
  repeat the call on another `seed`.
- **Slow policies.** An MPC that takes hours an episode is out of reach. Such
  a policy's lines stay on the task card's seeds.
