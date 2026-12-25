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

A policy that runs on the host also works, such as an MPC solved in SciPy or one
that keeps Python state or reads the simulator's state (`tg.FullState`). It
runs one episode at a time, as `tg.score` runs it, so it is much slower. It
takes `method="mc"` or `"seed_set"` only, because the other methods script the
draws inside a compiled rollout. Under `"auto"` it gets `"seed_set"` where
the task uses it, and `"mc"` otherwise. `gap` runs it on the plant and on the
design model with the same seeds, so its gap is paired as for any policy.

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
a new seed or other plants as data, so it compiles nothing, and it leaves your
own compiled functions in their caches. Costs add up inside the loop, so no
step is stored. Three ways to keep a probe small:

- **The same seed every time.** Each call then reuses the same points and
  keys, so two checkpoints are compared on common random numbers. Their
  difference is far more precise than either value, even with few episodes.
- **One call for many members.** `population=P` runs P sets of weights (a
  population, several seeds, several checkpoints) in one call.
- **Fewer scenarios or episodes.** `scenarios=["baseload"]` holds 89 % of the
  reactor's weight; the design value is then reweighted over the scenarios you
  choose.

`plants=` adds hidden plants ([Transfer track](transfer-track.md)): each call
then also gives each plant's value and its gap to the design model. A fixed
controller such as `tg.make_reference(task)` goes in as is, with `theta=None`.

Measured on bob, two CPU cores, the reference over all scenarios at 64 episodes:

| Task | Build (once) | Each call |
|---|---|---|
| cstr | 10 s | 0.9 s |
| hvac | 16 s | 0.7 s |
| distillation | 11 s | 2.6 s |
| wind_turbine | 23 s | 15 s |
| reactor | 49 s | 70 s (256 seven-day runs) |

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
window, plus what is left of the edge charge, in `value`'s units. Pass the
policy's own memory there as `memory=`. `values_at` takes a batch of states
with a leading axis and runs them in one compiled program, which is how to
check a critic on thousands of states. Averaged over reset states at `t = 0`,
it is `value`. Both run the policy compiled; a host policy is refused here.

**What V(s) conditions on.** It is the value given the whole simulator state,
hidden parts included: filter and disturbance states, a hidden plant's
perturbations, and on the reactor the run's whole future, which the stream
draws at its reset. There, and on cstr under its reference, V(s) is a single
deterministic run. A critic that sees only observations estimates the average
of V over the states its observations allow, not V(s) itself. To compare
fairly:

- draw the states from your own policy's rollouts at the same scenario
  parameters;
- compare means over a batch (`values_at`), or condition the critic on
  everything the state holds.

**Cost.** Each state runs plain Monte Carlo over the step keys, since its reset
is already drawn. Per state, at 64 episodes on two CPU cores, after one compile
per batch:

| Task | About |
|---|---|
| cstr | 0.2 s |
| hvac | 0.3 s |
| distillation | 0.8 s |
| reactor | 0.2 s (one run is exact) |
| wind_turbine | 2.3 s |
| cement_kiln | 0.2 s |
| boiler_drum | 0.06 s |
| four_tank | 0.05 s |
| battery | 0.5 s |

## How many episodes

The standard error falls as one over the square root of the episodes. Two
estimators are offered, both unbiased:

- `"mc"` runs independent episodes, each on a fresh seed, exactly as `tg.score`
  runs a seed. Given `seeds=`, it runs those, so on a task card's seeds it
  reproduces the card's numbers.
- `"rqmc"` places each episode's reset (its initial state, and on the reactor
  the whole run's world) on a scrambled Sobol point, and leaves each step's
  noise to the episode's key. Where the reset carries most of the variance, it
  reaches the same error with far fewer episodes. Its error comes from 8
  independent replicates.

Two refinements cut the remaining step noise:

- `"rqmc+anti"` runs each episode twice, the second time with every normal
  step draw mirrored, and averages the pair. It cancels noise whose effect is
  close to linear.
- `"rqmc+kl"` (hvac) rebuilds the weather's whole path from its
  Karhunen-Loeve coordinates, the slowest first, so RQMC's points meet them
  first.

`method="auto"`, the default, picks per task and scenario what was measured
best. The last column compares, at equal work, the refinement with RQMC alone:

| Task | Method | MC rollouts per RQMC rollout | Refinement over RQMC |
|---|---|---|---|
| cstr | rqmc | 100 to 123 000 | pairs 0.1 to 0.4: not used |
| reactor | rqmc | 9 to 108 (108 on baseload, 89 % of the weight) | pairs 0.2 to 0.6: not used |
| distillation, normal days | rqmc+anti | about 1 (instrument noise) | pairs 280 |
| distillation, feed steps | rqmc | 20 to 11 500 | pairs 0.3 to 1: not used |
| hvac | rqmc+kl | 1.2 to 2.7 | KL weather 17 to 22 (1 on shoulder_season); pairs 0.5 to 7 |
| plane, six scenarios | rqmc+anti | 1.8 to 323 | pairs 1.9 to 384 |
| plane: calm, severe_zone, wave_headwind_loss | rqmc | 1.7 to 600 000 | pairs 0.2 to 0.3: not used |
| plane_energy | rqmc+anti | 0.54 | pairs 7.1 |
| plane_sine | rqmc | 291 | pairs 0.70: not used |
| unstable_cstr | rqmc | 1.8 to 4.5 on its events; the normal day cost 0 in 1 024 episodes (one costly episode in the 4 096 of its census, 0.01 % of the value) | pairs 0.6 to 2.5: not used |
| ph_neutralization | rqmc+anti | 1.2 to 2.9 | pairs 7.1 on normal days, 12.3 on bad days (the probes' noise), 1.8 on buffer loss |
| compressor_surge, normal days | rqmc+anti | 29 | pairs 4.7 |
| compressor_surge, approaches | rqmc | 90 (slow), 9.7 (fast) | pairs 1.2 and 0.18: not used |
| wind_turbine | seed_set | about 1: see below | |
| glass_furnace | mc | 2.2 to 4.4: not used, a held reading (below) | pairs 1.3 to 1.6: not used |
| overhead_crane | rqmc | 23 to 525 (525 on long moves, 115 off-centre) | pairs 0.2 to 1.2: not used |
| plane3d_racetrack | rqmc | 2.4 to 386 (52 on normal, 386 on calm, 37 in a 30 kt wind) | pairs 0.6 to 0.7 where 79 % of the weight is, 2 to 7.6 on the other four: not used |
| plane3d_heading | rqmc | 2.2 to 10.5 | pairs 0.5 to 0.75: not used |
| plane3d_circle | rqmc | 22 | pairs 0.47: not used |
| plane3d_figure8 | rqmc | 2.8 | pairs 0.81: not used |
| patrol | rqmc | 4.0 (reference: shipped expert) | pairs 0.4: not used |
| patrol_range_bearing | rqmc | 1.8 (reference: shipped expert) | pairs 0.4: not used |
| cement_kiln | mc | 1.3 at most: the reset holds a quarter to a third of the variance | |
| boiler_drum | rqmc | 12 to 210; its normal and low-load days cost exactly 0 | pairs 0.2 to 0.5: not used |
| four_tank | rqmc | 1.7 | pairs 0.7: not used |
| battery, price spike and negative price | rqmc+anti | 6 to 38 | pairs 4.8 and 21 |
| battery, other days | rqmc | 2.7 to 9 | pairs 0.2 to 1.2: not used |

**A published seed set.** `method="seed_set"` gives the value on the task's
scoring seeds (its record's, 200 to 209 in every scenario), the number
`tg.score` and the card report. It is exact for those episodes, so `se` is 0;
`sample_se` is what it would carry as an estimate of the expectation. Two
policies compared on it are paired on the same seeds. wind_turbine's value
comes from turbulence through kinked costs (rainflow cycles, pitch travel,
lost power), where no variance trick measured better than about 1x, so its
`auto` is this mode: its value on the 60 published scoring seeds, exact for
those episodes. As an estimate of the expected value it carries its
`sample_se`: about ±17 % per scenario on the plant before its re-freeze. For
the expectation itself, use `method="mc"`: about 3 000 episodes for 1 % on
that plant. Every task offers the mode; `auto` uses it on wind_turbine only, since the
others reach under 1 % of their expectation in seconds to minutes.

**cement_kiln** runs plain MC. Its reset lines the kiln out with a
4,000-step march, which a scripted reset would unroll, and RQMC could gain
1.3x at most: the spread between reset states, from `values_at` at 128 of
them, is a quarter to a third of the whole. MC reaches 1 % of the value in
about 50 episodes, a few seconds once compiled; the first compile takes about
7 minutes on two cores.

**The Extra tasks** boiler_drum, four_tank and battery are not scored, but
their values are certified the same way, on references frozen from their
charter's kept rung (the boiler's cascade, a PI on the other two). On the
boiler and on four_tank an episode is fixed by its reset, so RQMC does the
work; the boiler's first compile takes about 12 minutes on two cores.
`value_at(..., seed_set=i)` replays exactly the rest of seed `i`'s own episode;
it is that path's remaining cost, not an expectation, so check critics with
the default MC instead.

**A held reading.** RQMC scripts the reset's draws, its reading noise among
them, and that breaks a reading the plant holds between samples. glass_furnace
holds two: its batch line, sampled every 30 min, and its gas chromatograph's
heating value, every 4 min. So its `auto` is MC until that is fixed: 8 to 15
episodes give 1 % of a scenario's value (`glass_furnace-v7`, 4 096 episodes a
scenario). Its RQMC and pairs figures in the table were measured on
`glass_furnace-v6`, before the chromatograph.

The figures come from `scripts/certified_compare.py` (the reference, 1 024
episodes each way, per scenario) and `scripts/certified_anti_compare.py` (256
episodes, pairs counted as two rollouts), measured again on 2026-12-08 after the
reset's fix (it observes its own state). As a guide, 1 024 episodes of the reactor's
reference take about 3 minutes per scenario on two CPU cores, and of cstr a few
seconds. The 3D aircraft's ran at 256 episodes each way: past a few hundred,
one call stalls XLA compiling the episodes' keys. The heading, circle and
figure-8 run on their shipped experts, frozen as their references for this.

## What it cannot tell you

- **Rare events.** A standard error is honest only if the episodes saw the
  events that carry the cost. A trip that happens once in ten thousand episodes
  but costs a thousand times an ordinary one is missed by a thousand episodes,
  and the error bar does not show it. Watch `v.trip_rate`, the share of
  episodes that tripped. wind_turbine as frozen is such a case: about one
  window in a thousand holds a cascade of overspeed trips that carries most of
  its value, so its value is not certifiable until that is fixed.
- **Slow policies.** An MPC that takes hours an episode is out of reach. Its
  lines stay on the task card's seeds.
