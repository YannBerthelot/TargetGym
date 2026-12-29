# Comparing an agent with the reference

The scored tasks are `tg.FLAGSHIP`: `reactor`, `hvac`, `cstr`, `wind_turbine`,
`distillation`, `glass_furnace`, `overhead_crane`, `plane3d_racetrack`, `plane`,
`cement_kiln` and `unstable_cstr`. On each, a
result is a saving over the task's **reference**,
`1 - J_agent / J_reference`, where `J` is the cost per step over every scenario of
the task, each weighted by its share of operating time. `tg.score` computes it the
same way for everyone, so two results from one release compare.

Each frozen task's card gives every baseline's saving with its interval:
[reactor](cards/reactor.md), [hvac](cards/hvac.md), [cstr](cards/cstr.md),
[wind_turbine](cards/wind_turbine.md), [distillation](cards/distillation.md),
[glass_furnace](cards/glass_furnace.md),
[overhead_crane](cards/overhead_crane.md),
[plane3d_racetrack](cards/plane3d_racetrack.md), [plane](cards/plane.md),
[cement_kiln](cards/cement_kiln.md) and
[unstable_cstr](cards/unstable_cstr.md).
[Known limits](known-limits.md) says what such a number can and cannot tell
you.

## The reference

The reference is frozen in the package, so it is the same object on every
machine. On `reactor`, `overhead_crane`, `plane3d_racetrack`, `plane` and
`cement_kiln` it is the shipped expert, `tg.make_expert(name)`; on the reactor,
for example, that is the published rod procedure. On `wind_turbine` the kept
rung of the task's reference ladder is the published NREL baseline controller,
which is also the shipped expert. On `hvac`, `cstr`, `distillation`,
`glass_furnace` and `unstable_cstr` the reference is a recipe rung of the
task's reference ladder, which differs from the shipped expert.
The ladder follows one fixed recipe: PI loops tuned by SIMC from bump tests on
the plant, then feedforward from the plant's balances, a cascade or an
override where they pay, and a published controller where the task has one
(`wind_turbine`'s rung). Each step of that recipe is a rung, and the reference
is the cheapest rung that trips nothing and stays inside its zones. Each card
says which controller its reference is:

```python
# doc: records -- builds a frozen reference
import target_gym as tg

ref = tg.make_reference("hvac")
print(ref.rung)                     # the rung the recipe kept
memory = ref.reset()                # stepped as tg.make_expert's expert is
```

A result is a saving over the reference, not over the expert, which on a
task with a recipe rung is another controller.

## Train on the scenarios

`tg.make(name)` gives the task's heaviest scenario, its scored configuration.
The score reads all of the task's scenarios, weighted by their share of
operating time, which `tg.list_scenarios(name)` gives:

```python
import target_gym as tg

print(tg.list_scenarios("cstr"))   # {'normal': 0.7, ...}, the shares of operating time
env, params = tg.make("cstr", scenario="catalyst_loss")
```

To train on the weighted mix, use `target_gym.wrapper.make_training(name)`:
each episode draws a scenario by those shares, the reward is the measured
one, and the return counts the scored window only
([RL protocol](rl-protocol.md), section 2). `tg.make_stream(name)` instead
rotates the scenarios by weight and never ends
([Continuing tasks](continuing-tasks.md)).

## Choose on the validation seeds, score once

Choose checkpoints and settings on the validation seeds, 300 to 349, and read the
scoring seeds, 200 to 209, once, for the result you report:

```python
# doc: records -- builds a frozen reference
import jax.numpy as jnp
import target_gym as tg
from target_gym import charter


def policy(obs):  # any pure policy(obs) -> action; both moves at mid-range here
    return jnp.zeros(2)


check = tg.score("cstr", policy, seeds=charter.VALIDATION_SEEDS[:2])
m = tg.score("cstr", policy, seeds=charter.ANCHOR_SEEDS[:2])  # all 10
print(f"saving {m['saving']:+.1%}, 95 % interval {m['saving_ci']}")
for row in m["scenarios"]:
    print(f"{row['scenario']:12s} weight {row['weight']:.2f} saving {row['saving']:+.1%}")
```

`tg.score` runs a pure `policy(obs) -> action`, or one in the experts' form
(`reset`, `step(memory, obs)`), compiled once for every seed. A policy that
keeps its own Python memory, or any with `jit=False`, runs on the host, one
episode at a time. A list of policies is one per training run, and the interval
then covers the variation between runs as well as between seeds.

## Read the result

- `saving` and `saving_ci`, its 95 % interval. `beats_reference` holds when the
  interval is above 0 and the agent trips no more often than the reference in
  any scenario.
- `probability_of_improvement`, the weighted share of seeds the agent wins, and
  `ties`, the share within the task's noise floor: two code paths of one
  controller differ by that much on a seed, so it is no win.
- `scenarios`, one row per scenario: its weight, both costs, the saving, the
  trips and the room. On the reactor, `days` gives the saving on baseload days
  and on load-following days apart.
- `travel_ratio` and `reversal_ratio`: how much more the agent moves its
  actuators than the reference, not yet on the reactor's streams. They are not
  part of the verdict, but a saving that wears a valve out ten times faster is
  one a plant would not take.
- `lines`: the task's recorded baselines, for context, the ones its card shows.
  `J` holds each one's cost: doing nothing, the expert (the reference), the MPC
  on the observation, and PPO and SAC. `room` is the best line's saving over
  the reference, with `room_ci`, its interval, and `room_line`, which line it
  is; each scenario row's room is that line's saving there. `current` says
  whether the record was measured on the code as it is.
- `reference`: its rung, and how often it leaves its zones on seeds it was
  never placed on.
- `read_state`: true for a `tg.FullState` policy, which is given the
  simulator's true state and so is not comparable with the reference.

The room says how much a controller that reads only the observation saved. It
is not a ceiling on the score: the MPC plans on the task's own model, and a
policy may beat it.

## Outside the scored suite

`tg.score` refuses a task that is not scored: its records are not held current.
`tg.score_policy` runs such a task against its shipped expert, on the protocol
[Using the PIDs](using-the-pids.md#the-protocol-score) describes.
