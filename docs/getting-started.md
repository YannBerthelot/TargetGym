# Getting started

## Install

```bash
pip install target-gym
# or
uv add target-gym
```

!!! note "Releases and `main`"
    TargetGym is in active development: PyPI releases are the stable line, and
    `main` can change quickly between them. This site is versioned: the menu
    at the top switches between releases and `dev`, which follows `main` and
    installs with `pip install "git+https://github.com/YannBerthelot/TargetGym"`.

Python 3.11 through 3.14. Videos and the aircraft dashboards need
`pip install 'target-gym[render]'`, and the check of the transfer
confirmation's beacon signature needs `pip install 'target-gym[confirm]'`. For development, see [CONTRIBUTING](https://github.com/YannBerthelot/TargetGym/blob/main/CONTRIBUTING.md).

## The first seven steps

A first study with TargetGym takes seven steps, and this page gives each one
as a short example on `cstr`, a jacketed exothermic reactor. The docs tests
run every example, so each one works on the release this page documents.

1. [Pick a task](#1-pick-a-task) and run the task's shipped expert.
2. [Train an agent](#2-train-an-agent) on the reward a plant can measure.
3. [Score the agent against the reference](#3-score-the-agent-against-the-reference):
   the saving over the task's frozen reference controller, with its interval.
4. [Get a value with its error](#4-get-a-value-with-its-error): a policy's
   expected cost, with its standard error.
5. [Check a critic against `value_at`](#5-check-a-critic-against-value_at):
   the true value of a state, to test a learned value function.
6. [Test on hidden plants](#6-test-on-hidden-plants): the same policy on
   plants that differ from the model the policy trained on.
7. [Cite the result](#7-cite-the-result): the frozen task ID and the package
   version.

## 1. Pick a task

The eleven scored tasks are `tg.FLAGSHIP`. Each has a card that says what the
job is, what each trade-off costs and how each baseline did; the
[cstr card](cards/cstr.md) is the one for this page. `tg.make` returns the
environment and its scored configuration, and `tg.make_expert` the controller
a plant would run:

```python
import jax
import target_gym as tg

print(tg.FLAGSHIP)                      # the scored tasks
env, params = tg.make("cstr")           # the scored configuration
expert = tg.make_expert("cstr")         # the shipped expert

key, reset_key = jax.random.split(jax.random.PRNGKey(0))
obs, state = env.reset(reset_key, params)
memory = expert.reset()                 # carried like the env's state

total = 0.0
for _ in range(params.max_steps_in_episode):
    key, step_key = jax.random.split(key)   # a fresh key every step
    action, memory = expert.step(memory, obs)
    obs, state, reward, terminated, truncated, _ = env.step(step_key, state, action, params)
    total += float(reward)
    if terminated or truncated:
        break
print("expert return:", total)
```

`reset` and `step` follow the [gymnax](https://github.com/RobertTLange/gymnax)
API. Keyword arguments change single fields, as in
`tg.make("cstr", max_steps_in_episode=100)`, and `tg.make("cstr",
scenario="cooling_loss")` gives one of the task's scenarios.
`tg.list_envs()` gives all 26 names, and
[Choosing an environment](complexity.md) says which task tests what.

## 2. Train an agent

Train on the task the way the task is scored. `make_training` builds that
environment: each episode draws a scenario by the score's weights, the agent
learns from `info["measured_reward"]`, the reward a deployed controller could
compute from the plant's readings, and the return counts the scored window
only. The environment is a gymnax one, so a JAX agent trains under `jit` and
`vmap`; `GymnasiumEnv` puts the same environment behind the Gymnasium API for
libraries such as Stable-Baselines3:

```python
# doc: agent -- needs stable-baselines3: pip install stable-baselines3
from stable_baselines3 import PPO
from target_gym.wrapper import GymnasiumEnv, make_training

env = GymnasiumEnv(*make_training("cstr"))  # scenario mix, measured reward, scored window
model = PPO("MlpPolicy", env, n_steps=256, verbose=0)
model.learn(total_timesteps=2_048)
```

A real run trains far longer and picks the run's checkpoint on the validation
seeds. [Learned baselines](rl-baselines.md) gives the whole loop (train, score
with `tg.score`, then the certified value), and the
[RL protocol](rl-protocol.md) says how to measure a learned policy.

## 3. Score the agent against the reference

`tg.score` runs your policy and the task's frozen reference on the same seeds
of every scenario, and gives the saving over the reference with its 95 %
interval:

```python
# doc: records -- builds a frozen reference
import jax.numpy as jnp
import target_gym as tg
from target_gym import charter


def policy(obs):  # your policy(obs) -> action; here both moves at mid-range
    return jnp.zeros(2)


m = tg.score("cstr", policy, seeds=charter.VALIDATION_SEEDS[:2])  # leave seeds out for the result
low, high = m["saving_ci"]
print(f"saving {m['saving']:+.1%} over the reference, 95 % interval [{low:+.1%}, {high:+.1%}]")
```

Choose checkpoints on the validation seeds and read the scoring seeds once.
[Comparing an agent with the reference](comparing.md) says how, and how to read
every key of the result.

## 4. Get a value with its error

`certified.value` gives a policy's expected cost per step, the `J` that
`tg.score` reads, with a standard error. `certified.value` needs no seed
list: the number of episodes sets the precision, 1,024 episodes by default.

```python
# doc: records -- builds a frozen reference
import target_gym as tg
from target_gym import certified

v = certified.value("cstr", tg.make_reference("cstr"), "normal")
low, high = v.interval(0.95)  # Student's t on v.df degrees of freedom
print(f"J = {v.mean:.4f} +- {v.se:.4f}, 95 % [{low:.4f}, {high:.4f}], df {v.df}")
```

On `cstr` the default method is randomised quasi-Monte Carlo, and the standard
error of that method comes from 8 independent replicates. So `v.df` is 7, and
the 95 % interval is the mean plus or minus about 2.36 standard errors, not
1.96. Plain Monte Carlo gives `df` equal to the number of episodes less one.

[Certified values](certified-evaluation.md) covers the suite value, the
faster estimators, and checking a policy during training without recompiling.

## 5. Check a critic against `value_at`

`certified.values_at` gives the true value of a batch of states: the expected
remaining cost from each state, under a given policy. Compare a learned critic
with these values, in units of the standard error where the standard error is
not zero. In the example every standard error is 0: from a given state, the
`normal` scenario of `cstr` runs the same episode every time, so the example
prints the critic's error itself, then the mean error with its standard error over
the states. At the reset the policy's memory is the
one `policy.reset()` gives, and `values_at` assumes that memory by default. Away from the
reset, pass the policy's memory at each state as `memory=`: on some tasks the
reset memory moves the value a long way.

```python
# doc: records -- builds a frozen reference
import jax
import target_gym as tg
from target_gym import certified

ref = tg.make_reference("cstr")
env, _ = tg.make("cstr", scenario="normal")
params = ref.params("normal")
keys = jax.random.split(jax.random.PRNGKey(0), 4)
obs, states = jax.vmap(env.reset_env, in_axes=(0, None))(keys, params)
values = certified.values_at("cstr", ref, states, obs, 0, "normal", episodes=8)


def critic(o):  # your value function on the observation; here a constant
    return 0.0


errors = [critic(o) - v.mean for o, v in zip(obs, values)]
for v, e in zip(values, errors):
    print(f"V = {v.mean:.4f} +- {v.se:.4f}, critic error {e:+.4f}")
mean = sum(errors) / len(errors)
sd = (sum((e - mean) ** 2 for e in errors) / (len(errors) - 1)) ** 0.5
print(f"mean error {mean:+.4f} +- {sd / len(errors) ** 0.5:.4f} over the states")
```

The value conditions on the whole simulator state, hidden parts included.
[The value of a state](certified-evaluation.md#the-value-of-a-state) says what
this conditioning means for a critic that sees only observations, how to start
from mid-episode states with the policy's memory, and how to compare an
average-cost or a discounted critic: an average-cost critic estimates
`certified.differential(task, scenario, v, t, rho)`, up to a constant.
[Value oracles: cost and precision](value-oracle-costs.md#check-a-learned-critic-against-the-oracle)
gives a longer critic check with what each state costs, and
[compares two policies, paired](value-oracle-costs.md#compare-two-policies-paired).

## 6. Test on hidden plants

Each scored task has hidden plants: copies whose parameters, sensors and
actuators differ from the design model within sourced ranges.
`transfer.evaluate(task, policy)` runs a policy on the eight hidden plants of
a split and level, beside the frozen reference on the same plants:

```python
# doc: records -- builds cstr's frozen reference and runs it beside the policy
import jax.numpy as jnp

from target_gym import transfer


def my_policy(obs):  # your controller: observation in, action out
    return jnp.zeros(2)


report = transfer.evaluate("cstr", my_policy, split="dev", level=1,
                           scenario="normal", method="mc", episodes=4)
s = report["saving"]  # over the family of dev plants
print(f"saving over the reference: {s.mean:+.1%} [{s.low:+.1%}, {s.high:+.1%}], df {s.df}")
print(f"mean trip rate over the plants: {report['trip_rate']:.3f}")
print("saturated:", report["saturated"], "| shared noise flag:", report["shared"]["flag"])
```

The number to report is `report["saving"]`, the policy's saving over the
reference across the plants with the saving's 95 % Student t interval
(`mean`, `se`, `df`, `low`, `high`), given with the split and the level and
with the trip rate beside the saving. The example runs one scenario on
a few episodes to stay quick. For a paper, drop `scenario`, `method` and
`episodes`: the call then runs the whole suite on the settings of the task's
transfer record. Develop on the `dev` plants and report the `test` plants.
If `saturated` or the shared-noise flag is True, an interval's assumption is
strained: [Transfer track](transfer-track.md) says which figure to read then,
and how to read the rest of the report. Test-split figures stay exploratory
until the track's confirmation
([Known limits](known-limits.md#hidden-plants)).

## 7. Cite the result

A result on a scored task names the task's frozen ID and the package version.
`tg.cite` prints both:

```python
import target_gym as tg

print(tg.cite("cstr"))  # TargetGym/cstr-v1, target-gym 0.9.0 on that release
```

A task outside the scored suite has no frozen ID, and `tg.cite` gives its
development stamp instead, written `<task>-dev<N>`, with the package version.
[Citing a result](api.md#citing-a-result) gives the rule, and the
[README](https://github.com/YannBerthelot/TargetGym#citation) the BibTeX.

---

The rest of this page covers the environments themselves: the functional
interface, vectorised rollouts, scaled observations, the Gymnasium wrapper,
experts and oracles, rendering, the multi-agent formation and the aircraft's
wind.

## An episode, directly

Environments follow the [gymnax](https://github.com/RobertTLange/gymnax)
interface: pure functions taking a PRNG key, a state and parameters, and
returning the next state. Nothing is hidden in instance attributes, so the
whole thing composes with `jit`, `vmap` and `scan`. `tg.make` returns the
environment and its scored configuration; keyword arguments change single
fields of it.

```python
import jax
import jax.numpy as jnp
import target_gym as tg

env, params = tg.make("cstr", max_steps_in_episode=100)

key, reset_key = jax.random.split(jax.random.PRNGKey(0))
obs, state = env.reset_env(reset_key, params)

step = jax.jit(env.step_env)
action = jnp.zeros(env.action_space(params).shape)   # every move at mid-range
total = 0.0
for _ in range(params.max_steps_in_episode):
    key, step_key = jax.random.split(key)   # a fresh key every step
    obs, state, reward, terminated, info = step(step_key, state, action, params)
    total += float(reward)
    if bool(terminated):
        break
print(total)
```

`step_env` reports **natural termination only**: the plant reaching a state
it cannot come back from. The time limit is separate, and gymnax's six-value
`env.step` applies it, returning `terminated` and `truncated` separately. Use
`step_env` when you want to reason about the physics, and `step` when you want
the standard RL episode boundary.

## Many episodes at once

The reason for the functional interface: rollouts vectorise.

```python
import jax
import jax.numpy as jnp
import target_gym as tg

env, params = tg.make("cstr", max_steps_in_episode=100)

def episode_return(key):
    reset_key, steps_key = jax.random.split(key)
    _, state = env.reset_env(reset_key, params)

    def body(carry, step_key):
        state, total = carry
        action = jnp.zeros(env.action_space(params).shape)
        _, state, reward, _, _ = env.step_env(step_key, state, action, params)
        return (state, total + reward), None

    step_keys = jax.random.split(steps_key, params.max_steps_in_episode)
    (_, total), _ = jax.lax.scan(body, (state, 0.0), step_keys)
    return total

keys = jax.random.split(jax.random.PRNGKey(0), 256)
returns = jax.jit(jax.vmap(episode_return))(keys)
print(returns.mean())
```

## Scaled observations and rewards

Observations come in the plant's own units and rewards in its own money or
product, orders of magnitude apart between tasks. For training, the optional
`ScaledEnv` maps each observation's documented range to [-1, 1] and divides
the reward by one fixed constant per task: one step of the task's main loss
at its own price. It is a gymnax wrapper, so it jits and vmaps like the env.
It covers the scored tasks and two tasks under review, `compressor_surge`
and `ph_neutralization`; `scaled.SCALES` gives each range and constant, with
its source.

```python
import jax
import target_gym as tg
from target_gym import scaled

env, params = tg.make("cstr")
train_env = scaled.ScaledEnv(env, "cstr")
obs, state = train_env.reset(jax.random.PRNGKey(0), params)
action = env.action_space(params).sample(jax.random.PRNGKey(1))
obs, state, reward, terminated, truncated, info = train_env.step(
    jax.random.PRNGKey(2), state, action, params
)
info["raw_reward"]  # the env's own reward, the one the score reads
```

The score never reads the wrapper. `score_policy` and the recorded results run
the raw env, so scaling changes no number. To score a policy trained on scaled
observations, hand `score_policy` the policy on the plant's own observations:

```python
import jax.numpy as jnp
import target_gym as tg
from target_gym import scaled

policy = lambda z: jnp.zeros(2)  # your trained policy, on scaled observations
tg.score_policy("cstr", scaled.raw_policy("cstr", policy), seeds=1)
```

## The Gymnasium interface

For libraries that expect the classic API, any task comes wrapped, on its
scored configuration:

```python
import target_gym as tg

env = tg.make_gymnasium("plane")
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step((0.8, 0.0))
```

The wrapper is **stateful** and returns NumPy, so unlike `step_env` it cannot
be wrapped in `jax.jit`.

## Experts and oracles

Every task ships an expert, a copy of the controller practitioners deploy,
which reads the observation only. You carry its memory as you carry the
environment's state, in a Python loop or under `jit` and `vmap` alike:

```python
import jax
import target_gym as tg

env, params = tg.make("boiler_drum")
obs, state = env.reset(jax.random.PRNGKey(0), params)

expert = tg.make_expert("boiler_drum")
memory = expert.reset()                         # at each episode start
action, memory = expert.step(memory, obs)

batch = jax.numpy.stack([obs, obs])             # two environments
actions, memories = jax.vmap(expert.step)(expert.reset(2), batch)
```

`tg.make_oracle(name)` returns the full-state MPC, which reads the true state
and so shows what a perfect model could do. Six tasks ship none, and
`make_oracle` raises `NotImplementedError` on them with the reason: `plane`,
`plane3d_racetrack` and `cstr`, which are scored, and `plane_energy`,
`plane3d_heading` and `wake_surf`. A scored task's card still records an MPC
that reads only the observation. `tg.list_envs()` gives every name;
the [environment reference](environments.md) describes each task,
[Choosing an environment](complexity.md) says which to start with, and
[Using the PIDs](using-the-pids.md) covers evaluating against and training on
the experts. For code that needs more than this, `target_gym.registry.REGISTRY`
holds each task's `EnvSpec`.

## Rendering

Each environment renders a control-room dashboard: a live plant schematic, an
instrument stack with limit and setpoint markers, and strip charts. Quantities
the controller cannot measure are marked, so a frame shows both what the agent
knows and what it is up against.

Full guide, including the two rendering toolkits, headless setup and how to
regenerate the shipped media: **[Rendering](rendering.md)**.

```python
import target_gym as tg

env, params = tg.make("plane", max_steps_in_episode=1_000)
env.save_video(
    lambda obs: (0.8, 0.0), seed=42,
    folder="videos", episode_index=0, params=params, format="gif",
)
```

## The multi-agent formation

In `formation` every aircraft of a three-ship formation is a learner, scored
by one team cost. `FormationMARL` gives each aircraft its own observation and
action, in the JaxMARL style; see [Multi-agent formation](multi-agent.md).

```python
import jax
import target_gym as tg

env = tg.FormationMARL()                     # a lead and two wingmen
_, params = tg.make("formation")
key = jax.random.PRNGKey(0)

obs, state = env.reset(key, params)          # obs = {"lead": ..., "wingman_0": ..., ...}
actions = {agent: env.action_space(agent).sample(key) for agent in env.agents}
obs, state, rewards, dones, info = env.step(key, state, actions, params)
# rewards/dones are dicts keyed by agent (+ dones["__all__"]); reward is shared.
```

## Wind and turbulence

Every plane-based env (`Plane`, `Plane3D`, `PlanePatrol`, `Formation`)
inherits a wind model applied to the air-relative aerodynamics. It is an
**unobservable** disturbance by default; pass `observe_wind=True` for a
fully-observable baseline. The scored aircraft meet turbulence as a Dryden gust
inside one turbulence zone, with calm air outside it: `turbulence_sigma` sets
the gust's strength in the zone, `gust_scale_length` its correlation, and
`zone_onset_range` and `zone_duration_range` when the zone starts and how long
it lasts. `turbulence_theta` belongs to the older Ornstein-Uhlenbeck gust,
which only the aircraft tasks that were not amended still fly. A follower meets the lead's gust a slot distance later, and what its offset
leaves unshared is its own. It also flies in the lead's wake, which `wake_strength=0`
turns off.

```python
from target_gym import Plane, PlaneParams

params = PlaneParams(
    wind_x=-15.0,          # steady mean wind (m/s), world frame
    wind_shear_x=0.02,     # + linear altitude shear: +0.02 m/s per metre above...
    shear_ref_alt=5000.0,  # ...this reference altitude
    turbulence_sigma=3.0,  # + a Dryden gust of this std (m/s) inside the zone (0 = off)
    gust_scale_length=533.4,        # the gust's scale length (m): 1 750 ft
    zone_onset_range=(0.0, 600.0),  # the zone starts in the first 10 min (s)
)

hidden = Plane()                     # wind is a hidden disturbance (POMDP)
baseline = Plane(observe_wind=True)  # appends the realized wind to the observation
```
