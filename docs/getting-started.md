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
`pip install 'target-gym[render]'`. For development, see [CONTRIBUTING](https://github.com/YannBerthelot/TargetGym/blob/main/CONTRIBUTING.md).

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
knows and what it is up against. The one exception for now is `overhead_crane`,
whose clip comes with the task's next version
([Known limits](known-limits.md#clips)).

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
